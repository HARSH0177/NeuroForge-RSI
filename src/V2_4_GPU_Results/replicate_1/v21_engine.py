"""NeuroForge V2.1: bounded numerical RuleIR, neural evaluator and proxy calibration.
No EditorIR or recursive search. All measurements are development-only.
"""
import hashlib, io, json, math, time, zipfile, random, platform
from pathlib import Path
import numpy as np
import torch
from torch import nn

SOURCE_SHA='629f5704891728c6bc835ae1db7153ff08ad99f08064bf4039530252f51c9822'
MODES=('MaleCNS','rewired_00','rewired_01','rewired_02')
OPS={'add':2,'sub':2,'mul':2,'div':2,'neg':1,'square':1,'sqrt':1,'sign':1,'abs':1,'pow':2,'max':2}
C={'zero':0.,'one':1.,'lr':.006,'b1':.9,'b2':.999,'eps':1e-8,'wd':.01,'lr_small':.001,'lr_large':.03,'half':.5,'b95':.95,'b99':.99,'eps6':1e-6,'eps4':1e-4,'minus_one':-1.}
INPUTS=tuple(['w','g','m','v','t']+list(C))
MAX_INS=24; MAX_ABS=1e6; MAX_UPDATE=1.

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical_json(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def validate(p):
    code,outs=p
    if not 1<=len(code)<=MAX_INS or len(outs)!=3: raise ValueError('invalid program size')
    seen=set(INPUTS)
    for i,row in enumerate(code):
        if len(row)<2: raise ValueError('malformed instruction')
        d,op,*a=row
        if d!=f'r{i}' or op not in OPS or len(a)!=OPS[op] or any(x not in seen for x in a): raise ValueError('invalid SSA instruction')
        seen.add(d)
    if any(o not in seen for o in outs): raise ValueError('invalid output')

def canonical(p):
    # Validate first; remove dead instructions by def-use reachability. No algebraic equivalence claim.
    validate(p);code,outs=p;needed=set(outs);keep=[]
    for row in reversed(code):
        if row[0] in needed: keep.append(row);needed.update(row[2:])
    mapping={x:x for x in INPUTS};new=[]
    for d,op,*a in reversed(keep):
        nd=f'r{len(new)}';new.append((nd,op,*(mapping[x] for x in a)));mapping[d]=nd
    # A direct-output program with no instructions uses a canonical identity on delta.
    o=tuple(mapping[x] for x in outs)
    if not new: new=[('r0','mul',o[0],'one')];o=('r0',o[1],o[2])
    result=(tuple(new),o);validate(result);return result

def digest(p): return sha(canonical_json(canonical(p)).encode())

def make(lines,outs): return canonical((tuple((f'r{i}',*s.split()) for i,s in enumerate(lines.split(';'))),tuple(outs.split())))
SGD=make('mul lr g;neg r0','r1 m v')
MOM=make('mul b1 m;add r0 g;mul lr r1;neg r2','r3 r1 v')
ADAM=make('mul b1 m;sub one b1;mul r1 g;add r0 r2;mul b2 v;sub one b2;square g;mul r5 r6;add r4 r7;pow b1 t;sub one r9;div r3 r10;pow b2 t;sub one r12;div r8 r13;sqrt r14;add r15 eps;div r11 r16;mul lr r17;neg r18','r19 r3 r8')
ADAMW=canonical((ADAM[0]+(('r20','mul','wd','w'),('r21','mul','lr','r20'),('r22','sub','r19','r21')),('r22','r3','r8')))
# Lion beta1=.9, beta2=.99. Decoupled decay. First state m, v unused.
LION=make('mul b1 m;sub one b1;mul r1 g;add r0 r2;sign r3;mul wd w;add r4 r5;mul lr r6;neg r7;mul b99 m;sub one b99;mul r10 g;add r9 r11','r8 r12 v')
ZERO=make('mul zero g','r0 m v')
BASE={'SGD':SGD,'Momentum':MOM,'Adam':ADAM,'AdamW':ADAMW,'Lion':LION}

class Rule:
    def __init__(self,p,device,dtype=torch.float32):
        self.p=canonical(p);self.const={k:torch.tensor(v,device=device,dtype=dtype) for k,v in C.items()}
    @torch.no_grad()
    def step(self,w,g,m,v,t):
        if t<1 or any(x.shape!=w.shape or x.device!=w.device or x.dtype!=w.dtype for x in (g,m,v)): raise ValueError('state mismatch')
        env={**self.const,'w':w,'g':g,'m':m,'v':v,'t':w.new_tensor(float(t))};checks=[]
        for dest,op,*args in self.p[0]:
            a=[env[x] for x in args]
            if op=='add': z=a[0]+a[1]
            elif op=='sub': z=a[0]-a[1]
            elif op=='mul': z=a[0]*a[1]
            elif op=='div': z=a[0]/a[1]
            elif op=='neg': z=-a[0]
            elif op=='square': z=a[0].square()
            elif op=='sqrt': z=a[0].sqrt()
            elif op=='sign': z=a[0].sign()
            elif op=='abs': z=a[0].abs()
            elif op=='pow': z=a[0]**a[1]
            elif op=='max': z=torch.maximum(*a)
            env[dest]=z;checks.append(torch.isfinite(z).all() & (z.abs().amax()<=MAX_ABS))
        d,mm,vv=(env[x].expand_as(w) for x in self.p[1]);nw=w+d
        for x in (w,g,m,v,nw,mm,vv): checks.append(torch.isfinite(x).all() & (x.abs().amax()<=MAX_ABS))
        checks.append(d.abs().amax()<=MAX_UPDATE)
        if not bool(torch.stack(checks).all()): raise FloatingPointError('nonfinite, state, intermediate or update bound')
        return nw,mm.clone(),vv.clone()

def mutate(p,rng,kind):
    code,outs=canonical(p);code=list(code);outs=list(outs);i=rng.randrange(len(code));d,op,*a=code[i];prior=INPUTS+tuple(x[0] for x in code[:i]);allrefs=INPUTS+tuple(x[0] for x in code)
    if kind=='replace_op': code[i]=(d,rng.choice([x for x in OPS if OPS[x]==len(a) and x!=op]),*a)
    elif kind=='rewire_arg': a[rng.randrange(len(a))]=rng.choice(prior);code[i]=(d,op,*a)
    elif kind=='change_literal':
        slots=[(j,k) for j,row in enumerate(code) for k in range(2,len(row)) if row[k] in C];
        if not slots: raise ValueError('no literal')
        j,k=rng.choice(slots);row=list(code[j]);row[k]=rng.choice([x for x in C if x!=row[k]]);code[j]=tuple(row)
    elif kind=='change_output': outs[rng.randrange(3)]=rng.choice(allrefs)
    elif kind=='insert':
        if len(code)>=MAX_INS: raise ValueError('length cap')
        # Append a transform to an existing output so the new instruction is live.
        k=rng.randrange(3);op=rng.choice(['neg','sign','abs','mul','add','max']);a=[outs[k]]
        if OPS[op]==2:a.append(rng.choice(tuple(C)))
        d=f'r{len(code)}';code.append((d,op,*a));outs[k]=d
    elif kind=='delete':
        if len(code)==1: raise ValueError('minimum length')
        substitute=rng.choice(a);mapping={x:x for x in INPUTS};new=[]
        for j,(old,op,*args) in enumerate(code):
            if j==i:mapping[d]=mapping[substitute];continue
            nd=f'r{len(new)}';new.append((nd,op,*(mapping[x] for x in args)));mapping[old]=nd
        outs=[mapping[x] for x in outs];code=new
    else:raise ValueError('unknown mutation')
    return canonical((tuple(code),tuple(outs)))

def candidates():
    # Frozen before training. Generate one structurally valid unique child for each scheduled edit;
    # all duplicate/invalid proposal attempts are logged, never selected by neural scores.
    rng=random.Random(21190201);pool=[dict(name=k,program=p,hash=digest(p),parent=None,edit='baseline') for k,p in BASE.items()];seen={r['hash'] for r in pool};attempt=[]
    plan=[('Adam','change_literal'),('Momentum','insert'),('Lion','replace_op'),('AdamW','delete'),('SGD','rewire_arg'),('Adam','change_output'),('Lion','insert')]
    for slot,(parent,kind) in enumerate(plan):
        for retry in range(64):
            rec=dict(slot=slot,retry=retry,parent=parent,edit=kind)
            try:
                p=mutate(BASE[parent],rng,kind);h=digest(p);rec['hash']=h
                if h in seen:rec['status']='duplicate';attempt.append(rec);continue
            except ValueError as e:rec.update(status='invalid',reason=str(e));attempt.append(rec);continue
            rec['status']='admitted';attempt.append(rec);seen.add(h);pool.append(dict(name=f'M{slot+1:02d}',program=p,hash=h,parent=parent,edit=kind));break
        else:raise RuntimeError('candidate generation exhausted')
    return pool,attempt

# Identical Phase 3C task generator and model forward, with packed active edges.
def load_graphs(path):
    path=Path(path);assert sha(path.read_bytes())==SOURCE_SHA,'Use exact Phase 3C GPU results ZIP (not 3B or V2.0).'
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        meta=json.loads(z.read('manifest.json'));s=meta['source'];assert meta['phase']=='3C' and s['prior_audit']['metadata']['dataset']=='male-cns:v1.0'
        with np.load(io.BytesIO(z.read('graph_masks.npz')),allow_pickle=False) as a: graphs={k:a[k].copy() for k in a.files}
    assert set(graphs)==set(MODES);ref=graphs[MODES[0]];assert len({x.tobytes() for x in graphs.values()})==4
    for a in graphs.values(): assert a.shape==(160,160) and np.isin(a,[0,1]).all() and a.sum()==2601 and all(np.array_equal(a.sum(axis),ref.sum(axis)) for axis in (0,1))
    ins,outs=s['input_indices'],s['output_indices'];assert len(ins)==8 and len(outs)==2 and len(set(ins+outs))==10 and all(0<=i<160 for i in ins+outs)
    return graphs,ins,outs

def batch(seed,n,lo,hi,device):
    assert n%4==0 and lo>=1 and hi>=lo
    r=np.random.default_rng(seed);b=n//2;j=np.arange(b);q=9+r.integers(lo,hi+1,b);T=9+hi+6
    x=np.zeros((T,b,8),np.float32);keys=r.integers(0,4,(T,b));vals=r.integers(0,2,(T,b));x[np.arange(T)[:,None],j[None,:],keys]=.25;x[np.arange(T)[:,None],j[None,:],4+vals]=.25
    k1=r.integers(0,4,b);k2=(k1+r.integers(1,4,b))%4;v1=r.integers(0,2,b);conf=np.arange(b)%2==0;r.shuffle(conf);v2=v1^conf.astype(int)
    for start,k,v in [(0,k1,v1),(5,k2,v2)]:
        for t in range(start,start+4):x[t]=0;x[t,j,k]=1;x[t,j,4+v]=1;x[t,:,6]=1
    x=np.concatenate([x,x],1);qt=np.tile(q,2);cols=np.arange(n);qk=np.concatenate([k1,k2]);y=np.concatenate([v1,v2])
    for t in range(6):x[qt+t,cols]=0;x[qt+t,cols,qk]=1;x[qt+t,cols,7]=1
    x[np.arange(T)[:,None]>(qt+5)[None,:]]=0
    return tuple(torch.as_tensor(a,device=device) for a in (x,y,qt+5,np.tile(conf,2)))

class Graph(nn.Module):
    def __init__(self,mask,ins,outs,seed,device,packed=True):
        super().__init__();self.n=len(mask);self.packed=packed
        a=torch.as_tensor(mask.copy(),device=device,dtype=torch.float32);self.register_buffer('mask',a);self.register_buffer('scale',a.sum(1).clamp_min(1).rsqrt()[:,None]);self.register_buffer('idx',a.flatten().nonzero().flatten())
        w=torch.tensor(np.random.default_rng(seed).normal(0,.8,mask.shape).astype(np.float32),device=device);self.w=nn.Parameter(w.flatten()[self.idx] if packed else w)
        B=torch.zeros(8,self.n,device=device);B[torch.arange(8,device=device),torch.tensor(ins,device=device)]=1;self.register_buffer('B',B);self.register_buffer('outs',torch.tensor(outs,device=device))
    def forward(self,x,read):
        w=(self.w.new_zeros(self.n*self.n).scatter(0,self.idx,self.w).reshape(self.n,self.n) if self.packed else self.w*self.mask)*self.scale
        h=x.new_zeros((x.shape[1],self.n));states=[];drive=x@self.B
        for t in range(len(x)):
            g=.02+.63*(x[t,:,6:7]+x[t,:,7:8]);h=(1-g)*h+g*torch.tanh(h@w.T+1.5*drive[t]);states.append(h[:,self.outs]*5)
        return torch.stack(states)[read,torch.arange(x.shape[1],device=x.device)]

def train_loss(model,data):
    x,y,read,c=data;l=nn.functional.cross_entropy(model(x,read),y,reduction='none');wt=1+3*c.float();return (l*wt).sum()/wt.sum()

def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)

@torch.no_grad()
def lion_reference(w,g,m):
    update=m.mul(.9).add(g,alpha=.1).sign();return w.mul(1-.006*.01).add(update,alpha=-.006),m.mul(.99).add(g,alpha=.01)

def preflight(graphs,ins,outs,device):
    rows=[];t0=time.perf_counter()
    for name,a in graphs.items():
        p=Graph(a,ins,outs,812,device);d=Graph(a,ins,outs,812,device,False);data=batch(21191001,16,1,4,device)
        assert torch.allclose(p(data[0],data[2]),d(data[0],data[2]),atol=2e-6,rtol=2e-6)
        train_loss(p,data).backward();train_loss(d,data).backward();assert torch.allclose(p.w.grad,d.w.grad.flatten()[p.idx],atol=2e-6,rtol=2e-6)
        assert (d.w.grad[d.mask==0]==0).all()
        for nm,prog in BASE.items():
            a1=Graph(a,ins,outs,813,device);a2=Graph(a,ins,outs,813,device);m=torch.zeros_like(a1.w);v=m.clone();ref_m=m.clone();rule=Rule(prog,device)
            kw={'SGD':(torch.optim.SGD,{}),'Momentum':(torch.optim.SGD,{'momentum':.9}),'Adam':(torch.optim.Adam,{}),'AdamW':(torch.optim.AdamW,{'weight_decay':.01})}
            opt=kw[nm][0](a2.parameters(),lr=.006,**kw[nm][1]) if nm!='Lion' else None
            err=0.;rule_s=ref_s=0.
            for step in range(1,9):
                data=batch(21192000+step,16,1,4,device)
                for model in (a1,a2):model.zero_grad(set_to_none=True);train_loss(model,data).backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
                sync(device);begin=time.perf_counter();nw,m,v=rule.step(a1.w,a1.w.grad,m,v,step)
                with torch.no_grad():a1.w.copy_(nw)
                sync(device);rule_s+=time.perf_counter()-begin;begin=time.perf_counter()
                if opt:opt.step()
                else:
                    nw,ref_m=lion_reference(a2.w,a2.w.grad,ref_m)
                    with torch.no_grad():a2.w.copy_(nw)
                sync(device);ref_s+=time.perf_counter()-begin;err=max(err,float((a1.w-a2.w).detach().abs().max()))
                assert torch.allclose(a1.w,a2.w,atol=2e-5,rtol=2e-5),(name,nm,step,err)
            rows.append(dict(graph=name,rule=nm,max_abs_weight_diff=err,updates=8,rule_update_seconds=rule_s,reference_update_seconds=ref_s))
    w=torch.ones(4,device=device);zero=torch.zeros_like(w)
    for p in BASE.values():
        for g in (zero,w*100):
            # Large gradients are clipped by evaluator; native rules must handle clipped cases.
            if g.norm()>1:g=g/g.norm()
            out=Rule(p,device).step(w,g,zero,zero,1);assert all(torch.isfinite(x).all() for x in out)
    bad=[((('r0','exec','g'),),('r0','m','v')),((('r0','add','r1','g'),),('r0','m','v'))]
    for p in bad:
        try:validate(p)
        except ValueError:pass
        else:raise AssertionError('invalid accepted')
    for p in [make('div g zero','r0 m v'),make('mul g lr_large;mul r0 lr_large','r1 m v')]:
        try:Rule(p,device).step(w,w*1e8,zero,zero,1)
        except FloatingPointError:pass
        else:raise AssertionError('unsafe rule accepted')
    pool,attempt=candidates();assert len(pool)==12 and len({r['hash'] for r in pool})==12
    assert all(digest(r['program'])==r['hash'] for r in pool)
    return dict(parity=rows,packed_forward_and_gradient='passed all four',stress_tests='passed',candidate_count=len(pool),proposal_attempts=len(attempt),seconds=time.perf_counter()-t0)

def cfg_for(device):
    # The CPU preset only checks engineering. Do not compare its scores with GPU.
    return dict(preset='GPU calibration' if device.type=='cuda' else 'CPU engineering',graphs=['MaleCNS','rewired_00'],blocks=[0,1] if device.type=='cuda' else [0],short=200 if device.type=='cuda' else 40,long=600 if device.type=='cuda' else 120,grid=100 if device.type=='cuda' else 20,batch=64 if device.type=='cuda' else 32,val_n=128 if device.type=='cuda' else 64,soft_seconds=1800)

def seeds(b):return dict(init=21194000+b,train=21200000+10000*b,val=21300000+10000*b,ood=21400000+10000*b)

@torch.no_grad()
def evaluate(model,data):
    x,y,read,c=data;z=model(x,read);loss=nn.functional.cross_entropy(z,y,reduction='none');ok=z.argmax(-1)==y;h=len(y)//2
    if not bool(torch.isfinite(z).all() & torch.isfinite(loss).all()):raise FloatingPointError('nonfinite evaluation')
    return dict(conflict_loss=float(loss[c].mean()),loss=float(loss.mean()),accuracy=float(ok.float().mean()),conflict_acc=float(ok[c].float().mean()),both_correct=float((ok[:h]&ok[h:])[c[:h]].float().mean()))

def score(rows,horizon):
    a=[r['conflict_loss'] for r in rows if 0<r['step']<=horizon]
    return 1-float(np.mean(np.minimum(a,4*math.log(2))))/math.log(2)

def trial(item,graph,block,graphs,ins,outs,cfg,device):
    s=seeds(block);model=Graph(graphs[graph],ins,outs,s['init'],device);m=torch.zeros_like(model.w);v=m.clone();rule=Rule(item['program'],device);rows=[];completed=0;attempted=0;train_examples=ticks=0;status='ok';reason=None
    val=batch(s['val'],cfg['val_n'],3,12,device);ood=batch(s['ood'],cfg['val_n'],13,24,device);sync(device);start=time.perf_counter()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        rows.append(dict(step=0,**evaluate(model,val)))
        for step in range(1,cfg['long']+1):
            lo,hi=(1,4) if step<=cfg['long']//4 else ((2,8) if step<=cfg['long']//2 else (3,12))
            data=batch(s['train']+step,cfg['batch'],lo,hi,device);attempted+=1;train_examples+=cfg['batch'];ticks+=len(data[0])*cfg['batch']
            model.zero_grad(set_to_none=True);loss=train_loss(model,data)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
            nw,m,v=rule.step(model.w,model.w.grad,m,v,step)
            with torch.no_grad():model.w.copy_(nw)
            completed=step
            if step%cfg['grid']==0:rows.append(dict(step=step,**evaluate(model,val)))
        ood_result=evaluate(model,ood)
    except FloatingPointError as ex:status='numerical_failure';reason=str(ex);ood_result=None
    sync(device);elapsed=time.perf_counter()-start
    # Failure before horizon gets fixed penalty. A later failure must not retroactively change earlier score.
    short_q=score(rows,cfg['short']) if any(r['step']==cfg['short'] for r in rows) else -3.
    long_q=score(rows,cfg['long']) if status=='ok' else -3.
    return dict(name=item['name'],hash=item['hash'],graph=graph,block=block,seeds=s,status=status,reason=reason,attempted_updates=attempted,completed_updates=completed,train_examples=train_examples,recurrent_example_ticks=ticks,rule_instruction_invocations=attempted*len(rule.p[0]),active_parameters=int(model.w.numel()),stored_dense_recurrent_entries=160*160,validation_examples=len(rows)*cfg['val_n']+(cfg['val_n'] if ood_result else 0),short_q=short_q,long_q=long_q,curve=rows,ood_dev=ood_result,elapsed_seconds=elapsed,peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None)

def ranks(x):
    x=np.asarray(x);out=np.empty(len(x),float);order=np.argsort(x,kind='stable');i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2;i=j
    return out

def summarize(results,pool,cfg):
    summaries=[];expected=len(pool)*len(cfg['blocks'])
    for g in cfg['graphs']:
        parts=[r for r in results if r['graph']==g and r['name']!='ZeroUpdate_fixture'];z=[r for r in results if r['graph']==g and r['name']=='ZeroUpdate_fixture']
        if len(parts)!=expected or len(z)!=len(cfg['blocks']):summaries.append(dict(graph=g,complete=False));continue
        rows=[]
        for item in pool:
            rr=[r for r in parts if r['name']==item['name']];rows.append(dict(name=item['name'],short_q=float(np.mean([r['short_q'] for r in rr])),long_q=float(np.mean([r['long_q'] for r in rr])),failures=sum(r['status']!='ok' for r in rr)))
        x=ranks([r['short_q'] for r in rows]);y=ranks([r['long_q'] for r in rows]);rho=float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None
        k=math.ceil(len(rows)/4);top=lambda key:{r['name'] for r in sorted(rows,key=lambda r:(-r[key],r['name']))[:k]};recall=len(top('short_q')&top('long_q'))/k
        # Sensitivity fixture uses paired Adam vs zero-update, not a search success.
        effects=[next(r['long_q'] for r in parts if r['name']=='Adam' and r['block']==q['block'])-q['long_q'] for q in z]
        # Explicitly expose failure-driven ranking and ties, not a scientific pass.
        viable=[r for r in rows if not r['failures']];vx=ranks([r['short_q'] for r in viable]);vy=ranks([r['long_q'] for r in viable]);vr=float(np.corrcoef(vx,vy)[0,1]) if len(vx)>1 and vx.std()>0 and vy.std()>0 else None
        gate=bool(cfg['preset']=='GPU calibration' and rho is not None and rho>=.5 and recall>=.5 and all(e>0.02 for e in effects) and vr is not None and vr>=.5)
        summaries.append(dict(graph=g,complete=True,rules=rows,spearman_all=rho,spearman_no_failure=vr,top_quartile_recall=recall,top_k=k,cutoff_tie_short=len(rows)>k and sorted([r['short_q'] for r in rows],reverse=True)[k-1]==sorted([r['short_q'] for r in rows],reverse=True)[k],cutoff_tie_long=len(rows)>k and sorted([r['long_q'] for r in rows],reverse=True)[k-1]==sorted([r['long_q'] for r in rows],reverse=True)[k],adam_minus_zero=effects,exploratory_proxy_gate=gate))
    return summaries

def atomic_json(path,x):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(path)

def run(source,out,cfg,device,source_code=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);g,ins,outs=load_graphs(source);pool,attempts=candidates();fixture=dict(name='ZeroUpdate_fixture',program=ZERO,hash=digest(ZERO),parent=None,edit='sensitivity_fixture');suite=pool+[fixture]
    if source_code is None:source_code=Path(__file__).read_text()
    protocol=dict(phase='V2.1',scope='development only; no RSI or final test',config=cfg,source_sha256=SOURCE_SHA,engine_sha256=sha(source_code.encode()),graph_sha256={k:sha(v.tobytes()) for k,v in g.items()},ports=[ins,outs],device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor() or 'CPU',torch=str(torch.__version__),numpy=np.__version__,constants=C,programs=suite,proposal_attempts=attempts,seed_blocks={str(b):seeds(b) for b in cfg['blocks']})
    signature=sha(canonical_json(protocol).encode());protocol['signature']=signature
    pp=out/'protocol.json';rp=out/'trials.json';old=json.loads(pp.read_text()) if pp.exists() else None
    if old and old['signature']!=signature:raise ValueError('Resume mismatch: use a new output folder; do not mix protocols/devices.')
    if rp.exists() and not old:raise ValueError('Orphan trial file: use new output folder')
    atomic_json(pp,protocol);(out/'engine.py').write_text(source_code);checks=preflight(g,ins,outs,device);atomic_json(out/'preflight.json',checks)
    results=json.loads(rp.read_text()) if rp.exists() else [];jobs=[(item,graph,b) for graph in cfg['graphs'] for b in cfg['blocks'] for item in suite];expected={(r['hash'],graph,b):r['name'] for r,graph,b in jobs};done=set()
    for r in results:
        key=(r['hash'],r['graph'],r['block']);assert key in expected and expected[key]==r['name'] and key not in done;done.add(key)
    start=time.perf_counter()
    for item,graph,b in jobs:
        key=(item['hash'],graph,b)
        if key in done:continue
        if time.perf_counter()-start>=cfg['soft_seconds']:print('Soft session cap; resume with same directory.',flush=True);break
        r=trial(item,graph,b,g,ins,outs,cfg,device);results.append(r);done.add(key);atomic_json(rp,results)
        print(f"{len(results)}/{len(jobs)} {graph} block {b} {item['name']}: Q {r['short_q']:.3f} → {r['long_q']:.3f} {r['status']} ({r['elapsed_seconds']:.1f}s)",flush=True)
    summary=summarize(results,pool,cfg);report=dict(complete=len(results)==len(jobs),completed_trials=len(results),planned_trials=len(jobs),total_attempted_updates=sum(r['attempted_updates'] for r in results),total_completed_updates=sum(r['completed_updates'] for r in results),total_training_seconds=sum(r['elapsed_seconds'] for r in results),total_rule_instruction_invocations=sum(r['rule_instruction_invocations'] for r in results),total_validation_examples=sum(r['validation_examples'] for r in results),numerical_failures=sum(r['status']!='ok' for r in results),summary=summary,proxy_gate_pass=bool(len(results)==len(jobs) and all(s.get('exploratory_proxy_gate',False) for s in summary)),note='Small exploratory calibration; no tuned baselines, final holdout, RSI, or general topology inference. RuleIR and reference update timings are eight-step preflight timings only.')
    atomic_json(out/'summary.json',report);return report
