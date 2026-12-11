"""V2.0 engineering preflight only. No search, no RSI, no final test access.
Usage: python preflight.py /path/to/NeuroForge_RSI_TrackA_Phase3C_GPU_Results.zip
Requires torch, numpy; output JSON beside this file. Run only with trusted Phase 3C archive.
"""
import hashlib, io, json, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn

# Tiny SSA-style numerical interpreter. No user-defined Python, I/O or mutable host state.
OPS = {'add':2,'sub':2,'mul':2,'div':2,'neg':1,'square':1,'sqrt':1,'sign':1,'abs':1,'pow':2,'max':2}
CONSTS = {'zero':0.,'one':1.,'lr':.006,'b1':.9,'b2':.999,'eps':1e-8}
INPUTS = {'w','g','m','v','t',*CONSTS}

def validate(program):
    code,outputs=program
    if not 1<=len(code)<=24 or len(outputs)!=3: raise ValueError('invalid size or outputs')
    seen=set(INPUTS)
    for i,instr in enumerate(code):
        if len(instr)<2: raise ValueError('invalid instruction')
        dest,op,*args=instr
        if dest!=f'r{i}' or op not in OPS or len(args)!=OPS[op] or any(a not in seen for a in args): raise ValueError('invalid SSA instruction')
        seen.add(dest)
    if any(x not in seen for x in outputs): raise ValueError('unknown output')

@torch.no_grad()
def execute(program,w,g,m,v,t,lr=.006):
    validate(program)
    if w.shape!=g.shape or w.shape!=m.shape or w.shape!=v.shape: raise ValueError('state shape mismatch')
    env={k:torch.scalar_tensor(val,device=w.device,dtype=w.dtype) for k,val in (CONSTS|{'lr':lr,'t':float(t)}).items()}
    env.update(w=w,g=g,m=m,v=v)
    for dest,op,*args in program[0]:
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
        if not torch.isfinite(z).all(): raise FloatingPointError('nonfinite intermediate')
        env[dest]=z
    d,mm,vv=(env[x].expand_as(w).clone() for x in program[1])
    if not torch.isfinite(d).all() or not torch.isfinite(mm).all() or not torch.isfinite(vv).all(): raise FloatingPointError('nonfinite output')
    if d.abs().max()>1: raise FloatingPointError('preflight update bound exceeded')
    return w+d,mm,vv

SGD=([('r0','mul','lr','g'),('r1','neg','r0')],('r1','m','v'))
# Momentum uses the PyTorch convention: buffer = beta*buffer + gradient.
MOM=([('r0','mul','b1','m'),('r1','add','r0','g'),('r2','mul','lr','r1'),('r3','neg','r2')],('r3','r1','v'))
ADAM=([('r0','mul','b1','m'),('r1','sub','one','b1'),('r2','mul','r1','g'),('r3','add','r0','r2'),('r4','mul','b2','v'),('r5','sub','one','b2'),('r6','square','g'),('r7','mul','r5','r6'),('r8','add','r4','r7'),('r9','pow','b1','t'),('r10','sub','one','r9'),('r11','div','r3','r10'),('r12','pow','b2','t'),('r13','sub','one','r12'),('r14','div','r8','r13'),('r15','sqrt','r14'),('r16','add','r15','eps'),('r17','div','r11','r16'),('r18','mul','lr','r17'),('r19','neg','r18')],('r19','r3','r8'))

class GraphRNN(nn.Module):
    # Phase 3C forward equation, including identical fixed retention gate.
    # Dense storage here matches Phase 3C, not the future packed-edge implementation.
    def __init__(self,mask,ins,outs,seed):
        super().__init__(); n=len(mask)
        self.register_buffer('mask',torch.tensor(mask,dtype=torch.float32)); self.register_buffer('scale',self.mask.sum(1).clamp_min(1).rsqrt()[:,None])
        self.w=nn.Parameter(torch.tensor(np.random.default_rng(seed).normal(0,.8,(n,n)),dtype=torch.float32))
        B=torch.zeros(8,n);B[torch.arange(8),torch.tensor(ins)]=1
        self.register_buffer('B',B);self.register_buffer('outs',torch.tensor(outs))
    def forward(self,x,read):
        w=self.w*self.mask*self.scale;h=torch.zeros(x.shape[1],len(self.mask));states=[];drive=x@self.B
        for t in range(len(x)):
            gate=.02+.63*(x[t,:,6:7]+x[t,:,7:8]);h=(1-gate)*h+gate*torch.tanh(h@w.T+1.5*drive[t]);states.append(h[:,self.outs]*5)
        return torch.stack(states)[read,torch.arange(x.shape[1])]

def batch(seed,n=32,lo=3,hi=12):
    # Same paired-query generator as Phase 3C; fresh preflight-only seeds.
    r=np.random.default_rng(seed);b=n//2;j=np.arange(b);q=9+r.integers(lo,hi+1,b);T=9+hi+6
    x=np.zeros((T,b,8),np.float32);keys=r.integers(0,4,(T,b));vals=r.integers(0,2,(T,b));x[np.arange(T)[:,None],j[None,:],keys]=.25;x[np.arange(T)[:,None],j[None,:],4+vals]=.25
    k1=r.integers(0,4,b);k2=(k1+r.integers(1,4,b))%4;v1=r.integers(0,2,b);conflict=np.arange(b)%2==0;r.shuffle(conflict);v2=v1^conflict.astype(int)
    for start,k,v in [(0,k1,v1),(5,k2,v2)]:
        for t in range(start,start+4): x[t]=0;x[t,j,k]=1;x[t,j,4+v]=1;x[t,:,6]=1
    x=np.concatenate([x,x],axis=1);qt=np.tile(q,2);cols=np.arange(n);qk=np.concatenate([k1,k2]);y=np.concatenate([v1,v2])
    for t in range(6): x[qt+t,cols]=0;x[qt+t,cols,qk]=1;x[qt+t,cols,7]=1
    x[np.arange(T)[:,None]>(qt+5)[None,:]]=0
    return tuple(torch.as_tensor(a) for a in (x,y,qt+5,np.tile(conflict,2)))

def loss_fn(model,seed):
    x,y,read,c=batch(seed); l=nn.functional.cross_entropy(model(x,read),y,reduction='none');wt=1+3*c.float();return (l*wt).sum()/wt.sum()

def main(path):
    torch.set_num_threads(2);start=time.perf_counter()
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None: raise ValueError('Corrupt archive')
        meta=json.loads(z.read('manifest.json')); assert meta['phase']=='3C';source=meta['source'];ins=source['input_indices'];outs=source['output_indices']
        assert source['prior_audit']['metadata']['dataset']=='male-cns:v1.0'
        with np.load(io.BytesIO(z.read('graph_masks.npz')),allow_pickle=False) as f: graphs={k:f[k].copy() for k in f.files}
    assert set(graphs)=={'MaleCNS','rewired_00','rewired_01','rewired_02'}; ref=graphs['MaleCNS'];assert len({a.tobytes() for a in graphs.values()})==4
    for a in graphs.values(): assert a.shape==(160,160) and np.isin(a,[0,1]).all() and a.sum()==2601 and all(np.array_equal(a.sum(axis),ref.sum(axis)) for axis in (0,1))
    for bad in [([('r0','exec','g')],('r0','m','v')),([('r0','add','r1','g')],('r0','m','v'))]:
        try: validate(bad)
        except ValueError: pass
        else: raise AssertionError('invalid program accepted')
    w=torch.ones(2)
    try: execute(([('r0','div','g','zero')],('r0','m','v')),w,w,w,w,1)
    except FloatingPointError: pass
    else: raise AssertionError('nonfinite rule accepted')
    rows=[]
    for name,mask in graphs.items():
        for nm,prog,opt_cls,kw in [('SGD',SGD,torch.optim.SGD,{}),('Momentum',MOM,torch.optim.SGD,{'momentum':.9}),('Adam',ADAM,torch.optim.Adam,{})]:
            a=GraphRNN(mask,ins,outs,2026112001); b=GraphRNN(mask,ins,outs,2026112001); opt=opt_cls(b.parameters(),lr=.006,**kw);m=torch.zeros_like(a.w);v=torch.zeros_like(a.w);max_err=0.
            for step in range(1,9):
                seed=880120000+step;a.zero_grad(set_to_none=True);opt.zero_grad();loss_fn(a,seed).backward();loss_fn(b,seed).backward();nn.utils.clip_grad_norm_(a.parameters(),1.);nn.utils.clip_grad_norm_(b.parameters(),1.)
                assert (a.w.grad[a.mask==0]==0).all()
                with torch.no_grad(): w,m,v=execute(prog,a.w,a.w.grad,m,v,step);a.w.copy_(w)
                opt.step();max_err=max(max_err,float((a.w-b.w).detach().abs().max()))
                assert torch.allclose(a.w,b.w,atol=2e-5,rtol=2e-5),(name,nm,step,max_err)
            rows.append({'graph':name,'rule':nm,'updates':8,'max_abs_weight_difference':max_err,'pass':True})
    report={'scope':'V2.0 interpreter engineering smoke; no optimizer discovery, no RSI, no final scores','archive_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'torch':torch.__version__,'device':'cpu','graph_count':len(graphs),'nodes':160,'edges_per_graph':2601,'invalid_program_tests':'passed','nonfinite_test':'passed','runs':rows,'max_abs_weight_difference':max(r['max_abs_weight_difference'] for r in rows),'wall_seconds':time.perf_counter()-start}
    out=Path(__file__).with_name('preflight_results.json');out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__': main(sys.argv[1])
