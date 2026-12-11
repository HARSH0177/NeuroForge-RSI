import hashlib,io,json,time,zipfile,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
MODES=('MaleCNS','rewired_00','rewired_01','rewired_02')
QUERY_TICKS=6

def load_3b(path):
    path=Path(path)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        audit=json.loads(z.read('manifest.json'))['audit']
        with np.load(io.BytesIO(z.read('graph_masks.npz')),allow_pickle=False) as data:
            assert set(data.files)==set(MODES)
            graphs={k:data[k].copy() for k in MODES}
        assert audit['n']==160 and audit['edges']==2601 and audit['metadata']['dataset']=='male-cns:v1.0'
        assert audit['port_source']=='new synthetic ports, seeded uniform selection'
        p=np.random.default_rng(40731).choice(160,10,replace=False)
        ins,outs=p[:8].tolist(),p[8:].tolist();ref=graphs['MaleCNS']
        for name,a in graphs.items():
            assert a.shape==(160,160) and np.isin(a,[0,1]).all()
            assert a.sum()==2601 and np.array_equal(a.sum(0),ref.sum(0)) and np.array_equal(a.sum(1),ref.sum(1))
            reach=np.eye(160,dtype=bool);power=reach.copy()
            for _ in range(QUERY_TICKS-1):
                power=(a.astype(np.int32)@power.astype(np.int32))>0;reach|=power
            assert reach[np.ix_(outs,ins)].all(),f'{name}: query window too short'
            with np.load(io.BytesIO(z.read(f'{name}_seed11_weights.npz')),allow_pickle=False) as w:
                assert np.array_equal(w['mask'],a)
        assert len({a.tobytes() for a in graphs.values()})==4
    return graphs,ins,outs,dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),prior_audit=audit,input_indices=ins,output_indices=outs)

def make_batch(seed,n,lo,hi,device):
    # Each history occurs twice, with different queries. Half conflict.
    assert n%4==0 and lo>=1 and hi>=lo
    r=np.random.default_rng(seed);b=n//2;j=np.arange(b)
    q=9+r.integers(lo,hi+1,b);T=9+hi+QUERY_TICKS
    x=np.zeros((T,b,8),np.float32)
    keys=r.integers(0,4,(T,b));vals=r.integers(0,2,(T,b))
    x[np.arange(T)[:,None],j[None,:],keys]=.25;x[np.arange(T)[:,None],j[None,:],4+vals]=.25
    k1=r.integers(0,4,b);k2=(k1+r.integers(1,4,b))%4
    v1=r.integers(0,2,b);conflict=np.arange(b)%2==0;r.shuffle(conflict);v2=v1^conflict.astype(int)
    for start,k,v in [(0,k1,v1),(5,k2,v2)]:
        for t in range(start,start+4):
            x[t]=0;x[t,j,k]=1;x[t,j,4+v]=1;x[t,:,6]=1
    x=np.concatenate([x,x],axis=1);qt=np.tile(q,2);cols=np.arange(n)
    qk=np.concatenate([k1,k2]);y=np.concatenate([v1,v2]);last=np.tile(v2,2)
    for t in range(QUERY_TICKS):
        x[qt+t,cols]=0;x[qt+t,cols,qk]=1;x[qt+t,cols,7]=1
    x[np.arange(T)[:,None]>(qt+QUERY_TICKS-1)[None,:]]=0
    return tuple(torch.as_tensor(a,device=device) for a in (x,y,qt,qt+QUERY_TICKS-1,np.tile(conflict,2),last))

class MaskedRNN(nn.Module):
    def __init__(self,mask,inputs,outputs,seed,device,gated=True):
        super().__init__()
        n=len(mask); self.gated=gated
        self.register_buffer('mask',torch.tensor(mask,dtype=torch.float32,device=device))
        self.register_buffer('scale',self.mask.sum(1).clamp_min(1).rsqrt()[:,None])
        # Same raw draw across graphs with same initialization seed.
        g=np.random.default_rng(seed)
        self.w=nn.Parameter(torch.tensor(g.normal(0,0.8,(n,n)).astype(np.float32),device=device))
        B=torch.zeros((8,n),device=device);B[torch.arange(8,device=device),torch.tensor(inputs,device=device)]=1
        self.register_buffer('B',B)
        self.register_buffer('out_idx',torch.tensor(outputs,device=device))
    def forward(self,x,qt):
        w=self.w*self.mask*self.scale
        h=torch.zeros((x.shape[1],self.mask.shape[0]),device=x.device)
        states=[]
        drive=x@self.B
        for t in range(x.shape[0]):
            gate=(0.02+0.63*(x[t,:,6:7]+x[t,:,7:8])) if self.gated else 0.65; h=(1-gate)*h+gate*torch.tanh(h@w.T+1.5*drive[t])
            states.append(h[:,self.out_idx]*5)
        return torch.stack(states)[qt,torch.arange(x.shape[1],device=x.device)]

class GRUControl(nn.Module):
    def __init__(self,seed,device):
        super().__init__();torch.manual_seed(seed)
        self.gru=nn.GRU(8,32);self.out=nn.Linear(32,2);self.to(device)
    def forward(self,x,read):
        h,_=self.gru(x);return self.out(h[read,torch.arange(x.shape[1],device=x.device)])

def model_for(name,graphs,ins,outs,seed,device):
    return GRUControl(seed,device) if name=='GRU_positive_control' else MaskedRNN(graphs['MaleCNS' if name=='MaleCNS_ungated' else name],ins,outs,seed,device,gated=name!='MaleCNS_ungated')

@torch.no_grad()
def timing_test(m,device,seed):
    x,y,q,read,c,last=make_batch(seed,64,3,6,device);b=len(y)//2
    now=m(x,q);later=m(x,read)
    return dict(immediate_max_delta=float((now[:b]-now[b:]).abs().max()),delayed_max_delta=float((later[:b]-later[b:]).abs().max()))

@torch.no_grad()
def evaluate(m,seed,lo,hi,device,n):
    assert n%64==0
    a=np.zeros(6)
    for offset in range(n//64):
        x,y,q,read,c,last=make_batch(seed+offset,64,lo,hi,device);b=len(y)//2
        z=m(x,read);ok=z.argmax(-1)==y
        a+=np.array([nn.functional.cross_entropy(z,y).item()*len(y),ok.sum().item(),ok[c].sum().item(),c.sum().item(),(ok[:b]&ok[b:]&c[:b]).sum().item(),(last==y).sum().item()])
    return dict(loss=a[0]/n,accuracy=a[1]/n,conflicting_accuracy=a[2]/a[3],both_queries_correct_conflict=a[4]/(a[3]/2),last_write_baseline=a[5]/n,n=n)

def train(name,graphs,ins,outs,seed,cfg,device):
    m=model_for(name,graphs,ins,outs,seed,device);opt=torch.optim.Adam(m.parameters(),lr=cfg['lr']);hist=[];best=None;best_loss=float('inf')
    for step in range(cfg['steps']+1):
        if step%cfg['val_every']==0 or step==cfg['steps']:
            val=evaluate(m,72000000+1000*seed,3,12,device,cfg['val_n']);hist.append(dict(step=step,**val))
            if val['loss']<best_loss:
                best_loss=val['loss'];best_step=step;best={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        if step==cfg['steps']:break
        lo,hi=(1,4) if step<cfg['steps']//4 else ((2,8) if step<cfg['steps']//2 else (3,12))
        x,y,q,read,c,last=make_batch(51000000+100000*seed+step,cfg['batch'],lo,hi,device)
        opt.zero_grad(set_to_none=True);losses=nn.functional.cross_entropy(m(x,read),y,reduction='none'); weights=1+3*c.float();loss=(losses*weights).sum()/weights.sum();assert torch.isfinite(loss)
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
    m.load_state_dict(best);return m,hist,best_step

def run(graphs,ins,outs,audit,cfg,device,out,do_final=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();hist=[];frozen={};checks=[];sel=[]
    prechecks={}
    for name in cfg['models']:
        for seed in cfg['seeds']:
            check=timing_test(model_for(name,graphs,ins,outs,seed,device),device,96381+seed)
            if name!='GRU_positive_control':
                assert check['immediate_max_delta']<1e-6 and check['delayed_max_delta']>1e-7,(name,check)
            prechecks[name,seed]=check
    print('All query causality checks passed before training.',flush=True)
    for name in cfg['models']:
        for seed in cfg['seeds']:
            check=prechecks[name,seed]
            m,h,step=train(name,graphs,ins,outs,seed,cfg,device)
            hist.extend(dict(graph=name,seed=seed,**r) for r in h)
            selected=next(r for r in h if r['step']==step);sel.append(dict(graph=name,seed=seed,**selected))
            checks.append(dict(graph=name,seed=seed,**check,trained_delayed_delta=timing_test(m,device,96381+seed)['delayed_max_delta']))
            frozen[name,seed]={k:v.detach().cpu().numpy().copy() for k,v in m.state_dict().items()}
            print(name,seed,'selected validation',selected,flush=True)
    pd.DataFrame(hist).to_csv(out/'validation_curves.csv',index=False);pd.DataFrame(sel).to_csv(out/'selected_checkpoints.csv',index=False);pd.DataFrame(checks).to_csv(out/'query_causal_checks.csv',index=False)
    final=[]
    if do_final:
        for (name,seed),state in frozen.items():
            m=model_for(name,graphs,ins,outs,seed,device);m.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
            for split,lo,hi,base in [('IID',3,12,92000000),('long_delay_OOD',13,24,94000000)]:
                final.append(dict(graph=name,seed=seed,split=split,**evaluate(m,base+1000*seed,lo,hi,device,cfg['test_n'])))
            np.savez_compressed(out/f'{name}_seed{seed}_weights.npz',**state)
        pd.DataFrame(final).to_csv(out/'final_test_scores.csv',index=False)
    np.savez_compressed(out/'graph_masks.npz',**graphs)
    manifest=dict(phase='3C',source=audit,config=cfg,query_ticks=QUERY_TICKS,device=str(device),device_name=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',torch_version=str(torch.__version__),wall_seconds=time.perf_counter()-start,final_evaluated=do_final,notes='Synthetic ports; engineered global write/query retention gate (0.02 during delay, 0.65 during writes/query), same across graph controls. Ungated MaleCNS ablation uses constant 0.65. GRU is a task positive control, not parameter/graph matched. Paired queries, conflict-weighted training loss (4x), curriculum, validation-only checkpoint selection. No RSI yet.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));return pd.DataFrame(hist),pd.DataFrame(sel),pd.DataFrame(final),manifest
