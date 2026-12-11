"""V2.4 protected neural evaluator, two task families, immutable for EditorIR.

'recall': archived Phase3C conflict recall task, exact v21.batch.
'xor': novel within-project two-cue delayed XOR task; no XOR label in query.
This is not a complete biological simulation or an external cognitive benchmark.
"""
from __future__ import annotations
import math,time
import numpy as np
import torch
from torch import nn
import v21_engine as v1

FAMILIES=('recall','xor')

def xor_batch(seed,n,lo,hi,device):
    assert n%4==0 and lo>=1 and hi>=lo
    r=np.random.default_rng(seed)
    q=9+r.integers(lo,hi+1,n)
    T=9+hi+6
    x=np.zeros((T,n,8),np.float32)
    # Generate weak irrelevant distractors exactly before overwrite by real cues.
    random_k=r.integers(0,4,(T,n));random_v=r.integers(0,2,(T,n))
    idx=np.arange(n)
    x[np.arange(T)[:,None],idx[None,:],random_k]=.25
    x[np.arange(T)[:,None],idx[None,:],4+random_v]=.25
    k1=r.integers(0,4,n);k2=(k1+r.integers(1,4,n))%4
    v1=r.integers(0,2,n)
    parity=np.r_[np.zeros(n//2,dtype=np.int64),np.ones(n//2,dtype=np.int64)]
    r.shuffle(parity)
    # Evaluation-mask c is *independent of target*: balance it within each
    # target stratum so an always-one prediction cannot game conflict_loss.
    c=np.zeros(n,dtype=bool)
    for target in (0,1):
        ix=np.where(parity==target)[0].copy();r.shuffle(ix)
        c[ix[:len(ix)//2]]=True
    v2=v1^parity
    for start,key,values in ((0,k1,v1),(5,k2,v2)):
        for t in range(start,start+4):
            x[t]=0;x[t,idx,key]=1;x[t,idx,4+values]=1;x[t,:,6]=1
    for t in range(6):
        x[q+t,idx]=0
        x[q+t,idx,k1]=1   # key does not reveal whether two cue values agree
        x[q+t,idx,7]=1
    x[np.arange(T)[:,None]>(q+5)[None,:]]=0
    return tuple(torch.as_tensor(a,device=device) for a in (x,parity,q+5,c))

def batch(family,seed,n,lo,hi,device):
    if family=='recall':return v1.batch(seed,n,lo,hi,device)
    if family=='xor':return xor_batch(seed,n,lo,hi,device)
    raise ValueError('unknown protected task family')

def trial(item,graph,block,family,graphs,ins,outs,cfg,device):
    if family not in FAMILIES:raise ValueError('Invalid task family')
    s=v1.seeds(block);model=v1.Graph(graphs[graph],ins,outs,s['init'],device)
    m=torch.zeros_like(model.w);v=m.clone();rule=v1.Rule(item['program'],device)
    rows=[];completed=0;attempted=0;train_examples=ticks=0;status='ok';reason=None
    val=batch(family,s['val'],cfg['val_n'],3,12,device)
    ood=batch(family,s['ood'],cfg['val_n'],13,24,device)
    v1.sync(device);start=time.perf_counter()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        rows.append(dict(step=0,**v1.evaluate(model,val)))
        for step in range(1,cfg['long']+1):
            lo,hi=(1,4) if step<=cfg['long']//4 else ((2,8) if step<=cfg['long']//2 else (3,12))
            data=batch(family,s['train']+step,cfg['batch'],lo,hi,device)
            attempted+=1;train_examples+=cfg['batch'];ticks+=len(data[0])*cfg['batch']
            model.zero_grad(set_to_none=True);loss=v1.train_loss(model,data)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
            nw,m,v=rule.step(model.w,model.w.grad,m,v,step)
            with torch.no_grad():model.w.copy_(nw)
            completed=step
            if step%cfg['grid']==0:rows.append(dict(step=step,**v1.evaluate(model,val)))
        ood_result=v1.evaluate(model,ood)
    except FloatingPointError as ex:
        status='numerical_failure';reason=str(ex);ood_result=None
    v1.sync(device);elapsed=time.perf_counter()-start
    short_q=v1.score(rows,cfg['short']) if any(r['step']==cfg['short'] for r in rows) else -3.
    long_q=v1.score(rows,cfg['long']) if status=='ok' else -3.
    return dict(name=item['name'],hash=item['hash'],graph=graph,block=block,task_family=family,
                seeds=s,status=status,reason=reason,attempted_updates=attempted,
                completed_updates=completed,train_examples=train_examples,
                recurrent_example_ticks=ticks,rule_instruction_invocations=attempted*len(rule.p[0]),
                active_parameters=int(model.w.numel()),stored_dense_recurrent_entries=160*160,
                validation_examples=len(rows)*cfg['val_n']+(cfg['val_n'] if ood_result else 0),
                short_q=short_q,long_q=long_q,curve=rows,ood_dev=ood_result,
                elapsed_seconds=elapsed,
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None)

def validation_tests(device):
    a=xor_batch(1337,16,1,4,device);b=xor_batch(1337,16,1,4,device)
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    x,y,q,c=a
    assert int(y.sum())==8 and int(c.sum())==8 and int((c & y.bool()).sum())==4
    assert x.shape[-1]==8 and not bool(x[9:].isnan().any())
    # XOR not a trivial function of first cue or second cue by itself.
    cases=[]
    for seed in range(14,20):
        x,y,q,c=xor_batch(seed,64,1,4,device)
        cases.append((int(y.sum()),int(c.sum()),int((c & y.bool()).sum())))
    assert all(a==b==32 and z==16 for a,b,z in cases)
    return {'two_cue_xor_balanced':True,'deterministic_by_seed':True,
            'shape':[int(z) for z in a[0].shape],'six_additional_balanced_seeds':cases,
            'note':'XOR is an engineered within-project task. This is not evidence of broad cognitive transfer.'}
