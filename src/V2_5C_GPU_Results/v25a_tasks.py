"""NeuroForge V2.5A independent benchmark SENSITIVITY diagnostic (not an RSI experiment).

Frozen Phase3C selective recall and V2.4 balanced delayed two-cue XOR are reused.
Stress transforms never modify targets, label/conflict masks, read indices,
original cue content retained after sparsification, or query content.
All perturbations are target-blind and deterministic from (seed, stress mode).
"""
from __future__ import annotations
import numpy as np
import torch
import v21_engine as v1
import v24_eval as v24

FAMILIES=('recall','xor')
PROFILES=('standard','sparse_cues','interference','sparse_interference')


def batch(family:str,profile:str,seed:int,n:int,lo:int,hi:int,device:torch.device):
    if family not in FAMILIES or profile not in PROFILES:
        raise ValueError('unsupported family or profile')
    if n%4!=0 or lo<1 or hi<lo:raise ValueError('invalid task shape/delay')
    x,y,read,conf = v24.batch(family,seed,n,lo,hi,device)
    if profile=='standard':return x,y,read,conf
    x=x.clone()
    if profile in ('sparse_cues','sparse_interference'):
        # Keep the fourth exposure of each of the two original cue windows.
        # Preserve the query and read time exactly.
        x[[0,1,2,5,6,7],:,:]=0.
    if profile in ('interference','sparse_interference'):
        # Distractors occupy ONLY the delay after the two true cues and before
        # that sample's query. They have independent keys, values and timing;
        # the target and scoring mask are never read by this generator.
        rng=np.random.default_rng(int(seed)+103771)
        T=int(x.shape[0]);qstart=read.detach().cpu().numpy().astype(np.int64)-5
        t=np.arange(T)[:,None]
        active=(t>=9)&(t<qstart[None,:])&(rng.random((T,n))<.30)
        ts,ns=np.nonzero(active)
        if len(ts):
            keys=rng.integers(0,4,len(ts));values=rng.integers(0,2,len(ts))
            ti=torch.as_tensor(ts,dtype=torch.long,device=device)
            ni=torch.as_tensor(ns,dtype=torch.long,device=device)
            ki=torch.as_tensor(keys,dtype=torch.long,device=device)
            vi=torch.as_tensor(values,dtype=torch.long,device=device)
            x[ti,ni,:]=0.
            x[ti,ni,ki]=1.
            x[ti,ni,4+vi]=1.
            x[ti,ni,6]=.65  # salient false cues make maintaining the original memory harder
    return x,y,read,conf


def run_tests(device:torch.device):
    records=[]
    for fam in FAMILIES:
        for seed in (17,23,31):
            original=batch(fam,'standard',seed,64,3,12,device)
            for profile in PROFILES:
                a=batch(fam,profile,seed,64,3,12,device)
                b=batch(fam,profile,seed,64,3,12,device)
                assert all(torch.equal(p,q) for p,q in zip(a,b)),(fam,profile,seed,'not deterministic')
                assert all(torch.equal(a[i],original[i]) for i in (1,2,3)),(fam,profile,seed,'target/read changed')
                # Main true cue at timestep 3 and 8 and every query action remain unchanged.
                assert torch.equal(a[0][[3,8]],original[0][[3,8]])
                for j in range(64):
                    qstart=int(a[2][j])-5
                    assert torch.equal(a[0][qstart:qstart+6,j],original[0][qstart:qstart+6,j])
                if 'sparse' in profile:assert bool(torch.all(a[0][[0,1,2,5,6,7]]==0))
                if 'interference' in profile:
                    assert not torch.equal(a[0],original[0]),'stress does nothing'
                if fam=='xor':
                    _,y,_,c=a
                    assert int(y.sum())==32 and int(c.sum())==32 and int((c&y.bool()).sum())==16
                records.append({'family':fam,'profile':profile,'seed':seed,'ok':True})
    return {'passed':len(records),'cases':records,'note':'Tests preserve original targets, query, read time and both true late cues; transformations are deterministic.'}
