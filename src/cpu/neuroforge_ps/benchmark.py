"""Protected CPU research diagnostics; deterministic task generation and sealed holdout."""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .ir import Program, one_step

@dataclass(frozen=True)
class Task:
    family: str
    seed: int
    dimension: int
    A: np.ndarray | None = None
    target: np.ndarray | None = None
    X: np.ndarray | None = None
    y: np.ndarray | None = None


def make_task(family:str,seed:int,d=8):
    if d!=8:raise ValueError('V0.1 tasks use dimension 8')
    rng=np.random.default_rng(seed)
    if family=='quadratic':
        mat=rng.normal(size=(d,d));q,_=np.linalg.qr(mat)
        A=q@np.diag(np.geomspace(.15,8.,d))@q.T
        target=rng.normal(scale=.6,size=d)
        return Task(family,seed,d,A=A,target=target)
    if family=='logistic':
        X=rng.normal(size=(96,d))
        true_beta=rng.normal(scale=.8,size=d)
        prob=1/(1+np.exp(-np.clip(X@true_beta,-40,40)))
        labels=(rng.random(96)<prob).astype(float)
        return Task(family,seed,d,X=X,y=labels)
    raise ValueError('Unknown task family')


def value_grad(task:Task,p:np.ndarray):
    if task.family=='quadratic':
        delta=p-task.target
        return float(.5*delta@(task.A@delta)),task.A@delta
    if task.family=='logistic':
        z=task.X@p
        # stable BCE with logits, ridge strength .02
        losses=np.logaddexp(0,z)-task.y*z
        proba=1/(1+np.exp(-np.clip(z,-50,50)))
        loss=float(np.mean(losses)+.01*np.dot(p,p))
        gradient=(task.X.T@(proba-task.y))/len(task.y)+.02*p
        return loss,gradient
    raise ValueError('Unknown task family')


def run_trial(program:Program,family:str,seed:int,lr=.035,steps=80):
    if steps<=0 or steps>1000:raise ValueError('Invalid step count')
    task=make_task(family,seed)
    rng=np.random.default_rng(seed+9_000_000)
    p=rng.normal(scale=.13,size=task.dimension)
    m=np.zeros_like(p);v=np.zeros_like(p)
    start,_=value_grad(task,p)
    if not math.isfinite(start) or start<=0:raise ValueError('Invalid initial loss')
    losses=[]
    for _ in range(steps):
        val,grad=value_grad(task,p)
        if not math.isfinite(val):return dict(status='failure',reason='nonfinite_loss',q=None)
        try:p,m,v,_=one_step(program,p,grad,m,v,lr)
        except FloatingPointError:return dict(status='failure',reason='nonfinite_or_explosive_rule',q=None)
        next_loss,_=value_grad(task,p)
        if not math.isfinite(next_loss) or next_loss>1e7:
            return dict(status='failure',reason='divergent_loss',q=None)
        losses.append(float(next_loss))
    q=float(1-np.mean(losses)/start)
    return {'status':'ok','q':q,'initial_loss':float(start),'final_loss':losses[-1],
            'curve': [float(losses[i]) for i in range(0,len(losses),10)],'steps':steps}


def score_on_block(program:Program,seeds:tuple[int,int],steps=80):
    if len(seeds)!=2:raise ValueError('Must use two seed blocks')
    details=[]
    for family in ('quadratic','logistic'):
        for seed in seeds:
            r=run_trial(program,family,seed,steps=steps)
            details.append({'family':family,'seed':seed,'status':r['status'],'q':r['q']})
    if any(row['q'] is None for row in details):return float('-inf'),details
    return float(np.mean([row['q'] for row in details])),details
