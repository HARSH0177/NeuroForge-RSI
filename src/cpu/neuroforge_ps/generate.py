"""Bounded subtree-mutation and crossover in a real equation grammar."""
from __future__ import annotations
import numpy as np
from .ir import Program, Expr, c, x, add, mul, neg, op, probe_behavior

TERMINALS = (0., .01, .1, .25, .5, .9, .99, 1., 2., -1.)
UNARIES=('sign','abs','sqrtabs','square','neg')
BINARIES=('add','mul','div_abs')


def random_expr(rng:np.random.Generator, state:bool, depth=0):
    symbols=('g','m','v','p') if state else ('g','m','v','p','m_new','v_new')
    if depth>=2 or rng.random()<.33:
        if rng.random()<.7:return x(str(rng.choice(symbols)))
        return c(float(rng.choice(TERMINALS)))
    if rng.random()<.45:
        kind=str(rng.choice(UNARIES))
        return op(kind,random_expr(rng,state,depth+1))
    kind=str(rng.choice(BINARIES))
    a=random_expr(rng,state,depth+1); b=random_expr(rng,state,depth+1)
    return op(kind,a,b)

def paths(expr:Expr,loc=()):
    yield loc
    for i,child in enumerate(expr.args):yield from paths(child,loc+(i,))

def replace(expr:Expr,path:tuple[int,...],replacement:Expr):
    if not path:return replacement
    args=list(expr.args)
    args[path[0]]=replace(args[path[0]],path[1:],replacement)
    return op(expr.op,*args)

def mutate(parent:Program,rng:np.random.Generator):
    which=int(rng.choice(3,p=[.20,.20,.60]))
    expr=(parent.m_next,parent.v_next,parent.direction)[which]
    state=which<2
    for _ in range(24):
        ps=list(paths(expr));loc=ps[int(rng.integers(len(ps)))]
        replacement=random_expr(rng,state)
        try:
            new=replace(expr,loc,replacement)
            parts=[parent.m_next,parent.v_next,parent.direction];parts[which]=new
            proposal=Program(*parts)
            if proposal.digest()!=parent.digest() and probe_behavior(proposal) is not None:return proposal
        except (ValueError,OverflowError):pass
    return parent

def crossover(a:Program,b:Program,rng:np.random.Generator):
    """Structured crossover: take one entire state equation or update equation."""
    which=int(rng.integers(3));p=[a.m_next,a.v_next,a.direction]
    p[which]=(b.m_next,b.v_next,b.direction)[which]
    try:return Program(*p)
    except ValueError:return a

def seed_programs():
    from .references import refs
    base=refs();g,m,v,mn,vn=(x(z) for z in ('g','m','v','m_new','v_new'))
    base['hybrid_moment_sign']=Program(base['momentum09'].m_next,v,add(g,mul(c(.25),op('sign',mn))))
    base['normalized_grad']=Program(m,base['rmsprop99'].v_next,op('div_abs',g,add(op('sqrtabs',vn),c(.1))))
    base['gradient_sign_mix']=Program(m,v,add(mul(c(.5),g),mul(c(.5),op('sign',g))))
    return base

def generate_unique(seed=20261128,count=28):
    """Generate programs not structurally/numerically identical to reference seeds on probes."""
    rng=np.random.default_rng(seed)
    seeds=seed_programs()
    known=list(seeds.values())
    seen={p.digest() for p in known}
    behavior=[probe_behavior(p) for p in known]
    generated=[]; attempts=0
    while len(generated)<count and attempts<count*120:
        attempts+=1
        parent=known[int(rng.integers(len(known)))]
        if rng.random()<.18 and len(known)>1:
            other=known[int(rng.integers(len(known)))]
            candidate=crossover(parent,other,rng)
        else:candidate=mutate(parent,rng)
        h=candidate.digest()
        if h in seen:continue
        fp=probe_behavior(candidate)
        if fp is None:continue
        # Numerical near-equivalence rejects cheap disguised duplicate but is NOT a proof.
        if any(q is not None and np.allclose(fp,q,atol=1e-9,rtol=1e-8) for q in behavior):continue
        generated.append(candidate);known.append(candidate);seen.add(h);behavior.append(fp)
    if len(generated)<count:raise RuntimeError(f'Only generated {len(generated)} unique programs after {attempts} attempts')
    return generated,attempts
