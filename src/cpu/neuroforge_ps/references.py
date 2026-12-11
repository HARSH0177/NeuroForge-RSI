"""Known optimizer equations with independently coded numerical oracles."""
from __future__ import annotations
import numpy as np
from .ir import Program, x, c, add, mul, op, one_step

g,m,v,mn,vn=(x(t) for t in ('g','m','v','m_new','v_new'))

def refs():
    return {
        'sgd': Program(m,v,g),
        'momentum09':Program(add(mul(c(.9),m),mul(c(.1),g)),v,mul(c(10),mn)),
        'signsgd':Program(m,v,op('sign',g)),
        'rmsprop99':Program(m,add(mul(c(.99),v),mul(c(.01),op('square',g))),op('div_abs',g,add(op('sqrtabs',vn),c(1e-6)))),
        'lion':Program(add(mul(c(.99),m),mul(c(.01),g)),v,op('sign',add(mul(c(.9),m),mul(c(.1),g)))),
    }

def oracle(name,p,g,m,v,lr):
    """Independent explicit numpy implementations; no expression-IR evaluator used."""
    if name=='sgd':return p-lr*g,m.copy(),v.copy(),g
    if name=='momentum09':
        mm=.9*m+.1*g
        return p-lr*(10*mm),mm,v.copy(),10*mm
    if name=='signsgd':
        d=np.sign(g)
        return p-lr*d,m.copy(),v.copy(),d
    if name=='rmsprop99':
        vv=.99*v+.01*np.square(g)
        d=g/(np.sqrt(np.abs(vv))+1e-6)
        return p-lr*d,m.copy(),vv,d
    if name=='lion':
        mm=.99*m+.01*g
        d=np.sign(.9*m+.1*g)
        return p-lr*d,mm,v.copy(),d
    raise ValueError('Unknown reference optimizer')

def numerical_parity_tests(seeds=(71,72,73),steps=12):
    checked=0
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for name,prog in refs().items():
            p=rng.normal(size=13);m=rng.normal(size=13);v=np.abs(rng.normal(size=13))
            p2,m2,v2=p.copy(),m.copy(),v.copy()
            for _ in range(steps):
                grad=rng.normal(size=13)
                aa=one_step(prog,p,grad,m,v,.019)
                bb=oracle(name,p2,grad,m2,v2,.019)
                for ai,bi in zip(aa,bb):
                    if not np.allclose(ai,bi,atol=1e-10,rtol=1e-10):
                        raise AssertionError(f'Numerical parity failed for {name}')
                p,m,v=aa[:3];p2,m2,v2=bb[:3]
                checked+=1
    return checked
