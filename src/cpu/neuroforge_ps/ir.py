"""Safe, bounded, canonical vector-expression IR (no Python eval/exec)."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, math
from typing import Any
import numpy as np

INPUTS = frozenset(('g','m','v','p','m_new','v_new'))
OP_ARITY = {'neg':1, 'sign':1,'abs':1,'sqrtabs':1,'square':1,'div_abs':2}
MAX_NODES, MAX_DEPTH = 96, 9

@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple['Expr', ...] = ()
    value: float | str | None = None
    def data(self):
        if self.op in ('const','input'):return {'op':self.op,'value':self.value}
        return {'op':self.op,'args':[a.data() for a in self.args]}
    def key(self):return json.dumps(self.data(),sort_keys=True,separators=(',',':'),allow_nan=False)
    @property
    def nodes(self):return 1+sum(c.nodes for c in self.args)
    @property
    def depth(self):return 1+max((c.depth for c in self.args),default=0)


def c(n):
    v=float(n)
    if not math.isfinite(v) or abs(v)>1000:raise ValueError('Unsafe constant')
    if v==0:v=0.0
    return Expr('const',value=v)

def x(n):
    if not isinstance(n,str) or n not in INPUTS:raise ValueError(f'Unknown input {n}')
    return Expr('input',value=n)

def neg(a):
    if a.op=='const':return c(-a.value)
    if a.op=='neg':return a.args[0]
    return Expr('neg',(a,))

def add(*terms):
    if not terms:return c(0)
    flat=[]
    for t in terms:
        if t.op=='add':flat.extend(t.args)
        else:flat.append(t)
    const_sum=sum(float(t.value) for t in flat if t.op=='const')
    non=[t for t in flat if t.op!='const']
    # Pairwise identical terms are algebraically 2*x; numerically equal to x+x.
    if len(non)==2 and non[0]==non[1]:non=[mul(c(2),non[0])]
    if abs(const_sum)>0:non.append(c(const_sum))
    non.sort(key=Expr.key)
    if not non:return c(0)
    if len(non)==1:return non[0]
    return Expr('add',tuple(non))

def mul(*terms):
    if not terms:return c(1)
    flat=[]
    for t in terms:
        if t.op=='mul':flat.extend(t.args)
        else:flat.append(t)
    product=1.0
    for t in flat:
        if t.op=='const':product*=float(t.value)
    if not math.isfinite(product) or abs(product)>1000:raise ValueError('Unsafe scalar product')
    if product==0:return c(0)
    non=[t for t in flat if t.op!='const']
    if product!=1 or not non:non.append(c(product))
    non.sort(key=Expr.key)
    if len(non)==1:return non[0]
    return Expr('mul',tuple(non))

def op(name,*args):
    if name=='add':return add(*args)
    if name=='mul':return mul(*args)
    if name=='neg':return neg(args[0])
    if name not in OP_ARITY or len(args)!=OP_ARITY[name]:raise ValueError('Bad operation or arity')
    if name in ('abs','sign') and args[0].op==name:return args[0]
    if name=='square' and args[0].op=='const':return c(args[0].value**2)
    if name=='abs' and args[0].op=='const':return c(abs(args[0].value))
    if name=='neg':return neg(args[0])
    return Expr(name,tuple(args))

def parse_expr(data:Any, depth=1):
    if depth>MAX_DEPTH:raise ValueError('Expression exceeds maximum depth')
    if not isinstance(data,dict):raise ValueError('Expression must be a dictionary')
    tag=data.get('op')
    if tag=='const':
        if set(data)!= {'op','value'} or type(data['value']) not in (float,int):raise ValueError('Malformed constant')
        out=c(data['value'])
    elif tag=='input':
        if set(data)!= {'op','value'}:raise ValueError('Malformed input')
        out=x(data['value'])
    elif tag in OP_ARITY or tag in ('add','mul'):
        if set(data)!= {'op','args'} or not isinstance(data['args'],list):raise ValueError('Malformed expression')
        arguments=data['args']
        if tag in ('add','mul'):
            if not 2<=len(arguments)<=MAX_NODES:raise ValueError('Bad n-ary arity')
        elif len(arguments)!=OP_ARITY[tag]:raise ValueError('Bad arity')
        args=[parse_expr(item,depth+1) for item in arguments]
        out=op(tag,*args)
    else:raise ValueError(f'Disallowed operation: {tag!r}')
    if out.nodes>MAX_NODES or out.depth>MAX_DEPTH:raise ValueError('Expression complexity limit')
    return out

def ev(expr:Expr,env:dict[str,np.ndarray],n:int):
    """Every expression is a dimension-n vector; constants broadcast. Strict whitelist."""
    t=expr.op
    if t=='const':return np.full(n,expr.value,dtype=np.float64)
    if t=='input':return env[expr.value]
    a=[ev(node,env,n) for node in expr.args]
    with np.errstate(all='ignore'):
        if t=='add':return np.sum(np.stack(a),axis=0)
        if t=='mul':return np.prod(np.stack(a),axis=0)
        if t=='neg':return -a[0]
        if t=='abs':return np.abs(a[0])
        if t=='sqrtabs':return np.sqrt(np.abs(a[0]))
        if t=='square':return np.square(a[0])
        if t=='sign':return np.sign(a[0])
        if t=='div_abs':return a[0]/np.maximum(np.abs(a[1]),1e-8)
    raise ValueError('Unreachable opcode')

@dataclass(frozen=True)
class Program:
    m_next:Expr
    v_next:Expr
    direction:Expr
    def __post_init__(self):
        for e in (self.m_next,self.v_next,self.direction):
            if e.nodes>MAX_NODES or e.depth>MAX_DEPTH:raise ValueError('Program expression too complex')
        for expr in (self.m_next,self.v_next):
            if any(z in ('m_new','v_new') for z in inputs(expr)):
                raise ValueError('State transitions must not refer to new states')
        # Dead-state elimination: a state with no path to the direction at any
        # present/future step cannot affect the neural parameter trajectory.
        live=set(inputs(self.direction))
        changed=True
        while changed:
            old=set(live)
            if 'm' in live or 'm_new' in live:live.update(inputs(self.m_next))
            if 'v' in live or 'v_new' in live:live.update(inputs(self.v_next))
            changed=(live!=old)
        if 'm' not in live and 'm_new' not in live:object.__setattr__(self,'m_next',x('m'))
        if 'v' not in live and 'v_new' not in live:object.__setattr__(self,'v_next',x('v'))
    def data(self):return {'m_next':self.m_next.data(),'v_next':self.v_next.data(),'direction':self.direction.data()}
    def digest(self):return hashlib.sha256(json.dumps(self.data(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    @classmethod
    def from_data(cls,data):
        if not isinstance(data,dict) or set(data)!= {'m_next','v_next','direction'}:raise ValueError('Invalid program fields')
        return cls(*(parse_expr(data[z]) for z in ('m_next','v_next','direction')))

def inputs(expr):
    if expr.op=='input':return {expr.value}
    result=set()
    for child in expr.args:result.update(inputs(child))
    return result

def one_step(prog:Program,p:np.ndarray,g:np.ndarray,m:np.ndarray,v:np.ndarray,lr:float):
    if not math.isfinite(lr) or not 0<lr<=2:raise ValueError('Invalid fixed learning rate')
    shape=p.shape
    if p.ndim!=1 or p.size==0 or any(a.shape!=shape for a in (g,m,v)):raise ValueError('Vector-shape mismatch')
    if any(not np.all(np.isfinite(a)) for a in (p,g,m,v)):raise FloatingPointError('Nonfinite input')
    n=p.size
    env=dict(p=p,g=g,m=m,v=v)
    mm=ev(prog.m_next,env,n)
    vv=ev(prog.v_next,env,n)
    env.update(m_new=mm,v_new=vv)
    dd=ev(prog.direction,env,n)
    pp=p-lr*dd
    if any(not np.all(np.isfinite(a)) for a in (mm,vv,dd,pp)):
        raise FloatingPointError('Nonfinite program transition')
    if any(np.max(np.abs(a),initial=0)>1e8 for a in (mm,vv,dd,pp)):
        raise FloatingPointError('Explosive optimizer transition')
    return pp,mm,vv,dd

def probe_behavior(prog:Program,seed=4101):
    """Deterministic numerical fingerprint: evidence of difference, NOT proof of equivalence."""
    rng=np.random.default_rng(seed)
    traces=[]
    for _ in range(4):
        p,g,m,v=(rng.normal(size=7) for __ in range(4))
        try:
            pp,mm,vv,dd=one_step(prog,p,g,m,v,lr=.037)
            trace=np.concatenate((pp,mm,vv,dd))
            traces.append(trace)
        except FloatingPointError:return None
    return np.concatenate(traces)

def numerical_distinct(a:Program,b:Program,rtol=1e-8,atol=1e-9):
    qa,qb=probe_behavior(a),probe_behavior(b)
    if qa is None or qb is None:return False
    return not np.allclose(qa,qb,rtol=rtol,atol=atol)
