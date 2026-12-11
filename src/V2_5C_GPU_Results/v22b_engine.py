"""NeuroForge-RSI V2.2b: semantic RuleIR edits and two-arm lineage search.

* Fixed first-order discovery algorithms. No recursive EditorIR/self-modifying search.
* Every numerically viable neural candidate completes 600 updates on CUDA.
* Neutral learning-curve observations; no early performance screening.
* Positive control is a separately labelled deterministic quadratic fixture, NOT
  evidence of optimizer discovery on MaleCNS.

Imports identical v21_engine/v22_engine from V2.2 provenance package.
"""
from __future__ import annotations
import collections, hashlib, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
import v21_engine as v1
import v22_engine as old

VERSION = '2.2b.0'
# This expands the numerical constant vocabulary in V2.2b; never alter evaluator internals.
v1.C.update({'wd_small':0.001, 'two':2.0})
v1.INPUTS=tuple(['w','g','m','v','t']+list(v1.C))
LR_TOKENS=('lr003','lr','lr012','lr_large')
BETA_TOKENS=('b1','b95','b99','b2')


def static_validate(p):
    v1.validate(p)
    return v1.canonical(p)


def rewrite_row(p, row_idx, replacement):
    """Replace one old SSA row by a short valid sub-DAG, remapping later users.

    Replacement contains tuples (op,arg,...) where $0,$1... refer to the newly
    created nodes in this same replacement. Other references are to OLD SSA names.
    The final new node replaces the original row's output.
    """
    code,outs=v1.canonical(p)
    if not 0<=row_idx<len(code):raise ValueError('row index out of range')
    mapping={k:k for k in v1.INPUTS};fresh=[]
    for i,(dest,op,*args) in enumerate(code):
        if i!=row_idx:
            new=f'r{len(fresh)}'
            fresh.append((new,op,*(mapping[a] for a in args)))
            mapping[dest]=new
        else:
            temp={}
            for j,(newop,*newargs) in enumerate(replacement):
                def resolve(a):
                    if isinstance(a,str) and a.startswith('$'):return temp[int(a[1:])]
                    return mapping[a]
                new=f'r{len(fresh)}'
                fresh.append((new,newop,*(resolve(a) for a in newargs)))
                temp[j]=new
            mapping[dest]=temp[len(replacement)-1]
    return v1.canonical((tuple(fresh),tuple(mapping[x] for x in outs)))


def semantic_catalog(p):
    """Enumerate bounded semantic mutations. Each entry is a one-step legal edit.

    Action set is identical for adaptive and random search. Some actions alter
    numerical constants, others change the structure of the learning equation.
    Structural and behavioral duplicate checks happen separately.
    """
    code,outs=v1.canonical(p)
    options=[]
    def offer(label,kind,construct):
        try:
            q=construct()
            if v1.digest(q)!=v1.digest(p):
                options.append((label,kind,q))
        except (ValueError,KeyError,IndexError,TypeError,ZeroDivisionError):
            pass
    # Coherent beta edits: all occurrences including Adam's bias-correction power.
    for beta in BETA_TOKENS:
        if any(beta in row[2:] for row in code):
            targets=('b1','b95','b99') if beta!='b2' else ('b2','b99','b95')
            for new_beta in targets:
                if new_beta==beta:continue
                offer(f'beta:{beta}->{new_beta}','moment',lambda b=beta,n=new_beta: v1.canonical((
                    tuple(tuple(n if x==b else x for x in row) for row in code),outs)))
    # Weight-decay changes (regularization mechanism), not arbitrary operand destruction.
    if any('wd' in row[2:] or 'wd_small' in row[2:] or 'zero' in row[2:] for row in code):
        for i,(dest,op,*args) in enumerate(code):
            if op=='mul' and ('wd' in args or 'wd_small' in args) and ('w' in args):
                for new in ('zero','wd_small','wd'):
                    a=['w' if x=='w' else new for x in args]
                    offer(f'decay:{i}->{new}','decay',lambda ix=i,a=a: v1.canonical((
                        tuple((r if j!=ix else (r[0],r[1],*a)) for j,r in enumerate(code)),outs)))
    # Target a sign transform (the key Lion mechanism); differentiable soft-sign variation.
    for i,(dest,op,*args) in enumerate(code):
        if op=='sign':
            for eps in ('eps4','eps6'):
                offer(f'softsign:{i}:{eps}','structural',lambda ix=i,a=args[0],e=eps: rewrite_row(
                    p,ix,[('abs',a),('add','$0',e),('div',a,'$1')]))
        # A broken sign is deliberately repairable, for positive-control sensitivity.
        if op=='mul' and 'zero' in args:
            other=args[0] if args[1]=='zero' else args[1]
            offer(f'restore_sign:{i}','structural',lambda ix=i,a=other:rewrite_row(p,ix,[('sign',a)]))
        # Reversing an unnecessary abs/sign can be useful; no arbitrary algebraic rewires.
        if op=='abs' and args[0] in ('g','m'):
            offer(f'abs_to_sign:{i}','structural',lambda ix=i,a=args[0]:rewrite_row(p,ix,[('sign',a)]))
    # Small controls on the final update: multiplicative scaling is a program edit.
    if len(code)<v1.MAX_INS:
        for scale in ('half','two'):
            offer(f'delta_scale:{scale}','structural',lambda sc=scale: v1.canonical((
                tuple(code)+((f'r{len(code)}','mul',outs[0],sc),),(f'r{len(code)}',outs[1],outs[2]))))
    # Coherent learning-rate edit; these are explicitly distinguished from structural novelty.
    for lr in LR_TOKENS:
        if any(lr in row[2:] for row in code):
            for new_lr in LR_TOKENS:
                if lr==new_lr:continue
                offer(f'lr:{lr}->{new_lr}','learning_rate',lambda a=lr,b=new_lr: v1.canonical((
                    tuple(tuple(b if x==a else x for x in row) for row in code),outs)))
    # Change memory update to an existing semantically meaningful signal.
    if outs[1] in [row[0] for row in code] and len(code)<v1.MAX_INS:
        for source in ('g','m'):
            offer(f'memory_state:{source}','structural',lambda a=source: v1.canonical((code,(outs[0],a,outs[2]))))
    # Deduplicate structurally equivalent candidate programs.
    dedup={}
    for label,kind,q in options:
        h=v1.digest(q)
        if h not in dedup:dedup[h]=(label,kind,q)
    return list(dedup.values())


def behavioral_signature(p):
    """Strict multi-state forward fingerprint, intended only to reject exact no-ops.

    Quantization at 1e-10 on float64 deterministic probes means this is NOT a
    proof of mathematical equivalence. Log such rejections for inspection.
    """
    device=torch.device('cpu')
    rule=v1.Rule(p,device,dtype=torch.float64)
    vals=[]
    # Mix parameter magnitude, gradient sign/scale, and nonzero optimizer states.
    for t in (1,2,20,600):
        w=torch.tensor([0.13,-0.75,1.9,-2.6,0.01],dtype=torch.float64)
        g=torch.tensor([-0.0008,0.02,-0.4,1.0,0.001],dtype=torch.float64)
        m=torch.tensor([0.0,-0.01,0.07,-0.16,0.25],dtype=torch.float64)
        v=torch.tensor([0.0002,0.09,0.003,0.7,0.00001],dtype=torch.float64)
        try:
            nw,mm,vv=rule.step(w,g,m,v,t)
        except (FloatingPointError,ValueError,ArithmeticError,RuntimeError) as ex:
            return None,repr(ex)
        vals.extend(torch.cat((nw,mm,vv)).tolist())
    rounded=[round(x,10) for x in vals]
    return v1.sha(v1.canonical_json(rounded).encode()),None


def known_recovery_fixture():
    """Two-edit known reachable fixture: broken Lion at LR .006 -> Lion .006 -> Lion .012.

    This fixture demonstrates expressivity and evaluation sensitivity, not open-ended RSI.
    """
    original=next(p['program'] for p in old.fixed_seeds() if p['id']=='Lion_lr0.006')
    broken=next(rewrite_row(original,i,[('mul','zero',args[0])]) for i,(dest,op,*args) in enumerate(original[0]) if op=='sign')
    return broken,original,next(p['program'] for p in old.fixed_seeds() if p['id']=='Lion_lr0.012')


def quadratic_score(p,seed=0):
    """Deterministic non-neural 40-step quadratic. Positive-control diagnostic only."""
    device=torch.device('cpu')
    rule=v1.Rule(p,device,dtype=torch.float64)
    w=torch.tensor([2.5,-1.9,1.6,-2.2],dtype=torch.float64)+seed*.015
    m=torch.zeros_like(w);v=torch.zeros_like(w)
    losses=[]
    for step in range(1,41):
        # Known positive-definite quadratic with target zero and bounded gradients.
        g=w*torch.tensor([.3,.5,.2,.4],dtype=torch.float64)
        try:w,m,v=rule.step(w,g,m,v,step)
        except (FloatingPointError,ValueError,RuntimeError):return -1e6
        losses.append(float((w*w).mean()))
    return -float(np.mean(losses))


def positive_control():
    broken,healthy,stronger=known_recovery_fixture()
    targets={v1.digest(p):name for name,p in [('broken',broken),('healthy',healthy),('stronger',stronger)]}
    # Rank by the diagnostic objective rather than a supplied target answer.
    # The edit-family schedule (structural repair, then LR adjustment) IS guided.
    levels=[];parent=broken
    for gen in range(2):
        pool=semantic_catalog(parent)
        # Restrict this known-recovery test to a small controlled edit vocabulary.
        allowed={'structural'} if gen==0 else {'learning_rate'}
        pool=[(lab,kind,p) for lab,kind,p in pool if kind in allowed]
        scored=sorted([(quadratic_score(q),lab,kind,q) for lab,kind,q in pool],key=lambda x:-x[0])
        if not scored:raise AssertionError(f'Positive control has no gen {gen} candidates')
        s,label,kind,child=scored[0]
        levels.append({'generation':gen+1,'parent_hash':v1.digest(parent),'child_hash':v1.digest(child),
                       'child_type':targets.get(v1.digest(child),'other'), 'edit':label,
                       'parent_score':quadratic_score(parent),'child_score':s,'candidates_tested':len(pool)})
        parent=child
    # Separate reachability unit test, not automatic success claims.
    reachable1=any(v1.digest(q)==v1.digest(healthy) for _,_,q in semantic_catalog(broken))
    reachable2=any(v1.digest(q)==v1.digest(stronger) for _,_,q in semantic_catalog(healthy))
    return {'known_reachable_1':reachable1,'known_reachable_2':reachable2,
            'scores':{n:{str(seed):quadratic_score(p,seed) for seed in (0,1,2)} for n,p in
                      [('broken',broken),('healthy',healthy),('stronger',stronger)]},
            'guided_two_generation_recovery':levels,
            'note':'Guided edit-family schedule on an artificial planted-damage quadratic test; not an autonomous discovery or neural improvement claim.'}


def config(device):
    if device.type=='cuda':
        return dict(preset='GPU V2.2b full horizon',graph='MaleCNS',audit_graphs=['MaleCNS','rewired_00'],
                    dev_blocks=[31,32],audit_blocks=[131,132],rounds_per_arm=8,horizon=600,
                    grid=100,batch=64,val_n=128,soft_seconds=1500,max_proposal_tries=100)
    return dict(preset='CPU-only engineering',graph='MaleCNS',audit_graphs=['MaleCNS','rewired_00'],
                dev_blocks=[31],audit_blocks=[131],rounds_per_arm=2,horizon=60,
                grid=20,batch=16,val_n=32,soft_seconds=600,max_proposal_tries=100)


def validate_cfg(cfg,device):
    assert cfg['graph']=='MaleCNS' and set(cfg['audit_graphs'])=={'MaleCNS','rewired_00'}
    assert set(cfg['dev_blocks']).isdisjoint(cfg['audit_blocks'])
    assert set(cfg['dev_blocks']+cfg['audit_blocks']).isdisjoint({21,22,121,122,0,1})
    assert cfg['horizon']%cfg['grid']==0 and cfg['batch']%4==0 and cfg['val_n']%4==0
    assert cfg['rounds_per_arm']>=2 and cfg['max_proposal_tries']>=20
    if device.type=='cuda':
        assert cfg['horizon']==600 and cfg['grid']==100 and len(cfg['dev_blocks'])>=2 and len(cfg['audit_blocks'])>=2
    return cfg


def pick_parent(arm,iteration,anchors,history):
    own=[p for p in history if p['origin']==arm and p.get('dev_complete')]
    ok=[p for p in anchors+own if p.get('dev_ok')]
    if not ok:raise RuntimeError('No viable candidate parent')
    rng=random.Random(5291000+iteration*113+(0 if arm=='evolution' else 1))
    # Every second proposal is explicitly descended from an earlier child.
    # Both arms have this SAME lineage schedule, controlling for extra chances to mutate descendants.
    if iteration%2 and own:
        if arm=='evolution':
            parent=max((p for p in own if p['dev_ok']),key=lambda p:(p['dev_q'],p['hash']),default=own[-1])
            selection={'policy':'forced_descendant_best_prior_child'}
        else:
            parent=rng.choice(own);selection={'policy':'forced_descendant_uniform_prior_child'}
        return parent,selection
    if arm=='evolution':
        participants=rng.sample(ok,min(3,len(ok)))
        parent=max(participants,key=lambda p:(p['dev_q'],p['hash']))
        return parent,{'policy':'fitness_tournament_3','participants':[p['id'] for p in participants]}
    parent=rng.choice(ok)
    return parent,{'policy':'fitness_blind_uniform_parent'}


def propose(arm,iteration,anchors,history,attempts,device,cfg):
    parent,policy=pick_parent(arm,iteration,anchors,history)
    pool=semantic_catalog(parent['program'])
    if not pool:raise RuntimeError('No available semantic mutations')
    rng=random.Random(771231+iteration*9937+(0 if arm=='evolution' else 1000003))
    allhash={p['hash'] for p in anchors+history}
    # Probe existing archive for exact multi-state behavioral duplicates.
    baseline_fp=set()
    for p in anchors+history:
        if p.get('signature'):baseline_fp.add(p['signature'])
    for retry in range(cfg['max_proposal_tries']):
        label,kind,q=rng.choice(pool)
        h=v1.digest(q)
        rec={'arm':arm,'round':iteration,'try':retry,'parent':parent['id'],
             'action':label,'kind':kind,'hash':h}
        if h in allhash:
            rec['status']='duplicate_structural';attempts.append(rec);continue
        passed,why=old.probe(q,device)
        if not passed:
            rec['status']='unsafe_static';rec['reason']=why;attempts.append(rec);continue
        fp,reason=behavioral_signature(q)
        if fp is None:
            rec['status']='unsafe_behavior';rec['reason']=reason;attempts.append(rec);continue
        if fp in baseline_fp:
            rec['status']='duplicate_behavioral';attempts.append(rec);continue
        rec['status']='admitted';attempts.append(rec)
        return {'id':f'{arm[0].upper()}{iteration:02d}','name':f'{arm} {iteration:02d}',
                'origin':arm,'parent':parent['id'],'parent_hash':parent['hash'],
                'program':q,'hash':h,'signature':fp,'action':label,'mutation_kind':kind,
                'parent_policy':policy,'generation':parent.get('generation',0)+1,
                'dev_complete':False}
    raise RuntimeError(f'Cannot find new candidate after {cfg["max_proposal_tries"]} attempts: {arm} {iteration}')


def atomic_write(path,obj):
    v1.atomic_json(path,obj)


def strict_q(results):
    q=float(np.mean([r['long_q'] if r['status']=='ok' else -3. for r in results]))
    return q,all(r['status']=='ok' for r in results)


def run(source,out,cfg,device,engine_code=None,v22_code=None,v21_code=None):
    cfg=validate_cfg(cfg,device)
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    graphs,ins,outs=v1.load_graphs(source)
    anchors=old.fixed_seeds()
    for p in anchors:p['generation']=0;p['signature']=behavioral_signature(p['program'])[0]
    if engine_code is None:engine_code=Path(__file__).read_text()
    if v22_code is None:v22_code=Path(old.__file__).read_text()
    if v21_code is None:v21_code=Path(v1.__file__).read_text()
    prot={'phase':'V2.2b','version':VERSION,'scope':'first-order search only; no recursive self-modifying engine',
          'config':cfg,'device':str(device),'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor() or 'CPU',
          'torch':torch.__version__,'numpy':np.__version__, 'source_sha256':v1.SOURCE_SHA,
          'v21_sha256':v1.sha(v21_code.encode()),'v22_sha256':v1.sha(v22_code.encode()),
          'v22b_sha256':v1.sha(engine_code.encode()),'active_graph_hashes':{k:v1.sha(v.tobytes()) for k,v in graphs.items()},
          'anchors':anchors,'constants':v1.C,
          'budget_note':'6 shared anchors plus 2 search arms, every admitted candidate gets all development blocks',
          'screening':'No score-based early elimination; full 600 updates for viable GPU candidates',
          'parent_selection':'Both arms use forced-child odd rounds; adaptive fitness tournament vs blind random parents on even rounds.',
          'positive_control':'Artificial planted-damage quadratic only; diagnostic, not claim of neural improvement',
          'audit':'Fresh seeds and rewired control, measured after candidate selection. No feedback to discovery.'}
    sig=v1.sha(v1.canonical_json(prot).encode());prot['signature']=sig
    pp=out/'protocol.json';prior=json.loads(pp.read_text()) if pp.exists() else None
    if prior and prior.get('signature')!=sig:raise RuntimeError('Resume protocol mismatch; do not mix device, versions, sources, configs.')
    if not prior and ((out/'ledger.json').exists() or (out/'search_state.json').exists()):raise RuntimeError('Orphan checkpoint; use new output folder')
    atomic_write(pp,prot)
    (out/'v21_engine.py').write_text(v21_code)
    (out/'v22_engine.py').write_text(v22_code)
    (out/'v22b_engine.py').write_text(engine_code)
    if not (out/'preflight.json').exists():
        pre=v1.preflight(graphs,ins,outs,device)
        assert len(pre['parity'])==20
        pre['positive_control']=positive_control()
        atomic_write(out/'preflight.json',pre)
    ledger_path=out/'ledger.json';state_path=out/'search_state.json'
    trials=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    state=json.loads(state_path.read_text()) if state_path.exists() else {'stage':'references','history':[],'attempts':[]}
    history=state['history'];attempts=state['attempts']
    keys=set()
    for r in trials:
        key=(r['hash'],r['graph'],r['block'])
        if key in keys:raise RuntimeError('Duplicate checkpointed trial detected')
        keys.add(key)
    start=time.perf_counter();capped=False
    def save_state():
        state['history']=history;state['attempts']=attempts
        atomic_write(state_path,state)
    def trial_for(p,graph,block):
        nonlocal capped
        same=[r for r in trials if (r['hash'],r['graph'],r['block'])==(p['hash'],graph,block)]
        if same:return same[0]
        if time.perf_counter()-start>=cfg['soft_seconds']:
            capped=True;return None
        tc={'long':cfg['horizon'],'short':min(200,cfg['horizon']),'grid':cfg['grid'],
            'batch':cfg['batch'],'val_n':cfg['val_n']}
        r=v1.trial(p,graph,block,graphs,ins,outs,tc,device)
        r['phase']='dev' if block in cfg['dev_blocks'] else 'audit'
        trials.append(r);atomic_write(ledger_path,trials)
        print(f"{r['phase']} {graph} block{block} {p['id']} | Q={r['long_q']:+.4f} | {r['status']} | {r['elapsed_seconds']:.1f}s",flush=True)
        return r
    def dev_eval(p):
        observed=[]
        for block in cfg['dev_blocks']:
            r=trial_for(p,cfg['graph'],block)
            if r is None:return False
            observed.append(r)
        p['dev_q'],p['dev_ok']=strict_q(observed)
        p['dev_complete']=True
        return True
    for p in anchors:
        if not dev_eval(p):break
    else:
        if state['stage']=='references':state['stage']='search';save_state()
    if state['stage']=='search':
        for i in range(cfg['rounds_per_arm']):
            for arm in ('evolution','random'):
                p=next((h for h in history if h['id']==f'{arm[0].upper()}{i:02d}'),None)
                if p is None:
                    p=propose(arm,i,anchors,history,attempts,device,cfg)
                    history.append(p);save_state()
                if not dev_eval(p):
                    save_state();break
                save_state()
            else:continue
            break
        if sum(p.get('dev_complete',False) for p in history)==cfg['rounds_per_arm']*2:
            state['stage']='audit';save_state()
    if state['stage'] in ('audit','complete'):
        if 'finalists' not in state:
            def winner(items):
                valid=[p for p in items if p.get('dev_ok')]
                return max(valid if valid else items,key=lambda p:(p['dev_q'],p['hash']))
            state['finalists']={'reference':winner(anchors)['id'],
                'evolution':winner([p for p in history if p['origin']=='evolution'])['id'],
                'random':winner([p for p in history if p['origin']=='random'])['id']}
            save_state()
        idmap={p['id']:p for p in anchors+history}
        for role,pid in state['finalists'].items():
            p=idmap[pid]
            for graph in cfg['audit_graphs']:
                for block in cfg['audit_blocks']:
                    if trial_for(p,graph,block) is None:break
                if capped:break
            if capped:break
        else:
            state['stage']='complete';save_state()
    report=summary(prot,state,anchors,trials,cfg)
    atomic_write(out/'summary.json',report)
    print('V2.2b',state['stage'],'trials',report['completed_trials'],'updates',report['completed_updates'],flush=True)
    return report


def summary(prot,state,anchors,trials,cfg):
    hist=state['history'];allp=anchors+hist;idmap={p['id']:p for p in allp}
    lines=[]
    for p in hist:
        parent=idmap[p['parent']]
        if p.get('dev_complete') and parent.get('dev_complete'):
            lines.append({'child':p['id'],'parent':parent['id'],'origin':p['origin'],
                'generation':p['generation'],'parent_is_child':parent['origin'] in ('evolution','random'),
                'parent_q':parent['dev_q'],'child_q':p['dev_q'],
                'delta_q':p['dev_q']-parent['dev_q'],
                'improved':p['dev_ok'] and p['dev_q']>parent['dev_q'],
                'kind':p['mutation_kind'],'action':p['action']})
    result={'version':VERSION,'stage':state['stage'],'complete':state['stage']=='complete',
        'device':prot['device'],'preset':cfg['preset'],
        'completed_trials':len(trials), 'completed_updates':sum(r['completed_updates'] for r in trials),
        'attempted_updates':sum(r['attempted_updates'] for r in trials),
        'training_seconds_sum':sum(r['elapsed_seconds'] for r in trials),
        'numerical_failures':sum(r['status']!='ok' for r in trials),
        'generated_programs':len(hist), 'attempts':len(state['attempts']),
        'rejections':dict(collections.Counter(a['status'] for a in state['attempts'])),
        'mutation_kinds':dict(collections.Counter(p['mutation_kind'] for p in hist)),
        'ranking':sorted([{'id':p['id'],'q':p['dev_q'],'origin':p['origin'],
             'generation':p['generation'],'action':p.get('action'),'parent':p.get('parent')}
             for p in allp if p.get('dev_complete')],key=lambda x:-x['q']),
        'lineage':lines,
        'inherited_candidate_count':sum(p['parent_is_child'] for p in lines),
        'improved_inherited_count':sum(p['parent_is_child'] and p['improved'] for p in lines),
        'positive_control_note':'Separate artificial planted-recovery fixture in preflight.json; not a neural result',
        'screening':'No early performance cutoff; all viable programs at full horizon',
        'scientific_status':'First-order discovery only. No EditorIR or RSI claim.'}
    if 'finalists' in state:
        result['finalists']=state['finalists'];audit={}
        for role,pid in state['finalists'].items():
            p=idmap[pid];audit[role]={'id':pid,'graphs':{}}
            for g in cfg['audit_graphs']:
                r=sorted([r for r in trials if r['hash']==p['hash'] and r['graph']==g and r['block'] in cfg['audit_blocks']],key=lambda x:x['block'])
                audit[role]['graphs'][g]={'blocks':[x['block'] for x in r],
                    'q':[x['long_q'] for x in r],
                    'mean_q':float(np.mean([x['long_q'] for x in r])) if r else None,
                    'failures':sum(x['status']!='ok' for x in r)}
        result['audit']=audit
    return result
