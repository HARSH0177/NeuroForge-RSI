"""NeuroForge-RSI V2.2: first-order feedback-driven RuleIR search.

Immutable V2.1 neural evaluator; simple learning-rate sweep, fixed adaptive tournament
search versus nonadaptive anchored random search. No recursive self-edits / EditorIR.
Development and independent audit use disjoint deterministic seed blocks; every viable
candidate is trained to the full specified horizon. No early performance screening.
"""
from __future__ import annotations
import hashlib, json, math, platform, random, time, zipfile
from pathlib import Path
import numpy as np
import torch
import v21_engine as v1

VERSION='2.2.0'
OPERATORS=('replace_op','rewire_arg','change_literal','change_output','insert','delete')

# Extend only the finite allowed constant vocabulary. Original neural evaluator remains unchanged.
for k,v in [('lr003',.003),('lr012',.012)]:
    v1.C[k]=v
v1.INPUTS=tuple(['w','g','m','v','t']+list(v1.C))


def fixed_seeds():
    """Precommitted LR sweep. Same optimizer definitions as verified in V2.1."""
    pool=[]
    for name in ('Lion','AdamW'):
        for lr,token in [(.003,'lr003'),(.006,'lr'),(.012,'lr012')]:
            code,outs=v1.BASE[name]
            code=tuple(tuple(token if x=='lr' else x for x in row) for row in code)
            p=v1.canonical((code,outs))
            pool.append(dict(id=f'{name}_lr{lr:g}',name=f'{name} lr={lr:g}',hash=v1.digest(p),program=p,
                             origin='tuned_reference',parent=None,operator='fixed_hyperparameter_sweep',lr=lr))
    assert len(pool)==6 and len({p['hash'] for p in pool})==6
    return pool


def config(device):
    if device.type=='cuda':
        return dict(preset='GPU 600-step discovery',graph='MaleCNS',audit_graphs=['MaleCNS','rewired_00'],
                    dev_blocks=[21,22],audit_blocks=[121,122],rounds_per_arm=6,
                    horizon=600,grid=100,batch=64,val_n=128,soft_seconds=1500,proposal_max_tries=80)
    return dict(preset='CPU engineering only',graph='MaleCNS',audit_graphs=['MaleCNS','rewired_00'],
                dev_blocks=[21],audit_blocks=[121],rounds_per_arm=2,
                horizon=60,grid=20,batch=16,val_n=32,soft_seconds=600,proposal_max_tries=80)


def validate_cfg(cfg,device):
    assert cfg['graph']=='MaleCNS' and set(cfg['audit_graphs'])=={'MaleCNS','rewired_00'}
    assert set(cfg['dev_blocks']).isdisjoint(cfg['audit_blocks'])
    assert all(b not in (0,1) for b in cfg['dev_blocks']+cfg['audit_blocks'])
    assert cfg['rounds_per_arm']>=1 and cfg['horizon']%cfg['grid']==0
    assert cfg['batch']%4==0 and cfg['val_n']%4==0 and cfg['proposal_max_tries']>=10
    if device.type=='cuda':
        assert cfg['horizon']==600 and cfg['grid']==100, 'GPU V2.2 main experiment must use all 600 updates'
        assert len(cfg['dev_blocks'])>=2 and len(cfg['audit_blocks'])>=2
    return cfg


def jsonable(x):
    return json.loads(v1.canonical_json(x))


def probe(program,device):
    """Reject only invalid math/safety on synthetic state probes, NOT slow learning."""
    try:
        v1.validate(program)
        rule=v1.Rule(program,device)
        # Probe both positive and negative gradients, nonzero momentum/variance, and first/late steps.
        w=torch.tensor([-.5,.25,.1,-.2],device=device)
        g=torch.tensor([.02,-.01,.03,-.04],device=device)
        m=torch.tensor([.01,-.02,.0,.01],device=device)
        v=torch.tensor([.0004,.0001,.0009,.0016],device=device)
        for t in (1,2,100,600):
            o=rule.step(w,g,m,v,t)
            assert all(z.shape==w.shape and bool(torch.isfinite(z).all()) for z in o)
    except (ValueError,ArithmeticError,AssertionError,RuntimeError) as e:
        return False,repr(e)
    return True,None


def atomic_write(path,x):
    v1.atomic_json(path,x)


def select_parent(arm,round_no,anchor_pool,history):
    rng=random.Random(951000+round_no*37+(1 if arm=='evolution' else 2))
    if arm=='random':
        return rng.choice(sorted(anchor_pool,key=lambda p:p['id'])),{'policy':'uniform_reference_parent'}
    # Conventional fixed adaptive evolutionary search: winner of a deterministic 3-way tournament.
    # Does not modify itself. Only development fitness is visible.
    eligible=[p for p in anchor_pool]+[p for p in history if p.get('origin')=='evolution' and p.get('dev_complete')]
    healthy=[p for p in eligible if p.get('dev_ok')]
    if not healthy: raise RuntimeError('No viable parent programs from reference sweep')
    chosen=rng.sample(healthy,min(3,len(healthy)))
    win=max(chosen,key=lambda x:(x['dev_q'],x['hash']))
    return win,{'policy':'development_tournament_3','participants':[p['id'] for p in chosen]}


def propose(arm,round_no,pool,history,attempt_log,max_tries,device):
    parent,selection=select_parent(arm,round_no,pool,history)
    allhash={p['hash'] for p in pool+history}
    rng=random.Random(931100+round_no*10007+(0 if arm=='evolution' else 500003))
    for i in range(max_tries):
        op=rng.choice(OPERATORS)
        rec=dict(arm=arm,round=round_no,attempt=i,from_id=parent['id'],operator=op)
        try:
            prog=v1.mutate(parent['program'],rng,op)
            h=v1.digest(prog)
            rec['hash']=h
            if h in allhash:
                rec['status']='duplicate';attempt_log.append(rec);continue
            valid,reason=probe(prog,device)
            if not valid:
                rec['status']='unsafe_static';rec['reason']=reason;attempt_log.append(rec);continue
        except (ValueError,ArithmeticError,AssertionError,RuntimeError) as e:
            rec['status']='invalid';rec['reason']=str(e);attempt_log.append(rec);continue
        rec['status']='admitted';attempt_log.append(rec)
        return dict(id=f'{arm[:1].upper()}{round_no:02d}',name=f'{arm} candidate {round_no}',
                    program=prog,hash=h,origin=arm,parent=parent['id'],operator=op,
                    tournament=selection,dev_complete=False)
    raise RuntimeError(f'Program proposal exhausted for {arm} round {round_no}')


def strict_score(trials):
    """A failed run receives Q=-3; always evaluate all blocks to account for noise."""
    mean=float(np.mean([r['long_q'] if r['status']=='ok' else -3. for r in trials]))
    return mean,bool(all(r['status']=='ok' for r in trials))


def run(source,out,cfg,device,engine_code=None,upstream_code=None):
    cfg=validate_cfg(cfg,device)
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    graphs,ins,outs=v1.load_graphs(source)
    anchors=fixed_seeds()
    if engine_code is None: engine_code=Path(__file__).read_text()
    if upstream_code is None:upstream_code=Path(v1.__file__).read_text()
    protocol=dict(version=VERSION,scope='development / first-order discovery only; no RSI',
                  phase='V2.2',config=cfg,source_sha256=v1.SOURCE_SHA,
                  engine_sha256=v1.sha(engine_code.encode()),upstream_sha256=v1.sha(upstream_code.encode()),
                  graph_sha256={k:v1.sha(v.tobytes()) for k,v in graphs.items()},
                  active_graph=cfg['graph'],device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor() or 'CPU',
                  torch=torch.__version__,numpy=np.__version__,
                  objective='Mean Q over checkpoints up to full training horizon; failed run Q=-3',
                  screening='No intermediate Q-based elimination. Static type/safety probes only; failures logged.',
                  provenance='Neural evaluator and RuleIR from original V2.1 uploaded engine',
                  constants=v1.C,init_programs=anchors,
                  planned_primary_training_max=(len(anchors)+2*cfg['rounds_per_arm'])*len(cfg['dev_blocks'])*cfg['horizon'],
                  audit_policy='Audit only after both search arms complete; fresh seeds, no feedback to selection')
    signature=v1.sha(v1.canonical_json(protocol).encode());protocol['signature']=signature
    path=out/'protocol.json';existing=json.loads(path.read_text()) if path.is_file() else None
    if existing and existing['signature']!=signature:raise RuntimeError('Cannot resume: protocol/code/config/device mismatch')
    ledger_path=out/'ledger.json';state_path=out/'search_state.json'
    if not existing and (ledger_path.exists() or state_path.exists()):raise RuntimeError('Orphan resume data; use a new output dir')
    atomic_write(path,protocol)
    (out/'v22_engine.py').write_text(engine_code)
    (out/'v21_engine.py').write_text(upstream_code)
    if not (out/'preflight.json').is_file():
        checks=v1.preflight(graphs,ins,outs,device)
        assert len(checks['parity'])==20
        atomic_write(out/'preflight.json',checks)
    trials=json.loads(ledger_path.read_text()) if ledger_path.is_file() else []
    state=json.loads(state_path.read_text()) if state_path.is_file() else dict(stage='references',history=[],attempt_log=[])
    history=state['history'];attempt_log=state['attempt_log']
    keys=set()
    for r in trials:
        key=(r['hash'],r['graph'],r['block'])
        if key in keys:raise RuntimeError('Duplicate trial in resume ledger')
        keys.add(key)
    # Full learning runs and their completed outcomes are cached by program hash/graph/block.
    start=time.perf_counter()
    cap_reached=False
    def get_trial(item,graph,block):
        nonlocal cap_reached
        match=[r for r in trials if r['hash']==item['hash'] and r['graph']==graph and r['block']==block]
        if match:return match[0]
        if time.perf_counter()-start>=cfg['soft_seconds']:
            cap_reached=True;return None
        run_cfg=dict(long=cfg['horizon'],short=min(200,cfg['horizon']),grid=cfg['grid'],
                     batch=cfg['batch'],val_n=cfg['val_n'])
        r=v1.trial(item,graph,block,graphs,ins,outs,run_cfg,device)
        r['phase']='dev' if block in cfg['dev_blocks'] else 'audit'
        trials.append(r);atomic_write(ledger_path,trials)
        print(f"{r['phase']} | {graph} | block {block} | {item['id']}: Q{cfg['horizon']}={r['long_q']:.4f} | {r['status']} | {r['elapsed_seconds']:.1f}s",flush=True)
        return r
    def dev_evaluate(item):
        rs=[]
        for b in cfg['dev_blocks']:
            r=get_trial(item,cfg['graph'],b)
            if r is None:return False
            rs.append(r)
        item['dev_q'],item['dev_ok']=strict_score(rs)
        item['dev_complete']=True
        return True
    def save_state():
        state['history']=history;state['attempt_log']=attempt_log
        atomic_write(state_path,state)
    # 1. Reference sweep, counted in search cost and shared between arms.
    for item in anchors:
        if not dev_evaluate(item):break
    else:
        state['stage']='search';save_state()
    # 2. Alternate candidate rounds so both arms receive progress under partial session caps.
    if state['stage']=='search':
        for round_no in range(cfg['rounds_per_arm']):
            for arm in ('evolution','random'):
                item=next((p for p in history if p['id']==f'{arm[:1].upper()}{round_no:02d}'),None)
                if item is None:
                    item=propose(arm,round_no,anchors,history,attempt_log,cfg['proposal_max_tries'],device)
                    history.append(item);save_state()  # persist proposal before expensive training
                if not dev_evaluate(item):
                    save_state();break
                save_state()
            else:continue
            break
        if sum(p['dev_complete'] for p in history)==2*cfg['rounds_per_arm']:
            state['stage']='audit';save_state()
    # 3. Select finalists only on development Q.  Audit evaluation must NEVER guide the search.
    if state['stage'] in ('audit','complete'):
        if 'finalists' not in state:
            def leader(c):
                ok=[p for p in c if p['dev_complete'] and p['dev_ok']]
                return max(ok,key=lambda p:(p['dev_q'],p['hash'])) if ok else max(c,key=lambda p:(p['dev_q'],p['hash']))
            state['finalists']={
                'tuned_reference':leader(anchors)['id'],
                'evolution':leader([p for p in history if p['origin']=='evolution'])['id'],
                'random':leader([p for p in history if p['origin']=='random'])['id']}
            save_state()
        allp={p['id']:p for p in anchors+history}
        for role,id_ in state['finalists'].items():
            candidate=allp[id_]
            for graph in cfg['audit_graphs']:
                for b in cfg['audit_blocks']:
                    if get_trial(candidate,graph,b) is None:break
                if cap_reached:break
            if cap_reached:break
        else:
            state['stage']='complete';save_state()
    # 4. Report includes all actual attempts, failures, and time. Unexecuted jobs cannot be silently omitted.
    report=make_summary(protocol,state,anchors,trials,cfg)
    atomic_write(out/'summary.json',report)
    print('V2.2:',report['stage'],'| completed trials',report['completed_trials'],'| full updates',report['completed_updates'],
          '| numerical failures',report['numerical_failures'],flush=True)
    return report


def make_summary(protocol,state,anchors,trials,cfg):
    hist=state['history'];seen={p['hash'] for p in anchors+hist}
    nfail=sum(r['status']!='ok' for r in trials)
    result=dict(version=VERSION,stage=state['stage'],complete=state['stage']=='complete',
                preset=cfg['preset'],device=protocol['device'],
                reference_count=len(anchors),generated_programs=len(hist),
                generated_by_arm={arm:sum(p['origin']==arm for p in hist) for arm in ('evolution','random')},
                logged_proposal_attempts=len(state['attempt_log']),admitted_proposals=sum(r['status']=='admitted' for r in state['attempt_log']),
                duplicate_or_invalid_proposals=sum(r['status']!='admitted' for r in state['attempt_log']),
                unique_program_hashes=len(seen),completed_trials=len(trials),
                attempted_updates=sum(r['attempted_updates'] for r in trials),
                completed_updates=sum(r['completed_updates'] for r in trials),
                total_training_seconds=sum(r['elapsed_seconds'] for r in trials),
                numerical_failures=nfail,
                dev_rankings=sorted([dict(id=p['id'],origin=p['origin'],q=p['dev_q'],ok=p['dev_ok'],parent=p.get('parent'),operator=p.get('operator')) for p in anchors+hist if p.get('dev_complete')],key=lambda x:-x['q']),
                screening_rule='No performance cutoff before complete horizon; failures stop immediately',
                estimated_runtime_note='Sum of training trial seconds, not total wall-clock elapsed time. Preflight overhead and proposal CPU time separately accounted by log/protocol.',
                note='First-order conventional evolutionary program search. No self-editing optimizer discovery procedure; no beneficial RSI or biological advantage claims.')
    # Learning-curve proxy study is retrospective and NEVER feeds search or candidate selection.
    # All paired development runs must be complete before reporting a horizon.
    allp=[p for p in anchors+hist if p.get('dev_complete')]
    diagnostics=[]
    for horizon in range(cfg['grid'],cfg['horizon'],cfg['grid']):
        rows=[]
        for p in allp:
            rr=[r for r in trials if r['hash']==p['hash'] and r['graph']==cfg['graph']
                and r['block'] in cfg['dev_blocks']]
            if len(rr)!=len(cfg['dev_blocks']):continue
            short=[]
            for r in rr:
                if not any(x['step']==horizon for x in r['curve']):short.append(-3.)
                else:short.append(v1.score(r['curve'],horizon))
            rows.append((p['id'],float(np.mean(short)),float(p['dev_q'])))
        if len(rows)<4:continue
        xx=v1.ranks([r[1] for r in rows]); yy=v1.ranks([r[2] for r in rows]);
        rho=float(np.corrcoef(xx,yy)[0,1]) if xx.std()>0 and yy.std()>0 else None
        k=math.ceil(len(rows)/4)
        top=lambda pos:{r[0] for r in sorted(rows,key=lambda r:(-r[pos],r[0]))[:k]}
        diagnostics.append(dict(horizon=horizon,candidate_count=len(rows),
                                spearman_rho=rho,top_k=k,top_k_recalled=len(top(1)&top(2)),
                                proxy_gated_selection=False))
    result['screening_diagnostics']=diagnostics
    result['screening_diagnostic_note']='Post-hoc descriptive learning-curve diagnostics; not a validated screen and NOT used to reject candidates.'
    if 'finalists' in state:
        result['finalists']=state['finalists'];idmap={p['id']:p for p in anchors+hist}
        audit={}
        for role,prog_id in state['finalists'].items():
            h=idmap[prog_id]['hash'];audit[role]={'id':prog_id,'graphs':{}}
            for graph in cfg['audit_graphs']:
                rr=[r for r in trials if r['hash']==h and r['graph']==graph and r['block'] in cfg['audit_blocks']]
                rr.sort(key=lambda r:r['block'])
                audit[role]['graphs'][graph]=dict(blocks_completed=[r['block'] for r in rr],
                   mean_q=float(np.mean([r['long_q'] for r in rr])) if rr else None,
                   individual_q=[r['long_q'] for r in rr],
                   failures=sum(r['status']!='ok' for r in rr),
                   ood_conflict_accuracy=[r['ood_dev']['conflict_acc'] if r['ood_dev'] else None for r in rr])
        result['audit']=audit
    return result
