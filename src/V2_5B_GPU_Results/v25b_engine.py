"""NeuroForge-RSI V2.5B — causal EditorIR *capability* diagnostic, not RSI proof.

Freeze editor policies before neural scores. Test real RuleIR proposal traces, an
ungated two-generation lineage, and full-horizon neural rule discovery. Transfer
results are never used for dev selection. The search interpreter and evaluator
are the archived V2.1–V2.5A code, unchanged.
"""
from __future__ import annotations
import copy
import hashlib
import io
import json
import math
import os
import platform
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
import v21_engine as v1
import v22_engine as v22
import v22b_engine as v22b
import v23_engine as v23
import v23b_engine as v23b
import v25a_tasks as tasks

VERSION='2.5B.0'
SOURCE_FILES=('v21_engine.py','v22_engine.py','v22b_engine.py','v23_engine.py',
              'v23b_engine.py','v24_eval.py','v25a_tasks.py','v25b_engine.py')
PROFILES=('sparse_cues','interference','sparse_interference')
GPU_DEV_BLOCK=1501
GPU_TRANSFER_BLOCK=2701  # never used in CPU engineering or V2.5A calibration
CPU_DEV_BLOCK=9401
CPU_TRANSFER_BLOCK=9501


def canonical_editor(base,opcode,value):
    rows=[(op,value if op==opcode else v) for op,v in v23.editor_validate(base)]
    return v23.editor_validate(rows)


def portfolio():
    """Frozen, pre-specified portfolio; no neural data is used to define it."""
    root=v23.editor_init()
    gen1=v23b.propose_search_effect_editor(root,8031,{v23.editor_hash(root)})
    if gen1['code'] is None:raise RuntimeError('missing inherited gen1')
    gen2=v23b.propose_search_effect_editor(gen1['code'],8048,
                {v23.editor_hash(root),v23.editor_hash(gen1['code'])})
    if gen2['code'] is None:raise RuntimeError('missing inherited gen2')
    assert gen2['parent_editor_hash']==gen1['result_editor_hash']
    options=[
      ('fixed',root),
      ('static_adaptive',v23.editor_static_adaptive()),
      ('parent_best',canonical_editor(root,'PARENT','best')),
      ('learning_rate_family',canonical_editor(root,'FAMILY','learning_rate')),
      ('self_only_negative',canonical_editor(root,'SELF_EDIT','search')),
      ('inherited_gen1',gen1['code']),
      ('inherited_gen2',gen2['code']),
    ]
    return {'programs':{k:v23.editor_validate(p) for k,p in options},
            'lineage':[{'generation':1,'parent':gen1['parent_editor_hash'],
                        'child':gen1['result_editor_hash'],'edit':gen1['edit'],
                        'proposal_options':gen1['proposal_options']},
                       {'generation':2,'parent':gen2['parent_editor_hash'],
                        'child':gen2['result_editor_hash'],'edit':gen2['edit'],
                        'proposal_options':gen2['proposal_options']}],
            'status':'ungated, generated without selecting on dev/neural scores'}


def config(device,engineering=False):
    if engineering or device.type=='cpu':
        return {'version':VERSION,'preset':'CPU ENGINEERING (NO SCIENCE)',
                'profiles':['sparse_cues','sparse_interference'],
                'dev_block':CPU_DEV_BLOCK,'transfer_block':CPU_TRANSFER_BLOCK,
                'horizon':20,'grid':10,'batch':16,'val_n':32,
                'rule_steps':2,'proposal_seed':76191,'soft_seconds':500,
                'graph':'MaleCNS'}
    return {'version':VERSION,'preset':'T4 DIAGNOSTIC — FULL HORIZON',
            'profiles':list(PROFILES),'dev_block':GPU_DEV_BLOCK,
            'transfer_block':GPU_TRANSFER_BLOCK,'horizon':600,'grid':100,
            'batch':64,'val_n':128,'rule_steps':2,
            'proposal_seed':76191,'soft_seconds':1040,'graph':'MaleCNS'}


def validate_cfg(cfg,device):
    if cfg['version']!=VERSION or set(cfg['profiles'])-set(PROFILES):raise ValueError('invalid config')
    allowed=(GPU_DEV_BLOCK,GPU_TRANSFER_BLOCK) if device.type=='cuda' else (CPU_DEV_BLOCK,CPU_TRANSFER_BLOCK)
    if (cfg['dev_block'],cfg['transfer_block'])!=allowed:raise ValueError('seed blocks were changed')
    if cfg['dev_block']==cfg['transfer_block'] or cfg['rule_steps']!=2:raise ValueError('invalid split/budget')
    if cfg['horizon']%cfg['grid'] or cfg['batch']%4 or cfg['val_n']%4:raise ValueError('invalid numerical configuration')
    if cfg['graph']!='MaleCNS' or cfg['proposal_seed']!=76191:raise ValueError('protected choices changed')
    if device.type=='cuda' and (cfg['horizon']!=600 or cfg['grid']!=100 or cfg['profiles']!=list(PROFILES)):
        raise ValueError('T4 profile needs full 600 updates and all three frozen profiles')
    return cfg


def source_hashes():
    return {f:v1.sha(Path(__file__).with_name(f).read_bytes()) for f in SOURCE_FILES}


def protocol(cfg,device):
    p={'version':VERSION,'config':cfg,'device_type':device.type,
       'source_graph_sha256':v1.SOURCE_SHA,'source_files_sha256':source_hashes(),
       'portfolio_sha256':{n:v23.editor_hash(e) for n,e in portfolio()['programs'].items()},
       'scope':'Causal EditorIR/proposal-trace and matched-budget RuleIR search diagnostic, NOT a recursive improvement confirmation test.',
       'partition':'V2.5A inspected 1201/1202; V2.5B GPU dev 1501/transfer 2701; CPU engineering 9401/9501; 2201-2299 untouched.',
       'selection':'Only dev mean Q selects rules per fixed editor. Transfer never updates editors or proposals.',
       'screening':'Each viable neural rule obtains all 600 updates on GPU, no learning-score early stop.'}
    p['signature']=v1.sha(v1.canonical_json(p).encode())
    return p


def _archive_fixture(name):
    # Artificial q ordering is disclosed: this fixture tests behavior, NOT neural fitness.
    lion=v23.rule_anchor('Lion','lr012')
    ada=v23.rule_anchor('AdamW','lr012')
    lion24=v23.rule_anchor('Lion','lr024')
    candidates=[('Lion012',lion,-0.3,'structural'),('AdamW012',ada,0.2,'moment'),
                ('Lion024',lion24,0.6,'learning_rate')]
    if name=='reversed':candidates=[(a,p,-q,kind) for a,p,q,kind in candidates]
    if name=='single':candidates=candidates[:1]
    return [{'id':n,'program':p,'hash':v1.digest(p),'q':q,'kind':kind} for n,p,q,kind in candidates]


def behavioral_diagnostic(device=torch.device('cpu'),seeds=12):
    """Causality on the actual RuleIR interpreter, with seeded artificial archives."""
    p=portfolio();editors=p['programs']
    result={'version':VERSION,'fixture':'archive q scores are synthetic; RuleIR programs and proposal interpreter are real',
            'lineage':p['lineage'],'lineage_status':p['status'],
            'editor_hashes':{n:v23.editor_hash(e) for n,e in editors.items()},
            'search_hashes':{n:v23b.search_signature(e) for n,e in editors.items()},
            'comparisons':{},'examples':{},'trial_seeds':int(seeds)}
    # Construct state with the exact same seeds, existing rule programs, and archive scores.
    allcases={}
    for n,e in editors.items():
        cases=[]
        for fixture in ('normal','reversed','single'):
            for seed in range(int(seeds)):
                archive=_archive_fixture(fixture)
                rng=random.Random(1729+seed*71)
                parent=v23.choose_parent(e,archive,rng)
                rule,trace=v23.choose_rule_edit(e,parent,archive,rng,{x['hash'] for x in archive},device)
                cases.append({'fixture':fixture,'seed':seed,'parent':parent['hash'],
                              'proposal':rule['hash'] if rule else None,
                              'family':rule['kind'] if rule else None,
                              'action':rule['action'] if rule else None,
                              'attempts':trace['attempts'],
                              'rejections':len(trace['rejections'])})
        allcases[n]=cases
    base=allcases['fixed']
    for n,cases in allcases.items():
        changed=sum((a['parent'],a['proposal'],a['action'])!=(b['parent'],b['proposal'],b['action'])
                     for a,b in zip(cases,base))
        result['comparisons'][n]={'cases':len(cases),'different_rule_trace_count':changed,
            'difference_rate':changed/len(cases),
            'nonempty_proposals':sum(x['proposal'] is not None for x in cases),
            'unique_programs':len(set(x['proposal'] for x in cases if x['proposal'])),
            'total_proposal_attempts':sum(x['attempts'] for x in cases)}
        result['examples'][n]=cases[:3]
    if result['comparisons']['self_only_negative']['different_rule_trace_count']!=0:
        raise AssertionError('SELF_EDIT-only mutation unexpectedly changed first-order search')
    if result['search_hashes']['fixed']!=result['search_hashes']['self_only_negative']:
        raise AssertionError('SELF_EDIT-only change must have same search signature')
    if result['comparisons']['learning_rate_family']['different_rule_trace_count']==0:
        raise AssertionError('Learning-rate policy positive control did not affect RuleIR proposals')
    if result['lineage'][1]['parent']!=result['lineage'][0]['child']:
        raise AssertionError('missing inherited second-generation parent-child linkage')
    return result


def trial(program,profile,block,graphs,ins,outs,cfg,device):
    """Full evaluation of arbitrary bounded RuleIR program on frozen V2.5A tasks."""
    v1.validate(program)
    seeds=v1.seeds(block)
    model=v1.Graph(graphs[cfg['graph']],ins,outs,seeds['init'],device)
    rule=v1.Rule(program,device)
    m=torch.zeros_like(model.w);v=m.clone()
    val=tasks.batch('recall',profile,seeds['val'],cfg['val_n'],3,12,device)
    ood=tasks.batch('recall',profile,seeds['ood'],cfg['val_n'],13,24,device)
    rows=[];status='ok';reason=None;completed=0;attempted=0;ood_metrics=None
    v1.sync(device);begin=time.perf_counter()
    try:
        rows.append({'step':0,**v1.evaluate(model,val)})
        for step in range(1,cfg['horizon']+1):
            lo,hi=(1,4) if step<=cfg['horizon']//4 else ((2,8) if step<=cfg['horizon']//2 else (3,12))
            data=tasks.batch('recall',profile,seeds['train']+step,cfg['batch'],lo,hi,device)
            model.zero_grad(set_to_none=True)
            loss=v1.train_loss(model,data)
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
            attempted+=1
            nw,m,v=rule.step(model.w,model.w.grad,m,v,step)
            with torch.no_grad():model.w.copy_(nw)
            completed=step
            if step%cfg['grid']==0:
                rows.append({'step':step,**v1.evaluate(model,val)})
        ood_metrics=v1.evaluate(model,ood)
    except (FloatingPointError,RuntimeError,ValueError) as ex:
        status='numerical_failure';reason=str(ex)
    v1.sync(device)
    return {'program':v1.canonical(program),'rule_sha256':v1.digest(program),
            'family':'recall','profile':profile,'block':int(block),'graph':cfg['graph'],
            'status':status,'reason':reason,'attempted_updates':attempted,
            'completed_updates':completed,'Q':v1.score(rows,cfg['horizon']) if status=='ok' else -3.,
            'curve':rows,'final_conflict_acc':rows[-1]['conflict_acc'] if rows else None,
            'final_conflict_loss':rows[-1]['conflict_loss'] if rows else None,
            'ood_conflict_acc':ood_metrics['conflict_acc'] if ood_metrics else None,
            'ood':ood_metrics,'training_seconds':time.perf_counter()-begin}


def rkey(hash_,profile,block):return f'{hash_}|recall|{profile}|MaleCNS|{block}'


def check_records(records,cfg):
    by={}
    for r in records:
        if r['profile'] not in cfg['profiles'] or r['block'] not in (cfg['dev_block'],cfg['transfer_block']) or r['graph']!='MaleCNS':
            raise RuntimeError('unexpected task/seed in checkpoint')
        if r['family']!='recall' or v1.digest(r['program'])!=r['rule_sha256']:
            raise RuntimeError('checkpoint trial provenance/RuleIR mismatch')
        if r['status']=='ok':
            if r['completed_updates']!=cfg['horizon'] or r['attempted_updates']!=cfg['horizon']:
                raise RuntimeError('incomplete successful neural trial in checkpoint')
            if [x['step'] for x in r['curve']]!=list(range(0,cfg['horizon']+1,cfg['grid'])):
                raise RuntimeError('checkpoint has missing or altered learning-curve checkpoints')
            if abs(v1.score(r['curve'],cfg['horizon'])-r['Q'])>1e-10:
                raise RuntimeError('checkpoint recorded Q disagrees with its learning curve')
            if r['final_conflict_acc']!=r['curve'][-1]['conflict_acc'] or r['final_conflict_loss']!=r['curve'][-1]['conflict_loss']:
                raise RuntimeError('checkpoint final metrics disagree with learning curve')
            if r['ood'] is None or r['ood_conflict_acc']!=r['ood']['conflict_acc']:
                raise RuntimeError('checkpoint OOD metrics are inconsistent')
        elif r['status']=='numerical_failure':
            if not (0<=r['completed_updates']<=r['attempted_updates']<=cfg['horizon']):
                raise RuntimeError('invalid numerical failure record')
        else:
            raise RuntimeError('unexpected status in checkpoint')
        key=rkey(r['rule_sha256'],r['profile'],r['block'])
        if key in by:raise RuntimeError('duplicate cached training trial')
        by[key]=r
    return by


def load_checkpoint(data,expected_proto):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.testzip() is not None:raise RuntimeError('corrupt ZIP checkpoint')
        if not {'protocol.json','records.json'}.issubset(set(z.namelist())):
            raise RuntimeError('V2.5B checkpoint missing signed protocol/records')
        old=json.loads(z.read('protocol.json'))
        if old!=expected_proto:raise RuntimeError('PROTOCOL/SOURCE MISMATCH — no training started')
        r=json.loads(z.read('records.json'))
        check_records(r,expected_proto['config'])
        return r


def checkpoint_files(out,protocol_obj,records,behavior,searches=None,summary=None):
    v1.atomic_json(out/'protocol.json',protocol_obj)
    v1.atomic_json(out/'records.json',records)
    v1.atomic_json(out/'behavior_report.json',behavior)
    if searches is not None:v1.atomic_json(out/'searches.json',searches)
    if summary is not None:v1.atomic_json(out/'summary.json',summary)


def pack(out,out_zip):
    out=Path(out)
    with zipfile.ZipFile(out_zip,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ('protocol.json','records.json','behavior_report.json','searches.json','summary.json','preflight.json'):
            if (out/f).exists():z.write(out/f,arcname=f)
        for f in SOURCE_FILES:
            z.write(Path(__file__).with_name(f),arcname=f)
    return str(out_zip)


class SessionCap(Exception):pass


def run(source,out,device,checkpoint_bytes=None,cfg=None,stop_after=None):
    """Fully deterministic replay of search with physical-neural-trial cache.

    Resume always reconstructs the same edited search from cached dev scores.
    It never uses fresh transfer outcomes to guide candidate selection.
    """
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if v1.sha(source.read_bytes())!=v1.SOURCE_SHA:raise RuntimeError('Phase3C original results ZIP does not match frozen MaleCNS source')
    cfg=validate_cfg(cfg or config(device),device)
    proto=protocol(cfg,device)
    proto_file=out/'protocol.json'
    if proto_file.exists() and json.loads(proto_file.read_text())!=proto:
        raise RuntimeError('existing work directory has different signed protocol')
    if checkpoint_bytes is not None:
        records=load_checkpoint(checkpoint_bytes,proto)
    elif (out/'records.json').exists():
        records=json.loads((out/'records.json').read_text());check_records(records,cfg)
    else:records=[]
    original_record_count=len(records)
    cache=check_records(records,cfg)
    graphs,ins,outs=v1.load_graphs(source)
    behavior=behavioral_diagnostic(torch.device('cpu'))
    # Preflight does not use neural scores. It executes archived optimizer parity checks.
    if not (out/'preflight.json').exists():
        preflight={'task_checks':tasks.run_tests(device),
                   'optimizer_numerical_parity':v1.preflight(graphs,ins,outs,device),
                   'torch_version':str(torch.__version__),
                   'device_description':torch.cuda.get_device_name(0) if device.type=='cuda' else platform.platform()}
        v1.atomic_json(out/'preflight.json',preflight)
    checkpoint_files(out,proto,records,behavior)
    print('CHECKPOINT:',original_record_count,'completed neural trials restored; scheduled horizon =',cfg['horizon'],flush=True)
    since=time.monotonic();new=0;num_cache_hits=0
    searches={};phase='dev';error=None
    def evaluate(program,block):
        nonlocal new,num_cache_hits
        q=[];acc=[];ood=[]
        for profile in cfg['profiles']:
            k=rkey(v1.digest(program),profile,block)
            if k in cache:
                r=cache[k];num_cache_hits+=1
            else:
                if stop_after is not None and new>=stop_after:raise SessionCap('interrupted by test stop_after')
                if new>0 and time.monotonic()-since>=cfg['soft_seconds']:
                    raise SessionCap('GPU soft session cap reached; resumable')
                r=trial(program,profile,block,graphs,ins,outs,cfg,device)
                if r['status']!='ok':
                    print(f'NUMERICAL FAILURE counted and penalized: {k} {r["reason"]}',flush=True)
                records.append(r);cache[k]=r;new+=1
                checkpoint_files(out,proto,records,behavior)
                print(f"Physical neural trial #{len(records)}: {profile}, block={block}, Q={r['Q']:+.4f}, acc={r['final_conflict_acc']:.3f}",flush=True)
            q.append(r['Q']);acc.append(r['final_conflict_acc']);ood.append(r['ood_conflict_acc'])
        return {'mean_Q':float(np.mean(q)),'Q_by_profile':[float(x) for x in q],
                'final_conflict_acc_by_profile':[float(x) if x is not None else None for x in acc],
                'ood_conflict_acc_by_profile':[float(x) if x is not None else None for x in ood]}
    try:
        start=v23.rule_anchor('Lion','lr012')
        tuned=v23.rule_anchor('Lion','lr024')
        # Pre-defined conventional controls are also evaluated, but not added to each editor's archive.
        start_dev=evaluate(start,cfg['dev_block'])
        tuned_dev=evaluate(tuned,cfg['dev_block'])
        for arm,code in portfolio()['programs'].items():
            archive=[{'program':start,'hash':v1.digest(start),'q':start_dev['mean_Q'],
                      'kind':'anchor','id':'anchor','score':start_dev}]
            events=[]
            for step in range(cfg['rule_steps']):
                rng=random.Random(cfg['proposal_seed']+step*1901)
                parent=v23.choose_parent(code,archive,rng)
                newprog,meta=v23.choose_rule_edit(code,parent,archive,rng,
                                  {x['hash'] for x in archive},torch.device('cpu'))
                if newprog is None:
                    events.append({'step':step,'parent':parent['hash'],'child':None,
                        'reason':'no valid nonduplicate candidate','proposal_attempts':meta['attempts']})
                    continue
                # All candidates undergo protected, equal, full-horizon dev evaluation.
                result=evaluate(newprog['program'],cfg['dev_block'])
                archive.append({'program':newprog['program'],'hash':newprog['hash'],
                                'q':result['mean_Q'],'kind':newprog['kind'],
                                'id':f'rule_step_{step}','score':result})
                events.append({'step':step,'parent':parent['hash'],'child':newprog['hash'],
                      'family':newprog['kind'],'action':newprog['action'],
                      'proposal_attempts':meta['attempts'],'development_Q':result['mean_Q']})
            # Pre-specify unique best rule by dev Q, tie preferring earlier anchor.
            best=max(enumerate(archive),key=lambda i:(i[1]['q'],-i[0]))[1]
            searches[arm]={'editor_hash':v23.editor_hash(code),'editor_code':code,
                    'search_signature':v23b.search_signature(code),
                    'events':events,'archive_count':len(archive),
                    'selected_rule_sha256':best['hash'],
                    'selected_rule_program':best['program'],
                    'dev_selected_Q':best['q'],'dev_start_Q':start_dev['mean_Q'],
                    'dev_gain':best['q']-start_dev['mean_Q'],
                    'dev_archive_hashes':[x['hash'] for x in archive]}
            checkpoint_files(out,proto,records,behavior,searches)
            print(f"Editor {arm} complete: dev_gain={searches[arm]['dev_gain']:+.4f}, proposals={len(events)}",flush=True)
        # Dev selection frozen; transfer computed only now, after ALL arms selected.
        phase='transfer'
        start_transfer=evaluate(start,cfg['transfer_block'])
        tuned_transfer=evaluate(tuned,cfg['transfer_block'])
        for arm in searches:
            searches[arm]['fresh_transfer']=evaluate(searches[arm]['selected_rule_program'],cfg['transfer_block'])
            searches[arm]['transfer_gain_vs_start']=searches[arm]['fresh_transfer']['mean_Q']-start_transfer['mean_Q']
            checkpoint_files(out,proto,records,behavior,searches)
        phase='complete'
    except SessionCap as ex:
        error=str(ex)
        print('RESUMABLE PARTIAL EXPERIMENT:',error,flush=True)
    if phase=='complete':
        stronger=max(searches[x]['fresh_transfer']['mean_Q'] for x in ('fixed','static_adaptive'))
        stronger=max(stronger,tuned_transfer['mean_Q'])
        summary={'version':VERSION,'complete':True,'stage':'complete','saved_neural_trials':len(records),
                'new_neural_trials_this_invocation':new,'restored_trial_count':original_record_count,
                'neural_updates':sum(r['completed_updates'] for r in records),
                'numerical_failures':sum(r['status']!='ok' for r in records),
                'dev_start':start_dev,'dev_tuned_Lion024':tuned_dev,
                'fresh_start':start_transfer,'fresh_tuned_Lion024':tuned_transfer,
                'strongest_fixed_tuned_transfer_Q':stronger,
                'arms':{a:{'editor_hash':s['editor_hash'],'search_signature':s['search_signature'],
                    'dev_gain':s['dev_gain'],'selected_rule_hash':s['selected_rule_sha256'],
                    'fresh_Q':s['fresh_transfer']['mean_Q'],
                    'fresh_Q_gain_vs_start':s['transfer_gain_vs_start'],
                    'fresh_Q_delta_vs_strongest_fixed_tuned':s['fresh_transfer']['mean_Q']-stronger,
                    'fresh_final_accuracy':s['fresh_transfer']['final_conflict_acc_by_profile'],
                    'fresh_ood_accuracy':s['fresh_transfer']['ood_conflict_acc_by_profile'],
                    'proposal_trace':[{'parent':e.get('parent'),'child':e.get('child'),'action':e.get('action')}
                                      for e in s['events']]}
                    for a,s in searches.items()},
                'lineage_status':'ungated inheritance only; NO editor was promoted based on a neural performance gate',
                'caveat':'Single development/transfer seed block, MaleCNS only, small budget. Diagnostic only; cannot establish true recursive self-improvement or statistical superiority.'}
    else:
        summary={'version':VERSION,'complete':False,'stage':phase,'note':error,
                 'saved_neural_trials':len(records),'restored_trial_count':original_record_count,
                 'new_neural_trials_this_invocation':new,
                 'neural_updates':sum(r['completed_updates'] for r in records),
                 'resume_instructions':'Upload original Phase3C ZIP and newest V2.5B partial results ZIP together. Filenames are ignored; contents are verified.'}
    checkpoint_files(out,proto,records,behavior,searches,summary)
    return summary
