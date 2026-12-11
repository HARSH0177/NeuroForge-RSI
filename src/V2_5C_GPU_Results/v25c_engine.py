"""NeuroForge-RSI V2.5C: frozen-editor / conventional-tuning confirmation.

This is NOT a recursive-ignition test. No EditorIR code is changed using neural scores.
Development-selected optimizer/rule search competes with a true Lion learning-rate
sweep, independent proposal seeds, fixed/static/random search controls, and two
previously uninspected fresh-start blocks. An optional rewired graph is reported
separately, not pooled into the predeclared MaleCNS primary endpoint.

The archived V2.1–V2.5B evaluator and task modules are copied byte-identically.
"""
from __future__ import annotations
import copy, hashlib, io, json, math, os, platform, random, time, zipfile
from pathlib import Path
import numpy as np
import torch
import v21_engine as v1
import v22_engine as v22
import v22b_engine as v22b
import v23_engine as v23
import v25a_tasks as tasks
import v25b_engine as previous

VERSION='2.5C.0'
SOURCE_FILES=previous.SOURCE_FILES+('v25c_engine.py',)
PROFILES=('sparse_cues','interference','sparse_interference')
ARMS=('fixed','static_adaptive','inherited_gen1','inherited_gen2','random_search')
# The V2.5B GPU results, root -> Gen1 -> Gen2, froze this hash BEFORE V2.5C training.
FROZEN_GEN2_SHA='1710b41ec57395e86f10fb44b9c81958060c5c1f61cebb7902cefaa509467f3b'
# V2.5B dev=1501, test=2701; V2.5A calibration=1201/1202;
# CPU engineering=9401/9402/9501. GPU blocks below must never appear in CPU tests.
GPU_DEV=(3201,3202)
GPU_HOLDOUT=(4201,4202)
CPU_DEV=(9401,)
CPU_HOLDOUT=(9501,)
SEARCH_SEEDS=(83017,93113,103213)
# Lion sweep covers V2.5B selected LR .030 as well as .024, not a weak control.
LION_TOKENS=('lr012','lr018','lr024','lr_large','lr036')
TUNED_GRID=(('Lion',k) for k in LION_TOKENS)


def config(device,engineering=False):
    if engineering or device.type=='cpu':
        return {'version':VERSION,'preset':'CPU ENGINEERING ONLY',
            'dev_blocks':list(CPU_DEV),'holdout_blocks':list(CPU_HOLDOUT),
            'search_seeds':list(SEARCH_SEEDS[:2]),'profiles':list(PROFILES[:2]),
            'proposal_budget':2,'horizon':20,'grid':10,'batch':16,'val_n':32,
            'soft_seconds':600,'graph':'MaleCNS','topology_audit':False}
    return {'version':VERSION,'preset':'TESLA T4 FULL HORIZON',
        'dev_blocks':list(GPU_DEV),'holdout_blocks':list(GPU_HOLDOUT),
        'search_seeds':list(SEARCH_SEEDS),'profiles':list(PROFILES),
        'proposal_budget':2,'horizon':600,'grid':100,'batch':64,'val_n':128,
        'soft_seconds':1000,'graph':'MaleCNS','topology_audit':True}


def validate_cfg(cfg,device):
    reference=config(device,engineering=(device.type=='cpu'))
    if cfg!=reference: raise RuntimeError('V2.5C FROZEN CONFIG mismatch; refusing changed protocol')
    if set(cfg['dev_blocks'])&set(cfg['holdout_blocks']):raise RuntimeError('seed leakage')
    if len(set(cfg['search_seeds']))!=len(cfg['search_seeds']):raise RuntimeError('duplicate search seeds')
    return cfg


def portfolio():
    original=previous.portfolio()
    programs={k:original['programs'][k] for k in ARMS if k in original['programs']}
    assert v23.editor_hash(programs['inherited_gen2'])==FROZEN_GEN2_SHA, 'changed V2.5B inherited editor'
    assert v23.editor_hash(programs['inherited_gen1'])==v23.editor_hash(original['programs']['parent_best']), 'changed inherited Gen 1'
    return {'programs':programs,'lineage':original['lineage'],
        'frozen_gen2_hash':FROZEN_GEN2_SHA}


def grid():
    combos=[('Lion',k) for k in LION_TOKENS]+[('AdamW','lr012'),('AdamW','lr024')]
    return {f'{family}_{tok}':v23.rule_anchor(family,tok) for family,tok in combos}


def sha_manifest():return {f:v1.sha(Path(__file__).with_name(f).read_bytes()) for f in SOURCE_FILES}


def protocol(cfg,device):
    p={'version':VERSION,'config':cfg,'device_type':device.type,
       'source_graph_sha256':v1.SOURCE_SHA,'source_files_sha256':sha_manifest(),
       'frozen_portfolio_hashes':{k:v23.editor_hash(p) for k,p in portfolio()['programs'].items()},
       'frozen_gen2_sha256':FROZEN_GEN2_SHA,
       'tuning_grid_rule_hashes':{k:v1.digest(v) for k,v in grid().items()},
       'claim_scope':'Independent-seed first-order capability confirmation only; NO autonomous editor promotion or recursive ignition.',
       'splits':'V2.5B 1501/2701 examined; V2.5C GPU development 3201/3202 and untouched holdout 4201/4202; CPU 9401/9501.',
       'candidate_selection':'Each arm selects best development Q among initial Lion .012 and two scored RuleIR proposals; selection cannot inspect holdout.',
       'conventional_selection':'Best mean development Q from prespecified 5-Lion/2-AdamW grid; same two dev neural seed blocks; never select on holdout.',
       'primary_comparator':'Stronger dev-selected conventional/fixed/static/random/gen1 control per search seed, selected BEFORE holdout. Generation 2 difference in mean holdout Q.',
       'proposals':'Two per search seed and editor; full candidate dev horizon. Random arm uses same semantic mutation catalog with independently seeded uniform sampling.',
       'topology_audit':'Rewired_01 audit on holdout block 4201 for frozen gen2, best conventional, and best non-gen2 editor of first search seed. Exploratory, not pooled.',
       'physical_cost':'Cache identical RuleIR/network/profile/block trials; log every logical proposal, retry and all physical weight updates.',
       'caveat':'Only 3 search seeds and 2 shared neural holdout blocks. No significance claim and no recursive promotion gate.'}
    p['signature']=v1.sha(v1.canonical_json(p).encode());return p


def key(rule_hash,profile,graph,block):return f'{rule_hash}|recall|{profile}|{graph}|{block}'


def check_records(rows,cfg):
    cache={};blocks=set(cfg['dev_blocks']+cfg['holdout_blocks'])
    for r in rows:
        if (r.get('profile') not in cfg['profiles'] or r.get('family')!='recall' or
            r.get('graph') not in ('MaleCNS','rewired_01') or r.get('block') not in blocks):
            raise RuntimeError('checkpoint unexpected seed/profile/graph')
        if r['graph']=='rewired_01' and not(cfg['topology_audit'] and r['block']==cfg['holdout_blocks'][0]):
            raise RuntimeError('checkpoint unexpected topology audit record')
        if v1.digest(r['program'])!=r['rule_sha256']:raise RuntimeError('checkpoint RuleIR hash corrupt')
        if r['status']=='ok':
            if (r['completed_updates']!=cfg['horizon'] or r['attempted_updates']!=cfg['horizon'] or
                [row['step'] for row in r['curve']]!=list(range(0,cfg['horizon']+1,cfg['grid']))):
                raise RuntimeError('checkpoint missing full training horizon')
            if not math.isfinite(r['Q']) or abs(r['Q']-v1.score(r['curve'],cfg['horizon']))>1e-10:
                raise RuntimeError('checkpoint learning Q does not match curve')
            if r['final_conflict_acc']!=r['curve'][-1]['conflict_acc'] or r['final_conflict_loss']!=r['curve'][-1]['conflict_loss']:
                raise RuntimeError('checkpoint final metric tampered')
            if r['ood'] is None or r['ood_conflict_acc']!=r['ood']['conflict_acc']:
                raise RuntimeError('checkpoint OOD metric tampered')
        elif r['status']=='numerical_failure':
            if not(0<=r['completed_updates']<=r['attempted_updates']<=cfg['horizon'] and r['Q']==-3.):
                raise RuntimeError('checkpoint invalid numerical failure')
        else:raise RuntimeError('checkpoint unknown status')
        k=key(r['rule_sha256'],r['profile'],r['graph'],r['block'])
        if k in cache:raise RuntimeError('checkpoint duplicate neural trial '+k)
        cache[k]=r
    return cache


def load_checkpoint(data,expected_proto):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.testzip() is not None:raise RuntimeError('corrupt checkpoint ZIP')
        if not {'protocol.json','records.json'}.issubset(z.namelist()):
            raise RuntimeError('not a V2.5C checkpoint')
        actual=json.loads(z.read('protocol.json'))
        if actual!=expected_proto:raise RuntimeError('PROTOCOL/SOURCE MISMATCH; no GPU training started')
        for name,want in expected_proto['source_files_sha256'].items():
            if name not in z.namelist() or v1.sha(z.read(name))!=want:
                raise RuntimeError('Checkpoint embedded source mismatch: '+name)
        records=json.loads(z.read('records.json'))
        check_records(records,actual['config'])
        return records


def atomic_pack(out,outzip):
    out=Path(out);outzip=Path(outzip);outzip.parent.mkdir(parents=True,exist_ok=True)
    dest=outzip.with_suffix('.zip.tmp')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ('protocol.json','records.json','searches.json','summary.json','preflight.json'):
            if (out/f).exists():z.write(out/f,arcname=f)
        for f in SOURCE_FILES:z.write(Path(__file__).with_name(f),arcname=f)
    os.replace(dest,outzip)
    return outzip


class SessionCap(Exception):pass


def random_proposal(parent,archive,rng,known,device,max_tries=100):
    """Predeclared independent random semantic search, same RuleIR safety guards."""
    edits=list(v22b.semantic_catalog(parent['program']))
    rng.shuffle(edits)
    tried=0
    for label,kind,p in edits[:max_tries]:
        tried+=1;h=v1.digest(p)
        if h in known:continue
        passed,_=v22.probe(p,device)
        if not passed:continue
        fingerprint,_=v22b.behavioral_signature(p)
        if fingerprint is None:continue
        return {'program':p,'hash':h,'kind':kind,'action':label},{'attempts':tried,'rejections':[]}
    return None,{'attempts':tried,'rejections':['exhausted']}


def summarize_values(cache,p,blocks,profiles,graph):
    rr=[cache[key(v1.digest(p),profile,graph,block)] for block in blocks for profile in profiles]
    return {'mean_Q':float(np.mean([r['Q'] for r in rr])),
            'Q_by_block_profile':{f'{r["block"]}|{r["profile"]}':r['Q'] for r in rr},
            'mean_final_accuracy':float(np.mean([r['final_conflict_acc'] for r in rr if r['final_conflict_acc'] is not None])) if all(r['final_conflict_acc'] is not None for r in rr) else None,
            'mean_ood_accuracy':float(np.mean([r['ood_conflict_acc'] for r in rr if r['ood_conflict_acc'] is not None])) if all(r['ood_conflict_acc'] is not None for r in rr) else None,
            'status_counts':{s:sum(r['status']==s for r in rr) for s in ('ok','numerical_failure')}}


def run(source,out,device,checkpoint_bytes=None,cfg=None,stop_after=None):
    source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if v1.sha(source.read_bytes())!=v1.SOURCE_SHA:
        raise RuntimeError('Incorrect Phase3C ZIP; original graph fingerprint mismatch')
    cfg=validate_cfg(cfg or config(device),device);p=protocol(cfg,device)
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=p:
        raise RuntimeError('work folder contains incompatible experiment')
    if checkpoint_bytes is not None:
        records=load_checkpoint(checkpoint_bytes,p)
        if (out/'records.json').exists():
            local=json.loads((out/'records.json').read_text())
            check_records(local,cfg)
            if len(local)>len(records):
                raise RuntimeError('Stale uploaded checkpoint: more completed trials exist locally; use newest ZIP or a fresh Colab runtime')
    elif (out/'records.json').exists():
        records=json.loads((out/'records.json').read_text());check_records(records,cfg)
    else:records=[]
    existing=len(records);cache=check_records(records,cfg)
    source_graphs,ins,outs=v1.load_graphs(source)
    v1.atomic_json(out/'protocol.json',p)
    zip_path=out.parent/'NeuroForge_RSI_V2_5C_GPU_Results.zip'
    # Protected numerical/task preflight; never inspect holdout performance during proposal selection.
    if not (out/'preflight.json').exists():
        checks={'tasks':tasks.run_tests(device), 'optimizer':v1.preflight(source_graphs,ins,outs,device),
                'device_name':torch.cuda.get_device_name(0) if device.type=='cuda' else platform.platform(),
                'torch_version':str(torch.__version__)}
        v1.atomic_json(out/'preflight.json',checks)
    v1.atomic_json(out/'records.json',records)
    atomic_pack(out,zip_path)
    print(f'RESUME CONFIRMED: {existing} existing neural trials preserved; horizon {cfg["horizon"]}',flush=True)
    start_clock=time.monotonic();new=0;hits=0;phase='dev';searches={};status_note=None
    def evaluate_rule(program,blocks,graph='MaleCNS'):
        nonlocal new,hits
        v1.validate(program)
        for block in blocks:
            for profile in cfg['profiles']:
                k=key(v1.digest(program),profile,graph,block)
                if k in cache:hits+=1;continue
                if stop_after is not None and new>=stop_after:raise SessionCap('interrupted for resume validation')
                if new and time.monotonic()-start_clock>=cfg['soft_seconds']:
                    raise SessionCap('soft T4 session limit reached; resume from ZIP')
                run_cfg={**cfg,'graph':graph}
                r=previous.trial(program,profile,block,source_graphs,ins,outs,run_cfg,device)
                if r['status']!='ok':print('WARNING: numerical failure',k,r['reason'],flush=True)
                records.append(r);cache[k]=r;new+=1
                v1.atomic_json(out/'records.json',records)
                atomic_pack(out,zip_path)
                print(f'[{len(records)}] {graph} {profile} block={block} Q={r["Q"]:+.4f}',flush=True)
        return summarize_values(cache,program,blocks,cfg['profiles'],graph)
    try:
        initial=v23.rule_anchor('Lion','lr012')
        # Conventional grid selection happens on GPU DEV ONLY and before holdout.
        library=grid();grid_dev={name:evaluate_rule(code,cfg['dev_blocks']) for name,code in library.items()}
        library_best=max(library,key=lambda x:(grid_dev[x]['mean_Q'],-list(library).index(x)))
        searches={'conventional_grid_development':{k:round(v['mean_Q'],10) for k,v in grid_dev.items()},
                  'conventional_selected_name':library_best,
                  'conventional_selected_rule':library[library_best],
                  'conventional_selected_hash':v1.digest(library[library_best]),
                  'proposal_searches':{}}
        v1.atomic_json(out/'searches.json',searches);atomic_pack(out,zip_path)
        start_dev=evaluate_rule(initial,cfg['dev_blocks'])
        editor_programs=portfolio()['programs']
        for seed in cfg['search_seeds']:
            searches['proposal_searches'][str(seed)]={}
            for arm in ARMS:
                archive=[{'id':'anchor','hash':v1.digest(initial),'program':initial,
                          'q':start_dev['mean_Q'],'kind':'anchor'}]
                events=[]
                for step in range(cfg['proposal_budget']):
                    # Key seeds are shared across fixed editor policies; random arm
                    # uses separate independent stream to avoid being fixed in disguise.
                    rng=random.Random(int(seed)+step*1901+(917 if arm=='random_search' else 0))
                    if arm=='random_search':
                        parent=rng.choice(archive)
                        candidate,meta=random_proposal(parent,archive,rng,{x['hash'] for x in archive},torch.device('cpu'))
                    else:
                        parent=v23.choose_parent(editor_programs[arm],archive,rng)
                        candidate,meta=v23.choose_rule_edit(editor_programs[arm],parent,archive,rng,
                            {x['hash'] for x in archive},torch.device('cpu'))
                    event={'step':step,'parent':parent['hash'],'attempts':meta['attempts']}
                    if candidate is None:
                        event.update(child=None,reason='catalog exhausted or invalid')
                    else:
                        result=evaluate_rule(candidate['program'],cfg['dev_blocks'])
                        event.update(child=candidate['hash'],family=candidate['kind'],action=candidate['action'],
                                     dev_Q=result['mean_Q'])
                        archive.append({'id':f'step_{step}','hash':candidate['hash'],
                            'program':candidate['program'],'q':result['mean_Q'],'kind':candidate['kind']})
                    events.append(event)
                    searches['proposal_searches'][str(seed)][arm]={'events':events,'stage':'searching'}
                    v1.atomic_json(out/'searches.json',searches);atomic_pack(out,zip_path)
                winner=max(enumerate(archive),key=lambda kv:(kv[1]['q'],-kv[0]))[1]
                searches['proposal_searches'][str(seed)][arm]={
                    'events':events,'stage':'selected','dev_selected_Q':winner['q'],
                    'selected_rule_hash':winner['hash'],'selected_rule':winner['program'],
                    'dev_gain_vs_start':winner['q']-start_dev['mean_Q'],
                    'logical_proposals':len(events),
                    'accepted_generation':'ungated/frozen; no EditorIR promotion'}
                v1.atomic_json(out/'searches.json',searches);atomic_pack(out,zip_path)
        # Freeze the primary comparator without using a single holdout result.
        for seed in cfg['search_seeds']:
            arms=searches['proposal_searches'][str(seed)]
            fixed_candidates=[('conventional',grid_dev[library_best]['mean_Q']),
                              *[(a,arms[a]['dev_selected_Q']) for a in ARMS if a!='inherited_gen2']]
            best_name,best_q=max(enumerate(fixed_candidates),key=lambda it:(it[1][1],-it[0]))[1]
            searches['proposal_searches'][str(seed)]['preselected_control']={
                'name':best_name,'dev_Q':best_q,
                'rule_hash':v1.digest(library[library_best]) if best_name=='conventional' else arms[best_name]['selected_rule_hash']}
        v1.atomic_json(out/'searches.json',searches);atomic_pack(out,zip_path)
        phase='holdout'
        # No candidate generation past this point, and no replacement of dev selections.
        candidate_codes={v1.digest(initial):initial}
        for label,program in library.items():candidate_codes[v1.digest(program)]=program
        for seed in cfg['search_seeds']:
            for arm in ARMS:
                entry=searches['proposal_searches'][str(seed)][arm]
                candidate_codes[entry['selected_rule_hash']]=entry['selected_rule']
        # Holdout only predeclared references and dev-selected rules, NOT the
        # entire sweep (which was already ranked solely on development data).
        required_holdout={v1.digest(initial),v1.digest(library[library_best]),
                          v1.digest(library['Lion_lr024']),v1.digest(library['Lion_lr_large'])}
        required_holdout.update(searches['proposal_searches'][str(seed)][arm]['selected_rule_hash']
                                for seed in cfg['search_seeds'] for arm in ARMS)
        holdout_values={hash_:evaluate_rule(program,cfg['holdout_blocks'])
                        for hash_,program in candidate_codes.items() if hash_ in required_holdout}
        # Conservative reported fixed winner uses dev preselection per seed, never holdout winner.
        detail={}
        for seed in cfg['search_seeds']:
            arms=searches['proposal_searches'][str(seed)]
            chosen=arms['inherited_gen2']['selected_rule_hash']
            control=arms['preselected_control']['rule_hash']
            a=holdout_values[chosen];b=holdout_values[control]
            deltas={k:a['Q_by_block_profile'][k]-b['Q_by_block_profile'][k]
                    for k in a['Q_by_block_profile']}
            detail[str(seed)]={'gen2_selected_hash':chosen,
                'gen2_dev_Q':arms['inherited_gen2']['dev_selected_Q'],
                'gen2_holdout':a,'control_name':arms['preselected_control']['name'],
                'control_rule_hash':control,'control_holdout':b,
                'paired_Q_delta':deltas,'mean_Q_delta':float(np.mean(list(deltas.values()))),
                'beats_preselected_control':float(np.mean(list(deltas.values())))>0}
        # Optional held-out topology audit: prespecified separate exploratory endpoint.
        topology={}
        if cfg['topology_audit']:
            seed=str(cfg['search_seeds'][0]);arms=searches['proposal_searches'][seed]
            for name,h in (('gen2',arms['inherited_gen2']['selected_rule_hash']),
                           ('control',arms['preselected_control']['rule_hash']),
                           ('Lion_030',v1.digest(library['Lion_lr_large']))):
                topology[name]=evaluate_rule(candidate_codes[h],cfg['holdout_blocks'][:1],graph='rewired_01')
        diffs=[d['mean_Q_delta'] for d in detail.values()]
        phase='complete'
        summary={'version':VERSION,'complete':True,'stage':phase,
                 'new_trials_this_invocation':new,'restored_trials':existing,
                 'physical_neural_trials':len(records),
                 'neural_updates':sum(r['completed_updates'] for r in records),
                 'numerical_failures':sum(r['status']!='ok' for r in records),
                 'search_seed_count':len(cfg['search_seeds']),
                 'holdout_blocks':cfg['holdout_blocks'],'profiles':cfg['profiles'],
                 'grid_dev_selected':library_best,'grid_dev_mean_Q':grid_dev[library_best]['mean_Q'],
                 'grid_holdout_mean_Q':holdout_values[v1.digest(library[library_best])]['mean_Q'],
                 'search_seed_results':detail,
                 'primary_mean_gen2_minus_preselected_control_Q':float(np.mean(diffs)),
                 'primary_seed_deltas':diffs,
                 'all_search_seeds_beat_control':all(x>0 for x in diffs),
                 'exploratory_rewired_topology':topology,
                 'interpretation_warning':'Frozen editor first-order discovery capability ONLY. Reused holdout network blocks across search seeds; uncertainty not 3 independent neural replications. No autonomous meta-edit acceptance or recursive improvement proven.'}
    except SessionCap as err:
        status_note=str(err)
        summary={'version':VERSION,'complete':False,'stage':phase,'reason':status_note,
                 'new_trials_this_invocation':new,'restored_trials':existing,
                 'physical_neural_trials':len(records),'neural_updates':sum(r['completed_updates'] for r in records),
                 'resume':'Upload Phase3C original and latest V2.5C partial ZIP together; filenames ignored.'}
    v1.atomic_json(out/'records.json',records)
    v1.atomic_json(out/'searches.json',searches)
    v1.atomic_json(out/'summary.json',summary)
    atomic_pack(out,zip_path)
    return summary,zip_path
