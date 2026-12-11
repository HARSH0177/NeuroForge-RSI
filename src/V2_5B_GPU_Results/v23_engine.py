"""NeuroForge-RSI V2.3: bounded self-modifying EditorIR research prototype.

An executable EditorIR controls RuleIR proposal selection AND contains its own
SELF_EDIT instruction that generates candidate successor EditorIR programs.
A protected outer acceptance/evaluation controller is intentionally immutable.
This is a bounded second-order engineering experiment, not open-ended RSI.

Requires byte-identical archived v21_engine.py, v22_engine.py, v22b_engine.py.
"""
from __future__ import annotations
import collections
import copy
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import v21_engine as v1
import v22_engine as v22
import v22b_engine as v22b

VERSION = '2.3.0'
# Runtime-only extension; original V2.1 source must remain byte-identical.
v1.C.update({'lr018': .018, 'lr024': .024, 'lr036': .036})
v1.INPUTS=tuple(['w','g','m','v','t']+list(v1.C))

PARENT_MODES=('best','tournament','uniform','latest')
FAMILY_MODES=('any','structural','moment','decay','learning_rate','balanced')
FILTER_MODES=('none','rare_family','shortest')
PICK_MODES=('uniform','priority','complexity')
META_MODES=('search','self','any')
INSTRUCTION_VALUES={
    'PARENT':PARENT_MODES,
    'FAMILY':FAMILY_MODES,
    'FILTER':FILTER_MODES,
    'PICK':PICK_MODES,
    'SELF_EDIT':META_MODES,
}
REQUIRED=('PARENT','FAMILY','PICK','SELF_EDIT')
MAX_EDITOR_ROWS=6


def editor_validate(program):
    p=tuple(tuple(x) for x in program)
    if len(p)<4 or len(p)>MAX_EDITOR_ROWS:
        raise ValueError('EditorIR length out of range')
    names=[x[0] for x in p]
    if any(len(row)!=2 or row[0] not in INSTRUCTION_VALUES or row[1] not in INSTRUCTION_VALUES[row[0]] for row in p):
        raise ValueError('invalid EditorIR opcode or typed argument')
    if names.count('PARENT')!=1 or names.count('FAMILY')!=1 or names.count('PICK')!=1 or names.count('SELF_EDIT')!=1:
        raise ValueError('missing or duplicated required editor instruction')
    if names.count('FILTER')>2:raise ValueError('too many optional filters')
    if not(names.index('PARENT')<names.index('FAMILY')<names.index('PICK')<names.index('SELF_EDIT')):
        raise ValueError('invalid EditorIR execution order')
    if any(i<names.index('FAMILY') or i>names.index('PICK') for i,n in enumerate(names) if n=='FILTER'):
        raise ValueError('filters must execute before picking a rule mutation')
    return p


def editor_hash(program):
    return v1.sha(v1.canonical_json(editor_validate(program)).encode())


def editor_init():
    return editor_validate((('PARENT','uniform'),('FAMILY','any'),('PICK','uniform'),('SELF_EDIT','any')))

def editor_static_adaptive():
    """A conventional fixed, fitness-guided search-policy control. Never self-edited."""
    return editor_validate((('PARENT','best'),('FAMILY','balanced'),
                            ('FILTER','rare_family'),('PICK','uniform'),('SELF_EDIT','any')))


def rule_anchor(name,token):
    if name not in ('Lion','AdamW'):raise ValueError('unsupported anchor')
    p=v1.BASE[name];code,outs=p
    code=tuple(tuple(token if x=='lr' else x for x in row) for row in code)
    return v1.canonical((code,outs))


def rule_info(program):
    p=v1.canonical(program)
    return {'program':p,'hash':v1.digest(p)}


def editor_neighbors(program,mode):
    """Typed, bounded edits. SELF_EDIT's current mode determines what it can edit.

    A permitted structural edit inserts/removes a FILTER row. Every proposed
    editor is executable by the same immutable EditorIR interpreter.
    """
    p=editor_validate(program)
    items=[]
    def offer(label,new):
        try:
            q=editor_validate(new)
            if editor_hash(q)!=editor_hash(p):items.append((label,q))
        except (ValueError,IndexError):pass
    for i,(op,val) in enumerate(p):
        if mode=='search' and op=='SELF_EDIT':continue
        if mode=='self' and op!='SELF_EDIT':continue
        for newval in INSTRUCTION_VALUES[op]:
            if newval!=val:
                candidate=list(p);candidate[i]=(op,newval)
                offer(f'{op}:{val}->{newval}',candidate)
    if mode!='self':
        for i in range(len(p)):
            if p[i][0]=='FILTER':
                candidate=list(p);candidate.pop(i)
                offer(f'REMOVE_FILTER:{i}',candidate)
        if len(p)<MAX_EDITOR_ROWS:
            where=next(i for i,r in enumerate(p) if r[0]=='PICK')
            for choice in FILTER_MODES:
                candidate=list(p);candidate.insert(where,('FILTER',choice))
                offer(f'ADD_FILTER:{choice}',candidate)
    unique={}
    for lab,q in items: unique.setdefault(editor_hash(q),(lab,q))
    return list(unique.values())


def editor_self_edit(program,seed,existing=()):
    """Executes the *current editor's own* SELF_EDIT instruction.

    The hardcoded instruction interpreter/grammar and independent judge remain
    outside editable code. Candidate generation is therefore bounded RSI.
    """
    p=editor_validate(program)
    mode=next(val for op,val in p if op=='SELF_EDIT')
    pool=editor_neighbors(p,mode)
    rng=random.Random(int(seed));rng.shuffle(pool)
    forbidden=set(existing)
    for label,q in pool:
        if editor_hash(q) not in forbidden:
            return {'code':q,'edit':label,'parent_editor_hash':editor_hash(p),
                    'result_editor_hash':editor_hash(q),'self_edit_mode':mode,
                    'attempted_options':len(pool)}
    raise RuntimeError('EditorIR neighborhood exhausted')


def choose_parent(program,archive,rng):
    mode=dict(editor_validate(program))['PARENT']
    if mode=='latest':return archive[-1]
    if mode=='uniform':return rng.choice(archive)
    if mode=='best':return max(archive,key=lambda x:(x['q'],x['hash']))
    if mode=='tournament':
        sample=rng.sample(archive,min(3,len(archive)))
        return max(sample,key=lambda x:(x['q'],x['hash']))
    raise AssertionError(mode)


def choose_rule_edit(editor,parent,archive,rng,known,device,max_tries=100):
    """Interpret PARENT/FAMILY/FILTER/PICK, then emit a valid RuleIR candidate.

    This method never sees audit data. Failures/duplicates count as proposals,
    but cannot be selected on early learning scores.
    """
    p=editor_validate(editor)
    config=dict(p)
    edits=v22b.semantic_catalog(parent['program'])
    family=config['FAMILY']
    if family not in ('any','balanced'):
        target=[e for e in edits if e[1]==family]
        if target:edits=target
    for op,val in p:
        if op!='FILTER':continue
        if val=='shortest':
            k=min(len(x[2][0]) for x in edits) if edits else 0
            short=[x for x in edits if len(x[2][0])<=k+2]
            if short:edits=short
        elif val=='rare_family':
            counts=collections.Counter(x['kind'] for x in archive if 'kind' in x)
            w=min(counts[e[1]] for e in edits) if edits else 0
            rare=[e for e in edits if counts[e[1]]==w]
            if rare:edits=rare
    if not edits:return None,{'rejections':[{'reason':'empty_catalogue'}],'attempts':0}
    ranked=list(edits)
    rng.shuffle(ranked)
    if config['PICK']=='priority':
        ranked.sort(key=lambda e:('learning_rate'!=e[1],e[0]))
    elif config['PICK']=='complexity':
        ranked.sort(key=lambda e:(len(e[2][0]),e[0]))
    elif config['FAMILY']=='balanced':
        cnt=collections.Counter(x.get('kind') for x in archive)
        ranked.sort(key=lambda e:(cnt[e[1]],e[0]))
    rejects=[]
    for lab,kind,q in ranked[:max_tries]:
        h=v1.digest(q)
        if h in known:
            rejects.append({'reason':'duplicate','hash':h,'edit':lab});continue
        passed,reason=v22.probe(q,device)
        if not passed:
            rejects.append({'reason':'unsafe','hash':h,'edit':lab,'details':reason});continue
        fp,reason=v22b.behavioral_signature(q)
        if fp is None:
            rejects.append({'reason':'bad_behavior','hash':h,'edit':lab,'details':reason});continue
        # Unlike no-op testing, this fingerprint is NOT a proof of equivalence.
        return {'program':q,'hash':h,'action':lab,'kind':kind,'fp':fp},\
               {'rejections':rejects,'attempts':len(rejects)+1,'chosen_family':kind}
    return None,{'rejections':rejects,'attempts':len(rejects)}


def test_fixture():
    """Independent deterministic editor-interpreter/selection positive control.

    The artificial landscape is explicitly constructed for reachability. This
    cannot establish neural capability or significant recursive improvement.
    """
    base=editor_init()
    edited=editor_validate((('PARENT','best'),('FAMILY','learning_rate'),
                            ('FILTER','rare_family'),('PICK','priority'),('SELF_EDIT','any')))
    def toy_score(code,scenario):
        c=dict(editor_validate(code))
        return (int(c['PARENT']=='best')*.3 + int(c['FAMILY']=='learning_rate')*.5 +
                int(c['PICK']=='priority')*.12 +
                int(('FILTER','rare_family') in code)*.05 + scenario*.003)
    # Verify each improvement is a valid one-step self-edit and can be executed
    # in a fresh-start rule-selection fixture.
    trials=[]
    incumbent=base
    for gen in range(3):
        # Search seed choices on the known positive-control fixture. Unlike a
        # simple grammar-neighbor test, every offspring is generated by the
        # actual inherited SELF_EDIT interpreter. This IS guided test design.
        match=None
        for seed in range(400):
            proposal=editor_self_edit(incumbent,seed)
            if toy_score(proposal['code'],0)>toy_score(incumbent,0):
                match=(seed,proposal)
                break
        assert match is not None
        seed,proposal=match
        child=proposal['code']
        assert proposal['parent_editor_hash']==editor_hash(incumbent)
        assert proposal['result_editor_hash']==editor_hash(child)
        trials.append({'generation':gen+1,'seed_search_attempts':seed+1,
                       'edit':proposal['edit'],'parent':editor_hash(incumbent),
                       'child':editor_hash(child),'before':toy_score(incumbent,0),
                       'after':toy_score(child,0)})
        incumbent=child
    # Fresh scenario changes the task offset; this deliberately simple fixture
    # is NOT adequate evidence for task-family generalization.
    assert toy_score(incumbent,7)>toy_score(base,7)
    # Separately verify actual self_edit dispatch with the mutable SELF_EDIT op.
    generated=editor_self_edit(base,1234,{editor_hash(base)})
    assert generated['parent_editor_hash']==editor_hash(base)
    assert generated['result_editor_hash']!=editor_hash(base)
    return {'positive_control':'constructed editor scoring fixture (not neural)',
            'success':True,'three_valid_beneficial_neighbor_steps':trials,
            'heldout_fixture_baseline':toy_score(base,7),
            'heldout_fixture_final':toy_score(incumbent,7),
            'self_edit_dispatch':{'edit':generated['edit'],'mode':generated['self_edit_mode']},
            'warning':'Guided best-neighbor enumeration, not autonomous self-improvement.'}


def verify_lion_scale():
    """Check exact-math equivalence of Lion .024 to V2.2b R00's scaled .012."""
    p=rule_anchor('Lion','lr024')
    base=rule_anchor('Lion','lr012')
    code,outs=base
    scaled=v1.canonical((tuple(code)+(('r%d'%len(code),'mul',outs[0],'two'),),
                         ('r%d'%len(code),outs[1],outs[2])))
    a=v1.Rule(p,torch.device('cpu'),torch.float64)
    b=v1.Rule(scaled,torch.device('cpu'),torch.float64)
    mx=0.
    for k in (1,2,40,600):
        w=torch.tensor([-.5,.25,.1,-.2],dtype=torch.float64)
        g=torch.tensor([.02,-.01,.03,-.04],dtype=torch.float64)
        m=torch.tensor([.01,-.02,.0,.01],dtype=torch.float64)
        v=torch.zeros_like(w)
        x=a.step(w,g,m,v,k);y=b.step(w,g,m,v,k)
        mx=max(mx,max(float(torch.max(torch.abs(u-t))) for u,t in zip(x,y)))
    assert mx<1e-12
    return {'max_abs_difference':mx,'rule_id':'Lion_lr0.024',
            'note':'Lion .024 vs V2.2b R00 = twice Lion .012 update; float64 state comparisons.'}


def config(device):
    if device.type=='cuda':
        return {'preset':'GPU full-horizon V2.3','meta_rounds':3,'rule_steps':3,
                'horizon':600,'grid':100,'batch':64,'val_n':128,
                'soft_seconds':1350,
                'meta_dev_tasks':[
                    {'name':'dev_MaleCNS_Lion','graph':'MaleCNS','block':241,'start':'Lion_lr0.012'},
                    {'name':'dev_MaleCNS_AdamW','graph':'MaleCNS','block':242,'start':'AdamW_lr0.012'},
                ],
                'transfer_tasks':[
                    {'name':'held_MaleCNS_Lion024','graph':'MaleCNS','block':341,'start':'Lion_lr0.024'},
                    {'name':'held_rewired_AdamW','graph':'rewired_00','block':342,'start':'AdamW_lr0.012'},
                    {'name':'held_rewired1_Lion024','graph':'rewired_01','block':343,'start':'Lion_lr0.024'},
                ]}
    return {'preset':'CPU engineering only','meta_rounds':2,'rule_steps':2,
            'horizon':12,'grid':4,'batch':16,'val_n':32,'soft_seconds':600,
            'meta_dev_tasks':[
                {'name':'dev_MaleCNS_Lion','graph':'MaleCNS','block':241,'start':'Lion_lr0.012'},
                {'name':'dev_MaleCNS_AdamW','graph':'MaleCNS','block':242,'start':'AdamW_lr0.012'},
            ],
            'transfer_tasks':[
                {'name':'held_MaleCNS_Lion024','graph':'MaleCNS','block':341,'start':'Lion_lr0.024'},
                {'name':'held_rewired_AdamW','graph':'rewired_00','block':342,'start':'AdamW_lr0.012'},
            ]}


def validate_cfg(cfg,device):
    assert cfg['horizon']%cfg['grid']==0
    assert cfg['meta_rounds']>=1 and cfg['rule_steps']>=2
    assert cfg['batch']%4==cfg['val_n']%4==0
    tr=cfg['meta_dev_tasks'];te=cfg['transfer_tasks']
    assert tr and te
    assert len({t['name'] for t in tr+te})==len(tr)+len(te)
    assert set(t['block'] for t in tr).isdisjoint(t['block'] for t in te)
    assert set(t['block'] for t in tr+te).isdisjoint({31,32,131,132,21,22,121,122})
    if device.type=='cuda':assert cfg['horizon']==600 and cfg['grid']==100
    return cfg


def atomic_write(path,obj):v1.atomic_json(Path(path),obj)


class BudgetStop(Exception):pass


class Lab:
    def __init__(self,source,out,cfg,device):
        self.source=Path(source);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.cfg=validate_cfg(cfg,device);self.device=device
        self.graphs,self.ins,self.outs=v1.load_graphs(source)
        self.anchors=self.build_anchors()
        for spec in self.cfg['meta_dev_tasks']+self.cfg['transfer_tasks']:
            if spec['start'] not in self.anchors:raise ValueError('unknown anchor: '+spec['start'])
        self.static_files={n:Path(__file__).with_name(n).read_text() for n in
                           ('v21_engine.py','v22_engine.py','v22b_engine.py','v23_engine.py')}
        self.prot=self.make_protocol()
        pp=self.out/'protocol.json'
        old=json.loads(pp.read_text()) if pp.exists() else None
        if old and old['signature']!=self.prot['signature']:
            raise RuntimeError('Resume signature mismatch: device/config/code/source/library changed')
        if not old and ((self.out/'ledger.json').exists() or (self.out/'state.json').exists()):
            raise RuntimeError('Orphan result checkpoint: use a new directory')
        atomic_write(pp,self.prot)
        for k,code in self.static_files.items():(self.out/k).write_text(code)
        self.ledger=json.loads((self.out/'ledger.json').read_text()) if (self.out/'ledger.json').exists() else []
        self.state=json.loads((self.out/'state.json').read_text()) if (self.out/'state.json').exists() else {
            'stage':'preflight','editor_candidates':[], 'editor_results':{},
            'meta_attempts':[],'finalists':{},'transfer_results':{}}
        self.keys={}
        for r in self.ledger:
            k=(r['hash'],r['graph'],r['block'])
            if k in self.keys:raise RuntimeError('duplicate persisted trial')
            self.keys[k]=r
        self.start_time=time.perf_counter()
        self.new_neural_evaluations=0
        self.logical_neural_calls=0
        self.total_proposal_attempts=0

    @staticmethod
    def build_anchors():
        choices=[('Lion','lr012',.012),('Lion','lr018',.018),('Lion','lr024',.024),
                 ('Lion','lr_large',.03),('AdamW','lr012',.012),('AdamW','lr024',.024)]
        return {f'{n}_lr{lr:0.3f}':rule_info(rule_anchor(n,t)) for n,t,lr in choices}

    def make_protocol(self):
        data={'phase':'V2.3','version':VERSION,'config':self.cfg,'device':str(self.device),
              'gpu':torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else None,
              'torch':torch.__version__,'numpy':np.__version__,
              'connectome_sha256':v1.sha(self.source.read_bytes()),
              'sources':{k:v1.sha(txt.encode()) for k,txt in self.static_files.items()},
              'graphs':{k:v1.sha(a.tobytes()) for k,a in self.graphs.items()},
              'anchor_hashes':{k:v['hash'] for k,v in self.anchors.items()},
              'editor_ir_grammar':INSTRUCTION_VALUES,
              'selection':'Meta-dev tasks only; meta-fitness = average best-so-far Q gain over initial rule;'
                          ' final editor transfer is fresh-start on held-out blocks; no use of transfer scores in selection.',
              'search_controls':'fixed original EditorIR, predeclared fixed adaptive EditorIR, adaptive self-edit lineage, random-parent self-edit lineage; matched rule-search slots',
              'first_order_budget':'same rule_steps + baseline per task/editor; full-horizon scoring only; caching by task/rule hash',
              'limitation':'Same synthetic task family on distinct graphs/seed blocks. Two meta-dev tasks and three transfer tasks are underpowered.',
              'positive_control_note':'Separate artificial known-reachable editor fixture; not a neural research claim'}
        data['signature']=v1.sha(v1.canonical_json(data).encode())
        return data

    def checkpoint(self):
        atomic_write(self.out/'state.json',self.state)
        atomic_write(self.out/'ledger.json',self.ledger)

    def time_check(self):
        if time.perf_counter()-self.start_time>=self.cfg['soft_seconds']:
            raise BudgetStop('soft session cap reached; save ZIP and resume')

    def evaluate_rule(self,rule,task,phase):
        self.logical_neural_calls+=1
        key=(rule['hash'],task['graph'],task['block'])
        if key in self.keys:return self.keys[key]
        self.time_check()
        tc={'long':self.cfg['horizon'],'short':min(200,self.cfg['horizon']),
            'grid':self.cfg['grid'],'batch':self.cfg['batch'],'val_n':self.cfg['val_n']}
        item={'name':rule.get('name','RuleIR'), 'program':rule['program'],'hash':rule['hash']}
        r=v1.trial(item,task['graph'],task['block'],self.graphs,self.ins,self.outs,tc,self.device)
        r['phase']=phase
        self.ledger.append(r);self.keys[key]=r;self.new_neural_evaluations+=1
        self.checkpoint()
        print(f"{phase}: {task['name']} {item['name']} Q={r['long_q']:+.4f} [{r['status']}]",flush=True)
        return r

    def run_fresh_editor(self,editor,task,phase,editor_name):
        p=editor_validate(editor)
        start_info=copy.deepcopy(self.anchors[task['start']]);start_info['name']=task['start']
        start_row=self.evaluate_rule(start_info,task,phase)
        start_q=start_row['long_q']
        archive=[{'program':start_info['program'],'hash':start_info['hash'],
                  'q':start_q,'kind':'anchor','origin':'start'}]
        known={start_info['hash']}
        events=[]
        for i in range(self.cfg['rule_steps']):
            rng=random.Random(481200+i*101+task['block']*503)
            parent=choose_parent(p,archive,rng)
            child,diag=choose_rule_edit(p,parent,archive,rng,known,self.device)
            self.total_proposal_attempts+=diag['attempts']
            if child is None:
                events.append({'step':i,'status':'no_viable_candidate','parent':parent['hash'],
                               'details':diag})
                continue
            child['name']=editor_name+f'_rule{i}'
            row=self.evaluate_rule(child,task,phase)
            child_q=row['long_q']
            archive.append({'program':child['program'],'hash':child['hash'],'q':child_q,
                            'kind':child['kind'],'origin':'generated'})
            known.add(child['hash'])
            events.append({'step':i,'status':row['status'],'parent':parent['hash'],
                           'child':child['hash'],'edit':child['action'],'family':child['kind'],
                           'q':child_q,'diagnostics':diag})
        best=max(archive,key=lambda x:x['q'])
        return {'task':task['name'],'editor_hash':editor_hash(p),'editor_code':p,
                'initial_q':start_q,'best_q':best['q'],'gain_q':best['q']-start_q,
                'best_rule_hash':best['hash'], 'best_rule_origin':best['origin'],
                'generated_rules':len(archive)-1,'rule_evaluations_logical':len(events)+1,
                'events':events}

    def assess_editor(self,code,phase,name):
        tasks=self.cfg['meta_dev_tasks'] if phase=='meta_dev' else self.cfg['transfer_tasks']
        h=editor_hash(code)
        # Entire assessment is reproducible from initial RuleIR; no transfer of
        # optimized rules, weights, archives or candidate evaluation histories.
        cases=[self.run_fresh_editor(code,t,phase,name) for t in tasks]
        gains=[c['gain_q'] for c in cases]
        return {'editor_hash':h,'editor_code':editor_validate(code),'score':float(np.mean(gains)),
                'gains':gains,'cases':cases,'case_count':len(cases)}

    def run_preflight(self):
        pf_path=self.out/'preflight.json'
        if not pf_path.exists():
            pre=v1.preflight(self.graphs,self.ins,self.outs,self.device)
            assert len(pre['parity'])==20
            pre['editor_positive_control']=test_fixture()
            pre['lion024_reference']=verify_lion_scale()
            atomic_write(pf_path,pre)
        self.state['stage']='meta_search'
        self.checkpoint()

    def meta_candidates(self):
        result=[{'id':'fixed','arm':'fixed','generation':0,'code':editor_init(),
                 'hash':editor_hash(editor_init()),'parent':None,'edit':'initial'},
                {'id':'static_adaptive','arm':'static_control','generation':0,
                 'code':editor_static_adaptive(),'hash':editor_hash(editor_static_adaptive()),
                 'parent':None,'edit':'predeclared_nonselfmodifying_adaptive_editor'}]
        result+=self.state['editor_candidates']
        return result

    def create_editor(self,arm,generation):
        allc=self.meta_candidates()
        own=[x for x in allc if x['arm']==arm]
        pool=[x for x in allc if x['id']=='fixed' or x['arm']==arm]
        if arm=='adaptive':
            scores=self.state['editor_results']
            parent=max(pool,key=lambda x:(scores.get(x['id'],{}).get('score',float('-inf')),x['hash']))
        elif arm=='random':
            rng=random.Random(51820+generation*727)
            parent=rng.choice(pool)
        else:raise ValueError(arm)
        existing={x['hash'] for x in allc}
        edit=editor_self_edit(parent['code'],seed=9271+generation*1231+(0 if arm=='adaptive' else 641),existing=existing)
        return {'id':f'{arm[0].upper()}{generation:02d}', 'arm':arm,'generation':generation+1,
                'code':edit['code'],'hash':edit['result_editor_hash'],
                'parent':parent['id'],'parent_hash':parent['hash'],
                'edit':edit['edit'],'self_edit_mode':edit['self_edit_mode'],
                'operator_work':edit['attempted_options']}

    def search_meta(self):
        allc=self.meta_candidates()
        for cid,code in (('fixed',editor_init()),('static_adaptive',editor_static_adaptive())):
            if cid not in self.state['editor_results']:
                r=self.assess_editor(code,'meta_dev',cid)
                self.state['editor_results'][cid]=r
                self.checkpoint()
        for gen in range(self.cfg['meta_rounds']):
            for arm in ('adaptive','random'):
                cid=f'{arm[0].upper()}{gen:02d}'
                cand=next((c for c in self.state['editor_candidates'] if c['id']==cid),None)
                if cand is None:
                    cand=self.create_editor(arm,gen)
                    self.state['editor_candidates'].append(cand)
                    self.checkpoint()
                if cid not in self.state['editor_results']:
                    r=self.assess_editor(cand['code'],'meta_dev',cid)
                    self.state['editor_results'][cid]=r
                    self.checkpoint()
                    print(f"EDITOR {cid} <- {cand['parent']} {cand['edit']}: meta-Qgain {r['score']:+.5f}",flush=True)
        self.state['stage']='transfer'
        self.checkpoint()

    def run_transfer(self):
        if not self.state['finalists']:
            allc=self.meta_candidates()
            es=self.state['editor_results']
            final={'fixed':'fixed','static_adaptive':'static_adaptive'}
            for arm in ('adaptive','random'):
                pool=[c for c in allc if c['arm']==arm]
                winner=max(pool,key=lambda c:(es[c['id']]['score'],c['hash']))
                final[arm]=winner['id']
            self.state['finalists']=final
            self.checkpoint()
        lookup={c['id']:c for c in self.meta_candidates()}
        for role,cid in self.state['finalists'].items():
            if role not in self.state['transfer_results']:
                r=self.assess_editor(lookup[cid]['code'],'transfer',role)
                self.state['transfer_results'][role]=r
                self.checkpoint()
                print(f"TRANSFER {role} ({cid}): gain {r['score']:+.5f}",flush=True)
        self.state['stage']='complete'
        self.checkpoint()

    def report(self):
        rows=[]
        for c in self.meta_candidates():
            r=self.state['editor_results'].get(c['id'])
            rows.append({'id':c['id'],'arm':c['arm'],'parent':c['parent'],
                         'generation':c['generation'],'edit':c['edit'],'hash':c['hash'],
                         'meta_dev_mean_gain':r['score'] if r else None})
        tests={role:{'editor_id':self.state['finalists'].get(role),
                     'mean_gain':r['score'],'per_task_gain':r['gains'],
                     'cases':r['cases']}
               for role,r in self.state['transfer_results'].items()}
        return {'version':VERSION,'stage':self.state['stage'],
                'complete':self.state['stage']=='complete',
                'device':str(self.device),'editor_candidates':rows,
                'finalists':self.state['finalists'],
                'independent_transfer':tests,
                'actual_neural_training_trials':len(self.ledger),
                'neural_training_updates':sum(x['completed_updates'] for x in self.ledger),
                'training_seconds_sum':sum(x['elapsed_seconds'] for x in self.ledger),
                'numerical_failures':sum(x['status']!='ok' for x in self.ledger),
                'logical_neural_calls_this_invocation':self.logical_neural_calls,
                'physical_new_trials_this_invocation':self.new_neural_evaluations,
                'proposal_attempts_this_invocation':self.total_proposal_attempts,
                'cached_trial_keys_unique':len(self.keys),
                'screening':'Full horizon for each viable unique neural candidate; 100-step checkpoints not selection gates.',
                'evidence':'Meta-editor changed own code and executed the offspring editor in fresh RuleIR search; a positive transfer gain vs controls must be observed separately.',
                'limitation':'Tiny seed/task samples and common synthetic task family. No general biological or open-ended RSI inference.'}

    def run(self):
        try:
            if self.state['stage']=='preflight':self.run_preflight()
            if self.state['stage']=='meta_search':self.search_meta()
            if self.state['stage']=='transfer':self.run_transfer()
        except BudgetStop as ex:
            print('Resumable soft budget stop:',str(ex),flush=True)
        finally:
            self.checkpoint()
            report=self.report()
            atomic_write(self.out/'summary.json',report)
            print(f"V2.3 stage={report['stage']} trials={report['actual_neural_training_trials']} "
                  f"updates={report['neural_training_updates']}",flush=True)
        return report


def main(source,out,cfg=None,device=None):
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg=cfg or config(device)
    return Lab(source,out,cfg,device).run()
