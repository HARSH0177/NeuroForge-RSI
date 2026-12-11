"""NeuroForge-RSI V2.3b: causal EditorIR search, conservative promotion, protected audit.

Builds upon the exact V2.3 and V2.2b interpreter/neural evaluator sources.
This is an engineering experiment, not proof of beneficial RSI. External
validation gates and task splits remain immutable. All numerically viable RuleIR
candidates receive their complete prescribed neural-training horizon.
"""
from __future__ import annotations
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import v21_engine as v1
import v23_engine as old

VERSION = '2.3b.0'
GATE_MIN_MEAN_DELTA = 0.003
GATE_MAX_TASK_REGRESSION = 0.00001
GATE_REQUIRE_STATIC_CONTROL = True


def search_code(program):
    """Actual first-order search instructions; SELF_EDIT doesn't affect them.

    A change in this signature is necessary but NOT sufficient for changed
    search behavior. We also compare executed RuleIR proposal traces.
    """
    p=old.editor_validate(program)
    # The interpreter treats FILTER:none as a no-op; remove that redundancy.
    return tuple(row for row in p if row[0]!='SELF_EDIT' and row!=('FILTER','none'))


def search_signature(program):
    return v1.sha(v1.canonical_json(search_code(program)).encode())


def proposal_trace(assessment_case):
    """Actual sequential parent/proposal trace at matched RNG and task seed."""
    return tuple((e.get('parent'),e.get('child'),e.get('edit'),e.get('status'))
                 for e in assessment_case['events'])


def decision(child, parent, fixed, static):
    """Protected promotion gate. Equality never counts as improvement.

    Comparisons are paired on the same meta-development tasks. No transfer or
    audit score is used. This is a strict heuristic gate, not a statistical test.
    """
    parent_g=np.asarray(parent['gains'],dtype=float)
    child_g=np.asarray(child['gains'],dtype=float)
    if len(parent_g)!=len(child_g):raise ValueError('unpaired development cases')
    delta=child_g-parent_g
    traces=[proposal_trace(a)!=proposal_trace(b)
            for a,b in zip(child['cases'],parent['cases'])]
    meaningfully_changed=search_signature(child['editor_code'])!=search_signature(parent['editor_code'])
    controls_best=max(float(fixed['score']),float(static['score']))
    reasons=[]
    if not meaningfully_changed:reasons.append('search_signature_unchanged')
    if not any(traces):reasons.append('ruleir_proposal_trace_unchanged')
    if float(np.mean(delta)) <= GATE_MIN_MEAN_DELTA:reasons.append('parent_delta_below_threshold_or_tie')
    if float(np.min(delta)) < -GATE_MAX_TASK_REGRESSION:reasons.append('paired_task_regression')
    if GATE_REQUIRE_STATIC_CONTROL and child['score']<=controls_best+GATE_MIN_MEAN_DELTA:
        reasons.append('does_not_exceed_fixed_adaptive_control')
    return {
        'accepted':not reasons,'reasons':reasons,
        'child_mean_gain':float(child['score']),
        'parent_mean_gain':float(parent['score']),
        'paired_deltas':[float(x) for x in delta],
        'mean_delta':float(np.mean(delta)),
        'trace_diverged_by_task':traces,
        'search_signature_changed':meaningfully_changed,
        'control_best_mean_gain':controls_best,
        'threshold':GATE_MIN_MEAN_DELTA,
        'max_allowed_task_regression':GATE_MAX_TASK_REGRESSION,
        'required_to_beat_static_control':GATE_REQUIRE_STATIC_CONTROL,
    }


def propose_search_effect_editor(parent, seed, existing):
    """Run inherited SELF_EDIT instruction, then veto edits that affect only
    future self-edits. The veto belongs to the immutable outer controller.

    Every considered neighbor is counted, including skipped neutral and
    duplicate proposals. The editor's SELF_EDIT instruction constrains the
    neighbor generator, as in V2.3.
    """
    p=old.editor_validate(parent)
    mode=dict(p)['SELF_EDIT']
    neigh=old.editor_neighbors(p,mode)
    rng=random.Random(int(seed));rng.shuffle(neigh)
    parent_sig=search_signature(p)
    attempted=[]
    for label,new in neigh:
        h=old.editor_hash(new)
        if h in existing:
            attempted.append({'edit':label,'reason':'already_seen'})
            continue
        if search_signature(new)==parent_sig:
            attempted.append({'edit':label,'reason':'no_immediate_search_effect'})
            continue
        attempted.append({'edit':label,'reason':'proposed_for_evaluation'})
        return {'code':new,'edit':label,'parent_editor_hash':old.editor_hash(p),
                'result_editor_hash':h,'self_edit_mode':mode,
                'attempts':attempted,'proposal_options':len(neigh)}
    return {'code':None,'edit':None,'parent_editor_hash':old.editor_hash(p),
            'result_editor_hash':None,'self_edit_mode':mode,
            'attempts':attempted,'proposal_options':len(neigh),
            'rejected_reason':'search_affecting_neighborhood_exhausted'}


def config(device):
    if device.type=='cuda':
        # Disjoint from V2.3 task blocks and among the three V2.3b roles.
        return {'preset':'V2.3b T4 causal editor pilot','meta_rounds':3,
                'rule_steps':3,'horizon':600,'grid':100,'batch':64,'val_n':128,
                'soft_seconds':1200,
                'meta_dev_tasks':[
                    {'name':'dev_MaleCNS_Lion','graph':'MaleCNS','block':441,'start':'Lion_lr0.012'},
                    {'name':'dev_rewired0_AdamW','graph':'rewired_00','block':442,'start':'AdamW_lr0.012'}],
                'transfer_tasks':[
                    {'name':'fresh_MaleCNS_Lion024','graph':'MaleCNS','block':541,'start':'Lion_lr0.024','audit_block':641},
                    {'name':'fresh_rewired1_AdamW','graph':'rewired_01','block':542,'start':'AdamW_lr0.012','audit_block':642}]}
    return {'preset':'CPU engineering (not evidence for neural RSI)','meta_rounds':2,
            'rule_steps':2,'horizon':12,'grid':4,'batch':16,'val_n':32,
            'soft_seconds':550,
            'meta_dev_tasks':[
                {'name':'dev_MaleCNS_Lion','graph':'MaleCNS','block':441,'start':'Lion_lr0.012'},
                {'name':'dev_rewired0_AdamW','graph':'rewired_00','block':442,'start':'AdamW_lr0.012'}],
            'transfer_tasks':[
                {'name':'fresh_MaleCNS_Lion024','graph':'MaleCNS','block':541,'start':'Lion_lr0.024','audit_block':641},
                {'name':'fresh_rewired1_AdamW','graph':'rewired_01','block':542,'start':'AdamW_lr0.012','audit_block':642}]}


def validation_tests():
    """Synthetic positive controls of semantics/gates; never neural evidence."""
    root=old.editor_init()
    neutral=old.editor_validate((('PARENT','uniform'),('FAMILY','any'),('PICK','uniform'),('SELF_EDIT','search')))
    effective=old.editor_validate((('PARENT','best'),('FAMILY','any'),('PICK','uniform'),('SELF_EDIT','any')))
    assert search_signature(root)==search_signature(neutral)
    assert search_signature(root)!=search_signature(effective)
    def fixture(code,gains,events):
        return {'editor_code':code,'score':float(np.mean(gains)),'gains':gains,
                'cases':[{'events':[{'parent':'p','child':c,'edit':c,'status':'ok'} for c in ev]} for ev in events]}
    base=fixture(root,[.1,.1],[['a'],['a']])
    static=fixture(root,[.105,.105],[['a'],['a']])
    tied=fixture(neutral,[.1,.1],[['a'],['a']])
    assert not decision(tied,base,base,static)['accepted']
    improved=fixture(effective,[.13,.14],[['b'],['b']])
    assert decision(improved,base,base,static)['accepted']
    regressed=fixture(effective,[.08,.25],[['b'],['b']])
    assert not decision(regressed,base,base,static)['accepted']
    pick=propose_search_effect_editor(root,123,{old.editor_hash(root)})
    assert pick['code'] is not None
    assert search_signature(pick['code'])!=search_signature(root)
    restricted=old.editor_validate((('PARENT','uniform'),('FAMILY','any'),('PICK','uniform'),('SELF_EDIT','self')))
    exhausted=propose_search_effect_editor(restricted,123,())
    assert exhausted['code'] is None
    # Ensure an actual mutating child is distinct in both its code and search effect.
    assert pick['parent_editor_hash']!=pick['result_editor_hash']
    # Constructed two-step positive-control for causal promotion semantics.
    # Seeds are searched *with knowledge of the desired edits*; this validates
    # the bounded grammar/gate, never autonomous meta-learning ability.
    mid=old.editor_validate((('PARENT','best'),('FAMILY','any'),('PICK','uniform'),('SELF_EDIT','any')))
    end=old.editor_validate((('PARENT','best'),('FAMILY','learning_rate'),('PICK','uniform'),('SELF_EDIT','any')))
    reached=[]
    incumbent=root
    scores=[[.10,.10],[.14,.15],[.19,.20]]
    for depth,target in enumerate((mid,end)):
        found=None
        for seed in range(2000):
            candidate=propose_search_effect_editor(incumbent,seed,{old.editor_hash(incumbent)})
            if candidate['code'] is not None and old.editor_hash(candidate['code'])==old.editor_hash(target):
                found=(seed,candidate);break
        assert found is not None,'reachable two-generation fixture failed'
        a=fixture(incumbent,scores[depth],[['a'] if depth==0 else ['b']]*2)
        b=fixture(target,scores[depth+1],[['b'] if depth==0 else ['c']]*2)
        gate=decision(b,a,base,static)
        assert gate['accepted'],gate
        reached.append({'generation':depth+1,'seed_search_attempts':seed+1,
                        'from':old.editor_hash(incumbent),'to':old.editor_hash(target),
                        'promotion':gate['accepted']})
        incumbent=target
    return {'passed':True,'neutral_veto':True,'tie_rejection':True,
            'paired_regression_rejection':True,'positive_gate_fixture':True,
            'inherited_self_edit_mode_obeyed':True,'attempted_options':pick['proposal_options'],
            'guided_two_step_fixture':reached,
            'warning':'Constructed deterministic fixtures; not an empirical neural RSI result.'}


class Lab(old.Lab):
    def __init__(self,source,out,cfg,device):
        dev_blocks=[t['block'] for t in cfg['meta_dev_tasks']]
        transfer_blocks=[t['block'] for t in cfg['transfer_tasks']]
        audits=[t['audit_block'] for t in cfg['transfer_tasks']]
        combined=dev_blocks+transfer_blocks+audits
        if len(set(combined))!=len(combined):
            raise ValueError('Meta-development, transfer and sealed audit blocks must be disjoint')
        if any(t['audit_block']<=0 for t in cfg['transfer_tasks']):
            raise ValueError('invalid protected audit block')
        super().__init__(source,out,cfg,device)
        self.state.setdefault('promotion',{})
        self.state.setdefault('audit_results',{})
        self.state.setdefault('editor_proposal_attempts',[])
        # Persist this controller as an immutable-source artifact for external audit.
        (self.out/'v23b_engine.py').write_text(Path(__file__).read_text())
        self.checkpoint()

    def make_protocol(self):
        proto=super().make_protocol()
        proto.pop('signature',None)
        proto['phase']='V2.3b'
        proto['version']=VERSION
        proto['sources']['v23b_engine.py']=v1.sha(Path(__file__).read_bytes())
        proto['promotion_gate']={
            'min_mean_delta':GATE_MIN_MEAN_DELTA,
            'max_paired_task_regression':GATE_MAX_TASK_REGRESSION,
            'beats_static_control':GATE_REQUIRE_STATIC_CONTROL,
            'requires_distinct_search_signature':True,
            'requires_diverged_executed_ruleir_trace':True}
        proto['three_way_split']='meta_dev -> fresh-start transfer -> sealed fresh-seed rule audit'
        proto['audit_policy']='One frozen best-rule program per finalist x fresh task; no RuleIR search on audit block; audit never used to select editors.'
        proto['search_controls']='fixed, fixed adaptive, accepted self-edits, random-parent self-edits; rejected editors cannot become adaptive parents'
        proto['limitations']='All tasks remain variants of the synthetic memory task; small paired sample; regularized empirical acceptance not a confidence guarantee.'
        proto['signature']=v1.sha(v1.canonical_json(proto).encode())
        return proto

    def run_preflight(self):
        super().run_preflight()
        p=self.out/'preflight.json';pre=json.loads(p.read_text())
        if 'v23b_tests' not in pre:
            pre['v23b_tests']=validation_tests()
            old.atomic_write(p,pre)

    def run_fresh_editor(self,editor,task,phase,editor_name):
        result=super().run_fresh_editor(editor,task,phase,editor_name)
        # Retain the actual resulting optimizer program for the sealed audit.
        # Reconstruct from the full archive by replaying RuleIR mutation history:
        best_hash=result['best_rule_hash']
        # The baseline is always one candidate. Other candidates are located by
        # the deterministic candidate hash in the cached experiment ledger.
        # RuleIR programs themselves are not in the ledger, so derive by replay.
        p=old.editor_validate(editor)
        initial=copy.deepcopy(self.anchors[task['start']]);initial['name']=task['start']
        archive=[{'program':initial['program'],'hash':initial['hash'],
                  'q':result['initial_q'],'kind':'anchor','origin':'start'}]
        known={initial['hash']}
        for i in range(self.cfg['rule_steps']):
            rng=random.Random(481200+i*101+task['block']*503)
            parent=old.choose_parent(p,archive,rng)
            child,diag=old.choose_rule_edit(p,parent,archive,rng,known,self.device)
            if child is None:continue
            key=(child['hash'],task['graph'],task['block'])
            if key not in self.keys:
                raise RuntimeError('candidate replay failed to find cached neural evaluation')
            archive.append({'program':child['program'],'hash':child['hash'],
                            'q':self.keys[key]['long_q'],'kind':child['kind'],'origin':'generated'})
            known.add(child['hash'])
        winner=max(archive,key=lambda x:x['q'])
        if winner['hash']!=best_hash:raise RuntimeError('replay changed best neural candidate')
        result['best_rule_program']=winner['program']
        result['search_signature']=search_signature(p)
        result['executed_trace']=proposal_trace(result)
        return result

    def propose_editor(self,arm,gen):
        allc=self.meta_candidates()
        eligible=[c for c in allc if c['id']=='fixed' or
                  (c['arm']==arm and self.state['promotion'].get(c['id'],{}).get('accepted'))]
        if arm=='adaptive':
            parent=max(eligible,key=lambda c:(self.state['editor_results'].get(c['id'],{}).get('score',-1e9),c['id']))
        else:
            choices=[c for c in allc if c['id']=='fixed' or c['arm']==arm]
            parent=random.Random(81900+gen*409).choice(choices)
        prev={x['hash'] for x in allc}
        proposed=propose_search_effect_editor(parent['code'],seed=12971+gen*1529+(0 if arm=='adaptive' else 827),existing=prev)
        self.state['editor_proposal_attempts'].append({'arm':arm,'generation':gen,
            'parent':parent['id'],'attempts':proposed['attempts'],
            'proposal_options':proposed['proposal_options']})
        if proposed['code'] is None:
            return {'id':f'{arm[0].upper()}{gen:02d}','arm':arm,'generation':gen+1,
                    'code':parent['code'],'hash':parent['hash'],'parent':parent['id'],
                    'edit':'NO_PROPOSAL','unavailable':True,'self_edit_mode':proposed['self_edit_mode']}
        return {'id':f'{arm[0].upper()}{gen:02d}','arm':arm,'generation':gen+1,
                'code':proposed['code'],'hash':proposed['result_editor_hash'],
                'parent':parent['id'],'parent_hash':parent['hash'],
                'edit':proposed['edit'],'unavailable':False,
                'self_edit_mode':proposed['self_edit_mode'],
                'proposal_options':proposed['proposal_options']}

    def search_meta(self):
        for cid,code in (('fixed',old.editor_init()),('static_adaptive',old.editor_static_adaptive())):
            if cid not in self.state['editor_results']:
                self.state['editor_results'][cid]=self.assess_editor(code,'meta_dev',cid)
                self.checkpoint()
        fixed=self.state['editor_results']['fixed'];static=self.state['editor_results']['static_adaptive']
        for gen in range(self.cfg['meta_rounds']):
            for arm in ('adaptive','random'):
                cid=f'{arm[0].upper()}{gen:02d}'
                cand=next((x for x in self.state['editor_candidates'] if x['id']==cid),None)
                if cand is None:
                    cand=self.propose_editor(arm,gen)
                    self.state['editor_candidates'].append(cand)
                    self.checkpoint()
                if cid not in self.state['editor_results']:
                    # An exhausted neighborhood is not beneficial and does not
                    # trigger a duplicate editor assessment.
                    if cand.get('unavailable'):
                        parent=self.state['editor_results'][cand['parent']]
                        self.state['editor_results'][cid]=copy.deepcopy(parent)
                        self.state['promotion'][cid]={'accepted':False,'reasons':['no_search_affecting_candidate']}
                    else:
                        result=self.assess_editor(cand['code'],'meta_dev',cid)
                        parent=self.state['editor_results'][cand['parent']]
                        self.state['editor_results'][cid]=result
                        self.state['promotion'][cid]=decision(result,parent,fixed,static)
                    self.checkpoint()
                    gate=self.state['promotion'][cid]
                    print(f"Editor {cid} parent={cand['parent']} edit={cand['edit']} "
                          f"promotion={gate['accepted']} reasons={gate['reasons']}",flush=True)
        self.state['stage']='transfer';self.checkpoint()

    def run_transfer(self):
        if not self.state['finalists']:
            finalists={'fixed':'fixed','static_adaptive':'static_adaptive'}
            allc=self.meta_candidates()
            results=self.state['editor_results']
            for arm in ('adaptive','random'):
                eligible=[c for c in allc if c['id']=='fixed' or
                          (c['arm']==arm and self.state['promotion'].get(c['id'],{}).get('accepted',False))]
                winner=max(eligible,key=lambda c:(results[c['id']]['score'],c['id']))
                finalists[arm]=winner['id']
            self.state['finalists']=finalists
            self.checkpoint()
        lookup={c['id']:c for c in self.meta_candidates()}
        for role,cid in self.state['finalists'].items():
            if role not in self.state['transfer_results']:
                r=self.assess_editor(lookup[cid]['code'],'transfer',role)
                self.state['transfer_results'][role]=r
                self.checkpoint()
                print(f"TRANSFER {role} ({cid}): gain {r['score']:+.6f}",flush=True)
        self.state['stage']='audit';self.checkpoint()

    def run_audit(self):
        """Untouched fresh-block audit: assess FINAL frozen programs, no search."""
        for role,trans in self.state['transfer_results'].items():
            if role in self.state['audit_results']:continue
            rows=[]
            for t,case in zip(self.cfg['transfer_tasks'],trans['cases']):
                assert case['task']==t['name']
                assert t['audit_block'] not in [x['block'] for x in self.cfg['meta_dev_tasks']+self.cfg['transfer_tasks']]
                audit_task={**t,'name':'sealed_'+t['name'],'block':t['audit_block']}
                anchor=copy.deepcopy(self.anchors[t['start']]);anchor['name']=t['start']
                selected={'program':case['best_rule_program'],'hash':case['best_rule_hash'],
                          'name':f"sealed_{role}_selected"}
                base=self.evaluate_rule(anchor,audit_task,'audit_anchor')
                winner=self.evaluate_rule(selected,audit_task,'audit_selected')
                rows.append({'task':audit_task['name'],'block':audit_task['block'],
                             'baseline_rule_hash':anchor['hash'],
                             'selected_rule_hash':selected['hash'],
                             'baseline_q':base['long_q'],'selected_q':winner['long_q'],
                             'delta_q':winner['long_q']-base['long_q']})
            self.state['audit_results'][role]={'cases':rows,
                'mean_q_gain':float(np.mean([r['delta_q'] for r in rows]))}
            self.checkpoint()
        self.state['stage']='complete';self.checkpoint()

    def report(self):
        base=super().report()
        base['version']=VERSION
        base['promotions']=self.state['promotion']
        base['editor_proposal_attempts']=self.state['editor_proposal_attempts']
        base['sealed_program_audit']=self.state['audit_results']
        base['accepted_editors']=[k for k,v in self.state['promotion'].items() if v.get('accepted')]
        base['causal_editor_improvement_demonstrated_on_dev']=bool(base['accepted_editors'])
        base['screening']='Full 600-step CUDA horizon, no early selection; intermediate checkpoints observational only.'
        base['caveat']='Accepted development edits do NOT prove transfer improvement or multi-generation RSI. Sealed audit scores are for selected learning rules, not editor improvement rates.'
        return base

    def run(self):
        try:
            if self.state['stage']=='preflight':self.run_preflight()
            if self.state['stage']=='meta_search':self.search_meta()
            if self.state['stage']=='transfer':self.run_transfer()
            if self.state['stage']=='audit':self.run_audit()
        except old.BudgetStop as ex:
            print('RESUMABLE SOFT BUDGET STOP:',ex,flush=True)
        finally:
            self.checkpoint()
            result=self.report()
            old.atomic_write(self.out/'summary.json',result)
            print(f"V2.3b stage={result['stage']} trials={result['actual_neural_training_trials']} "
                  f"updates={result['neural_training_updates']} accepted={len(result['accepted_editors'])}",flush=True)
        return result


def main(source,out,cfg=None,device=None):
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg=cfg or config(device)
    return Lab(source,out,cfg,device).run()
