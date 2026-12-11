"""NeuroForge-RSI V2.4: pre-registered small replication/recursive-ignition pilot.

Uses byte-identical V2.3b EditorIR + RuleIR and an independently defined
second task family. All editor proposals, promotion gates, objective and task
seeds are bounded and immutable. No autonomous open-ended RSI claim.
"""
from __future__ import annotations
import copy,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
import v21_engine as v1
import v23_engine as old
import v23b_engine as prev
import v24_eval as ev

VERSION='2.4.0'
SOURCE_FILES=('v21_engine.py','v22_engine.py','v22b_engine.py','v23_engine.py','v23b_engine.py','v24_eval.py','v24_engine.py')

def config(device,replicate=0,soft_seconds=1000):
    if replicate<0 or replicate>=10:raise ValueError('replicate out of predeclared range')
    gpu=device.type=='cuda'
    base=801+replicate*100
    task=lambda name,graph,offs,start,family: dict(name=f'r{replicate}_{name}',graph=graph,block=base+offs,start=start,family=family)
    a='Lion_lr0.024';b='AdamW_lr0.012'
    c={ 'preset':'V2.4 T4 replication pilot' if gpu else 'V2.4 CPU engineering ONLY',
        'replicate':replicate,'meta_seed':40012+replicate*2831,
        'meta_rounds':3 if gpu else 2,'rule_steps':3 if gpu else 2,
        'successor_rounds':2 if gpu else 1,
        'horizon':600 if gpu else 12,'grid':100 if gpu else 4,
        'batch':64 if gpu else 16,'val_n':128 if gpu else 32,
        'soft_seconds':int(soft_seconds),
        'meta_dev_tasks':[task('dev_recall_male','MaleCNS',1,b,'recall'),
                          task('dev_xor_rewired0','rewired_00',2,a,'xor')],
        'transfer_tasks':[dict(**task('fresh_xor_male','MaleCNS',11,a,'xor'),audit_block=base+41),
                          dict(**task('fresh_recall_rewired1','rewired_01',12,b,'recall'),audit_block=base+42)],
        'successor_dev_tasks':[task('successor_dev_recall_male','MaleCNS',21,a,'recall'),
                               task('successor_dev_xor_rewired2','rewired_02',22,b,'xor')],
        'successor_transfer_tasks':[task('successor_fresh_xor_rewired1','rewired_01',31,a,'xor'),
                                    task('successor_fresh_recall_male','MaleCNS',32,b,'recall')]
       }
    return c

def validate_config(cfg,device):
    assert cfg['horizon']%cfg['grid']==0
    keys=['meta_dev_tasks','transfer_tasks','successor_dev_tasks','successor_transfer_tasks']
    specs=sum((cfg[k] for k in keys),[])
    blocks=[t['block'] for t in specs]+[t['audit_block'] for t in cfg['transfer_tasks']]
    assert len(set(blocks))==len(blocks),'Task blocks must not overlap'
    assert len({t['name'] for t in specs})==len(specs)
    assert all(t['family'] in ev.FAMILIES for t in specs)
    assert all(t['graph'] in v1.MODES for t in specs)
    assert cfg['meta_rounds']>=1 and cfg['rule_steps']>=1 and cfg['successor_rounds']>=1
    if device.type=='cuda':assert cfg['horizon']==600 and cfg['grid']==100
    return cfg

class Lab(prev.Lab):
    def __init__(self,source,out,cfg,device):
        validate_config(cfg,device)
        super().__init__(source,out,cfg,device)
        self.state.setdefault('successor',{})
        for name in SOURCE_FILES:
            (self.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        self.checkpoint()

    def make_protocol(self):
        proto=super().make_protocol();proto.pop('signature',None)
        proto['version']=VERSION;proto['phase']='V2.4'
        proto['sources'].update({k:v1.sha(Path(__file__).with_name(k).read_bytes())
                                for k in ('v24_eval.py','v24_engine.py')})
        proto['four_way_split']='meta-development, fresh-start editor transfer, successor development, successor transfer. Sealed selected-rule audit follows all editor selection.'
        proto['task_families']={'recall':'Archived Phase3C selective recall',
                                'xor':'V2.4 two-cue delayed XOR; held-out seed/graph split'}
        proto['primary_endpoint']='Paired per-task difference in Q gain: adaptive self-edited finalist minus max(fixed original, fixed adaptive) on fresh tasks; no transfer used in selection.'
        proto['successor_endpoint']='Fresh-start improvement of an accepted successor editor over its own frozen parent, separately for ancestor and main-meta finalist; no successor-transfer score enters acceptance.'
        proto['unit_of_replication']='Entire independent meta-search run (one replicate), NOT candidates, evaluations or task checkpoints.'
        proto['compute_caveat']='Inner RuleIR proposal slots are matched per editor/task. Total outer search and cached physical compute are separately reported, not assumed equal.'
        proto['screening']='Full 600-update evaluation on CUDA unless numerical failure. No rank-based early stopping.'
        proto['interpretation']='Three meta-search seeds form only a pilot, not a significance-powered confirmatory result. Synthetic memory + XOR within one neural model; not AGI or open-ended RSI.'
        proto['signature']=v1.sha(v1.canonical_json(proto).encode())
        return proto

    def run_preflight(self):
        super().run_preflight()
        p=self.out/'preflight.json';x=json.loads(p.read_text())
        if 'v24_task_validation' not in x:
            x['v24_task_validation']=ev.validation_tests(self.device)
            old.atomic_write(p,x)

    def evaluate_rule(self,rule,task,phase):
        self.logical_neural_calls+=1
        key=(rule['hash'],task['graph'],task['block'])
        if key in self.keys:
            r=self.keys[key]
            if r.get('task_family')!=task['family']:raise RuntimeError('Task-family cache collision')
            return r
        self.time_check()
        tc={'long':self.cfg['horizon'],'short':min(200,self.cfg['horizon']),
            'grid':self.cfg['grid'],'batch':self.cfg['batch'],'val_n':self.cfg['val_n']}
        item={'name':rule.get('name','RuleIR'),'program':rule['program'],'hash':rule['hash']}
        r=ev.trial(item,task['graph'],task['block'],task['family'],self.graphs,self.ins,self.outs,tc,self.device)
        r['phase']=phase;r['task_name']=task['name']
        self.ledger.append(r);self.keys[key]=r;self.new_neural_evaluations+=1
        self.checkpoint()
        print(f"{phase}: {task['name']} {item['name']} Q={r['long_q']:+.4f} [{r['status']}]",flush=True)
        return r

    def propose_editor(self,arm,gen):
        allc=self.meta_candidates()
        eligible=[c for c in allc if c['id']=='fixed' or
                  (c['arm']==arm and self.state['promotion'].get(c['id'],{}).get('accepted'))]
        if arm=='adaptive':
            parent=max(eligible,key=lambda c:(self.state['editor_results'].get(c['id'],{}).get('score',-1e9),c['id']))
        else:
            choices=[c for c in allc if c['id']=='fixed' or c['arm']==arm]
            parent=random.Random(self.cfg['meta_seed']+gen*409).choice(choices)
        seen={x['hash'] for x in allc}
        res=prev.propose_search_effect_editor(parent['code'],
            seed=self.cfg['meta_seed']+gen*1529+(0 if arm=='adaptive' else 827),existing=seen)
        self.state['editor_proposal_attempts'].append({'arm':arm,'generation':gen,
            'parent':parent['id'],'attempts':res['attempts'],
            'proposal_options':res['proposal_options']})
        cid=f'{arm[0].upper()}{gen:02d}'
        if res['code'] is None:
            return {'id':cid,'arm':arm,'generation':gen+1,'code':parent['code'],
                    'hash':parent['hash'],'parent':parent['id'],'edit':'NO_PROPOSAL',
                    'unavailable':True,'self_edit_mode':res['self_edit_mode']}
        return {'id':cid,'arm':arm,'generation':gen+1,'code':res['code'],
                'hash':res['result_editor_hash'],'parent':parent['id'],
                'parent_hash':parent['hash'],'edit':res['edit'],'unavailable':False,
                'self_edit_mode':res['self_edit_mode'],'proposal_options':res['proposal_options']}

    def run_transfer(self):
        super().run_transfer()
        self.state['stage']='successor';self.checkpoint()

    def assess_on(self,editor,tasks,phase,name):
        code=old.editor_validate(editor)
        cases=[self.run_fresh_editor(code,t,phase,name) for t in tasks]
        gains=[c['gain_q'] for c in cases]
        return {'editor_code':code,'editor_hash':old.editor_hash(code),
                'score':float(np.mean(gains)),'gains':gains,'cases':cases,'case_count':len(cases)}

    def run_successor(self):
        """Fresh second-order test. Each frozen parent gets identical proposal budget.
        Descendant selection uses ONLY successor-dev tasks; successor-transfer is never
        fed to parent selection or promotion. Every proposed editor is versioned.
        """
        finals=self.state['finalists']
        lookup={x['id']:x for x in self.meta_candidates()}
        for role,root in (('ancestor','fixed'),('trained_evolver',finals['adaptive'])):
            state=self.state['successor'].setdefault(role,{'root_editor':root,'children':[],
                                                             'dev_results':{},'transfer_results':{}})
            root_code=lookup[root]['code']
            if 'root' not in state['dev_results']:
                state['dev_results']['root']=self.assess_on(root_code,self.cfg['successor_dev_tasks'],'successor_dev',role+'_root')
                self.checkpoint()
            # Same comparator for both successor arms, never selected by successor transfer.
            if 'static_adaptive' not in self.state['successor']:
                self.state['successor']['static_adaptive']=self.assess_on(
                    old.editor_static_adaptive(),self.cfg['successor_dev_tasks'],
                    'successor_dev','static_adaptive_successor_control')
                self.checkpoint()
            fixed=self.state['successor']['ancestor']['dev_results']['root'] if 'ancestor' in self.state['successor'] and 'root' in self.state['successor']['ancestor']['dev_results'] else self.assess_on(
                old.editor_init(),self.cfg['successor_dev_tasks'],'successor_dev','ancestor_root')
            static=self.state['successor']['static_adaptive']
            incumbent_key='root'
            for gen in range(self.cfg['successor_rounds']):
                cid=f'S{gen:02d}'
                item=next((x for x in state['children'] if x['id']==cid),None)
                if item is None:
                    parentcode=state['dev_results'][incumbent_key]['editor_code']
                    existing={old.editor_hash(root_code)}|{x['hash'] for x in state['children']}
                    res=prev.propose_search_effect_editor(parentcode,
                        seed=self.cfg['meta_seed']+9103+gen*1451+(0 if role=='ancestor' else 39217),existing=existing)
                    item={'id':cid,'parent_key':incumbent_key,'edit':res['edit'],
                          'code':res['code'],'hash':res['result_editor_hash'],
                          'attempts':res['attempts'],'proposal_options':res['proposal_options'],
                          'unavailable':res['code'] is None}
                    state['children'].append(item);self.checkpoint()
                incumbent_key=item['parent_key']
                if cid not in state['dev_results']:
                    if item['unavailable']:
                        state['dev_results'][cid]=copy.deepcopy(state['dev_results'][incumbent_key])
                        item['gate']={'accepted':False,'reasons':['no_eligible_edit']}
                    else:
                        child=self.assess_on(item['code'],self.cfg['successor_dev_tasks'],'successor_dev',role+'_'+cid)
                        parent=state['dev_results'][incumbent_key]
                        item['gate']=prev.decision(child,parent,fixed,static)
                        state['dev_results'][cid]=child
                    self.checkpoint()
                if item['gate']['accepted']:incumbent_key=cid
            state['accepted_child_ids']=[x['id'] for x in state['children'] if x['gate']['accepted']]
            best_key=incumbent_key
            state['final_child_key']=best_key
            for name,key in [('root','root'),('descendant',best_key)]:
                if name not in state['transfer_results']:
                    state['transfer_results'][name]=self.assess_on(
                        state['dev_results'][key]['editor_code'],self.cfg['successor_transfer_tasks'],
                        'successor_transfer',role+'_'+name)
                    self.checkpoint()
            delta=np.asarray(state['transfer_results']['descendant']['gains'])-np.asarray(state['transfer_results']['root']['gains'])
            state['paired_fresh_successor_deltas']=[float(x) for x in delta]
            state['mean_successor_transfer_delta']=float(np.mean(delta))
            self.checkpoint()
        self.state['stage']='audit';self.checkpoint()

    def report(self):
        base=super().report()
        base['version']=VERSION;base['replicate']=self.cfg['replicate']
        succ=self.state.get('successor',{})
        base['successor_ignition']={role:{
            'root_editor':s['root_editor'],
            'accepted_child_ids':s.get('accepted_child_ids',[]),
            'children':[{'id':x['id'],'parent_key':x['parent_key'],'edit':x['edit'],
                         'gate':x.get('gate')} for x in s['children']],
            'root_fresh_gain':s.get('transfer_results',{}).get('root',{}).get('score'),
            'descendant_fresh_gain':s.get('transfer_results',{}).get('descendant',{}).get('score'),
            'paired_deltas':s.get('paired_fresh_successor_deltas'),
            'mean_successor_transfer_delta':s.get('mean_successor_transfer_delta')}
            for role,s in succ.items() if role in ('ancestor','trained_evolver')}
        trans=self.state.get('transfer_results',{})
        if len(trans)==4:
            adaptive=float(trans['adaptive']['score']);fixed=max(float(trans['fixed']['score']),float(trans['static_adaptive']['score']))
            base['primary_transfer_delta_vs_stronger_fixed']=adaptive-fixed
            base['primary_paired_task_deltas_vs_stronger_fixed']=[float(x-max(f,a)) for x,f,a in zip(
                trans['adaptive']['gains'],trans['fixed']['gains'],trans['static_adaptive']['gains'])]
            base['fixed_baseline_comparison']='max of two fixed controls is a conservative, post-hoc per-replicate reference; does not imply equal total outer search budget.'
        base['protected_task_families']=list(ev.FAMILIES)
        base['caveat']='Per-replicate pilot, not proof of transferable beneficial RSI. Parent-child acceptance does not imply recursive acceleration. The independent unit is a complete meta-search replicate.'
        return base

    def run(self):
        try:
            if self.state['stage']=='preflight':self.run_preflight()
            if self.state['stage']=='meta_search':self.search_meta()
            if self.state['stage']=='transfer':self.run_transfer()
            if self.state['stage']=='successor':self.run_successor()
            if self.state['stage']=='audit':self.run_audit()
        except old.BudgetStop as ex:
            print('RESUMABLE SESSION CAP:',str(ex),flush=True)
        finally:
            self.checkpoint();res=self.report()
            old.atomic_write(self.out/'summary.json',res)
            print('V2.4',self.cfg['replicate'],'stage',res['stage'],
                  'trials',res['actual_neural_training_trials'],flush=True)
        return res

def main(source,out,cfg=None,device=None):
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg=cfg or config(device)
    return Lab(source,out,cfg,device).run()
