"""CPU-only proof of mechanism. Development first, then unopened holdout once."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from .benchmark import score_on_block
from .generate import generate_unique,seed_programs
from .ir import Program,probe_behavior
from .references import numerical_parity_tests

DEV_BLOCK=(1101,1102)
HOLDOUT_BLOCK=(2201,2202)

def run(seed=20261128,count=24,steps=80):
    assert numerical_parity_tests()==180
    anchors=seed_programs()
    candidates,attempts=generate_unique(seed=seed,count=count)
    # Holdout is not accessed here; all decisions use development scores only.
    records=[]
    for label,prog in [(label,p) for label,p in anchors.items()]+[(f'synth_{i:03d}',p) for i,p in enumerate(candidates)]:
        dev,details=score_on_block(prog,DEV_BLOCK,steps=steps)
        records.append({'label':label,'sha256':prog.digest(),'program':prog.data(),
                        'dev_q':dev if np.isfinite(dev) else None,
                        'dev_trials':details,'is_generated':label.startswith('synth_')})
    ranked=sorted(records,key=lambda item:(item['dev_q'] if item['dev_q'] is not None else -1e99),reverse=True)
    best=ranked[0]
    best_generated=max((row for row in ranked if row['is_generated']),key=lambda row:(row['dev_q'] if row['dev_q'] is not None else -1e99))
    # Heldout blocks are opened ONLY after the winner is frozen.
    holdout={}
    for row in (best,best_generated):
        if row['sha256'] not in holdout:
            holdout[row['sha256']]=score_on_block(Program.from_data(row['program']),HOLDOUT_BLOCK,steps=steps)[0]
    # Include a known SGD and Lion holdout reference to catch gross bugs, not proof of superiority.
    for name in ('sgd','lion'):
        prog=anchors[name]
        if prog.digest() not in holdout:holdout[prog.digest()]=score_on_block(prog,HOLDOUT_BLOCK,steps=steps)[0]
    for record in records:
        if record['sha256'] in holdout:
            q=holdout[record['sha256']]
            record['holdout_q']=float(q) if np.isfinite(q) else None
    result={
        'project':'NeuroForge CPU program-synthesis mechanism test',
        'version':'0.1.0',
        'interpretation':'Engineering validation only; not a recursive self-improvement result',
        'seed':seed,'generated_count':len(candidates),'proposal_attempts':attempts,
        'development_seeds':DEV_BLOCK,'holdout_seeds':HOLDOUT_BLOCK,
        'training_steps_per_task':steps,'learning_rate_fixed':.035,
        'reference_parity_checks':180,
        'total_development_neural_trials':len(records)*4,
        'tested_reference_rule_count':len(anchors),
        'novelty_caveat':'Novel IR structure and deterministic numerical behavior vs anchors, not novelty in optimizer literature',
        'best_dev':{'label':best['label'],'sha256':best['sha256'],'q':best['dev_q']},
        'best_generated_dev':{'label':best_generated['label'],'sha256':best_generated['sha256'],'q':best_generated['dev_q']},
        'holdout_q_by_program_hash':{k:(float(v) if np.isfinite(v) else None) for k,v in holdout.items()},
        'records':records,
    }
    return result

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('prototype_results.json'))
    parser.add_argument('--candidates',type=int,default=24)
    parser.add_argument('--seed',type=int,default=20261128)
    parser.add_argument('--steps',type=int,default=80)
    args=parser.parse_args(argv)
    if not 1<=args.candidates<=100:parser.error('Require 1..100 candidates')
    result=run(args.seed,args.candidates,args.steps)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Numerical reference parity checks:',result['reference_parity_checks'])
    print('Generated numerically-distinct programs:',result['generated_count'])
    print('Development trials:',result['total_development_neural_trials'])
    print('Best development:',result['best_dev'])
    print('Best generated development:',result['best_generated_dev'])
    print('Holdout evaluated after dev selection:',result['holdout_q_by_program_hash'])
    print('Wrote:',args.out)

if __name__=='__main__':main()
