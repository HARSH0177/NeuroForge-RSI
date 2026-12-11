"""NeuroForge-RSI Phase 4: low-cost, constrained self-editing search positive control.

This is an engineering pilot, NOT a claim of novel or proven recursive self-improvement.
It searches for learning-rule parameters on synthetic quadratic optimization tasks.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json, time
import numpy as np
import pandas as pd

GLOBAL_SEED = 20261112
SEARCH_BUDGET = 8   # number of learning-rule candidates per task suite
OUTER_ROUNDS = 6
CHILDREN_PER_ROUND = 6
REPLICATES = 5
SUCCESSOR_TRIALS = 3
FUTURE_WEIGHT = 0.55

SEARCH_OPERATORS = ("uniform", "local", "coordinate", "blend", "mirror")
META_OPERATORS = ("swap_search", "rotate_search", "adjust_sigma", "adjust_explore", "rewrite_meta", "reweight_meta")

@dataclass(frozen=True)
class SearchProgram:
    """A small, inspectable search program, including the codebook for how it edits itself."""
    search_ops: tuple = ("local", "coordinate", "uniform")
    sigma: float = 0.19
    explore: float = 0.20
    meta_ops: tuple = ("swap_search", "adjust_sigma", "adjust_explore", "rewrite_meta")
    meta_weights: tuple = (1.0, 1.0, 1.0, 1.0)


def initial_program():
    return SearchProgram()


def assert_program(p):
    assert len(p.search_ops) >= 1 and all(o in SEARCH_OPERATORS for o in p.search_ops)
    assert len(p.meta_ops) >= 1 and all(o in META_OPERATORS for o in p.meta_ops)
    assert len(p.meta_ops) == len(p.meta_weights)
    assert all(float(w) > 0 for w in p.meta_weights)
    assert 0.015 <= p.sigma <= 0.55
    assert 0.0 <= p.explore <= 0.9


def make_suite(family, seed, n=6, d=10, steps=8):
    """Frozen, synthetic optimization problems; no user/fly/biology data."""
    rng = np.random.default_rng(seed)
    if family == "mild":
        eig_lo, eig_hi, noise_scale = 0.35, 5.0, 0.00
    elif family == "stiff":
        eig_lo, eig_hi, noise_scale = 0.10, 32.0, 0.00
    elif family == "noisy":
        eig_lo, eig_hi, noise_scale = 0.20, 12.0, 0.09
    elif family == "shifted":
        eig_lo, eig_hi, noise_scale = 0.08, 38.0, 0.04
    else:
        raise ValueError(f"unknown family: {family}")
    ev = np.exp(rng.uniform(np.log(eig_lo), np.log(eig_hi), (n,d)))
    target = rng.normal(0, 1, (n,d))
    noise = rng.normal(0, noise_scale, (steps,n,d))
    return (ev,target,noise)


def evaluate_learning_rule(theta, suite):
    """Score the learning rule by how well it solves unseen (from its perspective) quadratics."""
    theta = np.clip(np.asarray(theta, dtype=float), 0, 1)
    lr = 10 ** (-2.15 + 1.90 * theta[0])
    beta = 0.91 * theta[1]
    clip = 10 ** (-0.25 + 1.65 * theta[2])
    eig, target, noise = suite
    x = np.zeros_like(target)
    velocity = np.zeros_like(target)
    init_energy = np.maximum(np.sum(eig * target**2, axis=1), 1e-8)
    for n in noise:
        grad = eig * (x-target) + n
        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        grad = grad * np.minimum(1, clip / np.maximum(norms, 1e-9))
        velocity = beta * velocity + grad
        x = x - lr * velocity
        x = np.clip(x, -1e4, 1e4)
    final_energy = np.sum(eig * (x-target)**2, axis=1)
    relative = np.minimum(final_energy / init_energy, 1e8)
    return float(np.mean(1.0 / (1.0 + relative)))


def candidate_from_program(p, history, rng):
    if (not history) or rng.random() < p.explore:
        return rng.random(3)
    best = max(history, key=lambda t: t[1])[0]
    op = str(rng.choice(p.search_ops))
    if op == "uniform":
        v = rng.random(3)
    elif op == "local":
        v = best + rng.normal(0,p.sigma,3)
    elif op == "coordinate":
        v = best.copy()
        idx = int(rng.integers(0,3))
        v[idx] += rng.normal(0,p.sigma*2)
    elif op == "blend":
        other = history[int(rng.integers(0,len(history)))][0]
        v = .5*(best+other) + rng.normal(0,p.sigma/2,3)
    elif op == "mirror":
        other = history[int(rng.integers(0,len(history)))][0]
        v = best + rng.uniform(.1,.7)*(best-other) + rng.normal(0,p.sigma/3,3)
    else:
        raise ValueError(op)
    return np.clip(v, 0, 1)


def search_learning_rule(p, suite, seed, budget=SEARCH_BUDGET):
    assert_program(p)
    rng = np.random.default_rng(seed)
    history = []
    for i in range(budget):
        theta = candidate_from_program(p,history,rng)
        score = evaluate_learning_rule(theta,suite)
        history.append((theta,score))
    return max(s for _,s in history)


def score_program(p, suites, seed_base, budget=SEARCH_BUDGET):
    # Independent proposal streams by suite, identical seed_base for fair matched comparisons.
    return float(np.mean([search_learning_rule(p,s,seed_base+37*i,budget)
                          for i,s in enumerate(suites)]))


def edit_program(p, rng, allow_recursive_edits):
    """Each program's own meta_ops and meta_weights choose how its successor is generated."""
    assert_program(p)
    weights = np.asarray(p.meta_weights, dtype=float)
    weights /= weights.sum()
    op = str(rng.choice(p.meta_ops,p=weights))
    ops = list(p.search_ops)
    new = p
    if op == 'swap_search':
        ops[int(rng.integers(0,len(ops)))] = str(rng.choice(SEARCH_OPERATORS))
        new = replace(p,search_ops=tuple(ops))
    elif op == 'rotate_search':
        if len(ops) > 1 and rng.random()<.5:
            ops.pop(int(rng.integers(0,len(ops))))
        elif len(ops) < 5:
            ops.append(str(rng.choice(SEARCH_OPERATORS)))
        else:
            ops[int(rng.integers(0,len(ops)))] = str(rng.choice(SEARCH_OPERATORS))
        new = replace(p,search_ops=tuple(ops))
    elif op == 'adjust_sigma':
        new = replace(p,sigma=float(np.clip(p.sigma*np.exp(rng.normal(0,.35)),.015,.55)))
    elif op == 'adjust_explore':
        new = replace(p,explore=float(np.clip(p.explore+rng.normal(0,.13),0,.9)))
    elif op in ('rewrite_meta','reweight_meta'):
        if not allow_recursive_edits:
            # Fixed-meta baseline is not allowed to rewrite the rule that generates successor programs.
            # Spend its proposal on an ordinary search-policy edit instead.
            ops[int(rng.integers(0,len(ops)))] = str(rng.choice(SEARCH_OPERATORS))
            new = replace(p,search_ops=tuple(ops))
        elif op == 'rewrite_meta':
            meta_ops = list(p.meta_ops)
            meta_ops[int(rng.integers(0,len(meta_ops)))] = str(rng.choice(META_OPERATORS))
            new = replace(p,meta_ops=tuple(meta_ops))
        else:
            meta_weights = np.asarray(p.meta_weights).copy()
            idx = int(rng.integers(0,len(meta_weights)))
            meta_weights[idx] = np.clip(meta_weights[idx]*np.exp(rng.normal(0,.65)),.05,12)
            new = replace(p,meta_weights=tuple(float(w) for w in meta_weights))
    assert_program(new)
    return new,op


def score_meta_program(p, suites, seed_base, allow_recursive_edits, budget=SEARCH_BUDGET):
    """Development-only objective that explicitly measures one-step future discovery skill.

    The future score is from successor programs proposed BY p's current meta-policy,
    not from an external fixed searcher. This gives meta-policy edits a meaningful
    acceptance signal. Held-out suites are never used in this routine during training.
    """
    direct = score_program(p, suites, seed_base, budget)
    rng = np.random.default_rng(seed_base+78487)
    successor_scores=[]
    for _ in range(SUCCESSOR_TRIALS):
        successor,_ = edit_program(p, rng, allow_recursive_edits)
        successor_scores.append(score_program(successor, suites, seed_base, budget))
    best_successor = max(successor_scores)
    objective = (1-FUTURE_WEIGHT)*direct + FUTURE_WEIGHT*best_successor
    return float(objective),float(direct),float(best_successor)

def program_signature(p):
    return json.dumps(asdict(p),sort_keys=True)


def train_meta_optimizer(mode, train_suites, seed, outer_rounds=OUTER_ROUNDS,
                         children_per_round=CHILDREN_PER_ROUND):
    """Identical candidate and successor budgets; never consumes final test suites."""
    assert mode in ('fixed_meta','editable_meta')
    allow_recursive=(mode=='editable_meta')
    rng = np.random.default_rng(seed)
    current = initial_program()
    current_score, direct, successor = score_meta_program(current,train_suites,
                                                          seed_base=991,allow_recursive_edits=allow_recursive)
    history = [{'round':0,'mode':mode,'seed':seed,'development_score':current_score,
                'direct_score':direct,'future_score':successor,
                'accepted':True,'accepted_meta_policy_edit':False,
                'edit_op':'initial','program':asdict(current)}]
    versions = [current]
    for generation in range(1,outer_rounds+1):
        children = []
        for j in range(children_per_round):
            candidate, edit_op = edit_program(current,rng,allow_recursive)
            objective, raw, future = score_meta_program(candidate,train_suites,seed_base=991,
                                                         allow_recursive_edits=allow_recursive)
            children.append((objective,j,candidate,edit_op,raw,future))
        score,j,best,op,raw,future = max(children,key=lambda t:(t[0],-t[1]))
        accepted = score > current_score + 1e-8
        accepted_meta = False
        if accepted:
            accepted_meta=(best.meta_ops!=current.meta_ops or best.meta_weights!=current.meta_weights)
            current,current_score,direct,successor = best,score,raw,future
        versions.append(current)
        history.append({'round':generation,'mode':mode,'seed':seed,
                        'development_score':current_score,'direct_score':direct,'future_score':successor,
                        'accepted':accepted,'accepted_meta_policy_edit':accepted_meta,
                        'edit_op':op,'program':asdict(current)})
    return history,versions


def future_successor_gain(p, suites, seed, allow_recursive_edits, n_children=4):
    """Frozen-version test: can this version propose a better successor on NEW tasks?

    The tests' scores are NEVER fed into train_meta_optimizer.
    """
    rng = np.random.default_rng(seed)
    baseline = score_program(p,suites,seed_base=seed+10000)
    gains = []
    for _ in range(n_children):
        child,op = edit_program(p,rng,allow_recursive_edits)
        child_score = score_program(child,suites,seed_base=seed+10000)
        gains.append(child_score-baseline)
    return float(max(0,max(gains)))


def run_experiment(seed=GLOBAL_SEED, repeats=REPLICATES):
    started = time.perf_counter()
    train_suites=[make_suite(f,seed+100+i) for i,f in enumerate(('mild','stiff','noisy'))]
    heldout_suites=[make_suite(f,seed+10000+i) for i,f in enumerate(('mild','stiff','shifted'))]
    all_history=[]; test_rows=[]; versions_by_run={}
    for replicate in range(repeats):
        for mode in ('fixed_meta','editable_meta'):
            rep_seed=seed+replicate*1009
            hist,versions = train_meta_optimizer(mode,train_suites,seed=rep_seed)
            all_history.extend(hist)
            versions_by_run[(mode,replicate)] = versions
            # Only now access held-out tasks. These values never enter candidate selection.
            for v_idx,p in enumerate(versions):
                for probe in range(2):
                    test_seed = seed+70000+replicate*1000+probe*101
                    test_rows.append({
                       'mode':mode,'replicate':replicate,'version':v_idx,'probe':probe,
                       'heldout_discovery_score':score_program(p,heldout_suites,test_seed),
                       'future_successor_gain':future_successor_gain(
                           p,heldout_suites,test_seed, mode=='editable_meta'),
                       'meta_policy':str(p.meta_ops), 'meta_weights':str(p.meta_weights)
                    })
    dev_rows=[]
    for h in all_history:
        d={k:v for k,v in h.items() if k!='program'}
        d['program_json']=json.dumps(h['program'],sort_keys=True)
        dev_rows.append(d)
    return pd.DataFrame(dev_rows),pd.DataFrame(test_rows),versions_by_run,time.perf_counter()-started


def mechanical_self_edit_test():
    """Deterministic test that a program can modify its own successor-generation policy."""
    p=initial_program()
    assert_program(p)
    meta_ops=list(p.meta_ops)
    meta_ops[-1]='reweight_meta'
    revised=replace(p,meta_ops=tuple(meta_ops),meta_weights=(1.0,2.0,1.0,4.0))
    assert_program(revised)
    assert revised.meta_ops != p.meta_ops and revised.meta_weights != p.meta_weights
    rng = np.random.default_rng(93)
    seen_changes=False
    cur=revised
    for _ in range(80):
        new,operator = edit_program(cur,rng,allow_recursive_edits=True)
        if new.meta_ops != cur.meta_ops or new.meta_weights != cur.meta_weights:
            seen_changes=True
            break
    assert seen_changes, 'Self-editing route failed to produce a meta-policy change'
    no_rewrite,_=edit_program(p,np.random.default_rng(2),allow_recursive_edits=False)
    assert no_rewrite.meta_ops==p.meta_ops and no_rewrite.meta_weights==p.meta_weights
    return True


def export_reports(output_dir, dev_df, test_df, versions, duration):
    root=Path(output_dir)
    root.mkdir(parents=True,exist_ok=True)
    dev_df.to_csv(root/'development_trajectories.csv',index=False)
    test_df.to_csv(root/'frozen_version_heldout_tests.csv',index=False)
    snapshot_dir = root/'versioned_programs'
    snapshot_dir.mkdir(exist_ok=True)
    for (mode,rep),programs in versions.items():
        for v,p in enumerate(programs):
            with open(snapshot_dir/f'{mode}_rep{rep:02d}_v{v:02d}.json','w') as f:
                json.dump(asdict(p),f,indent=2)
    run_info = {
       'title':'Phase 4 self-editing search mechanism positive control',
       'protocol': 'Synthetic quadratic learning-rule search; fixed meta editing versus editable meta editing',
       'seed':GLOBAL_SEED,'search_budget':SEARCH_BUDGET,'rounds':OUTER_ROUNDS,
       'children_per_round':CHILDREN_PER_ROUND,'replicates':REPLICATES,
       'successor_trials':SUCCESSOR_TRIALS,'future_weight':FUTURE_WEIGHT,
       'runtime_seconds':round(duration,3),
       'warning':'This pilot DOES NOT establish general RSI, statistical significance, or an advantage of biological wiring.',
       'holdout_protocol':'Test suites created from separate seeds; no heldout tests used for acceptance.',
    }
    (root/'experiment_metadata.json').write_text(json.dumps(run_info,indent=2))
    return root