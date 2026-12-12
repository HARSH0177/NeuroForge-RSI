# Negative-results postmortem

The project exercised the mechanisms needed for a test of recursive optimizer discovery. It represented optimizer rules and editors as bounded programs, executed edits, and recorded lineage and neural evaluations. The tests of repeatable improvement in search capability did not clear their controls.

## Development promotion did not predict transfer

Early Phase 4 studies tracked edits and froze successor versions for evaluation. The editable arm lost more pairs than it won in Phase 4C and Phase 4D. Structural repair in Phase 4E produced mostly ties. V2.1 also failed its exploratory proxy gate. These outcomes motivated full training horizons and direct evaluation. [Experiment chronology](results.md)

V2.3b removed self-only code from the search signature, required evidence that the edit affected proposals, and evaluated gains against the parent and controls on development. Its adaptive selection nevertheless trailed fixed and randomized search in the sealed rule audit. Development promotion established a narrow result about that gate and sample. [Gate implementation](../src/V2_5C_GPU_Results/v23b_engine.py), [sealed audit](../results/archive/V2_3b_GPU_Results/summary.json)

V2.4 then compared fresh-start trajectories. Adaptive and fixed tied all three times. The successor assay's only positive trained-minus-ancestor difference was approximately +0.000178 Q, with one accepted child in each arm in that replicate. The other two replications had zero accepted children in both arms. The reported equal inner slots did not match outer-search and rejection costs. Three trajectories are too few for a robust estimate. [V2.4 aggregate](../results/archive/V2_4_GPU_Results/aggregate.json)

## Task sensitivity and conventional tuning mattered

V2.5A found endpoint saturation on delayed XOR, where final accuracy was uninformative among the trained controls even when loss-based scores differed. Combined-stress recall distinguished the tested rates and rules on calibration blocks. That made it a candidate benchmark for subsequent independent blocks. [Calibration records](../results/archive/V2_5A_GPU_Results/records.json)

In V2.5B the ungated Gen 2 lineage produced a different proposal trace and found a better rate than the fixed editor on one fresh block. Its rule matched Lion 0.030 while the tuned Lion 0.024 control scored higher. This is consistent with bounded search finding a useful learning rate. The synthetic fixture demonstrates the edit mechanism, and the GPU transfer record measures a single-block consequence. [Behavioral fixture](../results/archive/V2_5B_GPU_Results/behavior_report.json), [GPU transfer](../results/archive/V2_5B_GPU_Results/summary.json)

V2.5C froze that editor, selected comparators on development and recovered six holdout cells per arm per proposal seed. Gen 2 lost two of three comparisons. The two neural blocks were reused across proposal seeds, and the incomplete topology audit leaves graph generalization unresolved. The observed mean applies to this checkpoint and protocol. [Primary values](../results/v25c-primary.csv), [checkpoint](../results/archive/V2_5C_GPU_Results/summary.json)

## CPU synthesis validated the machinery

The CPU prototype executed reproducibly and its reference parity checks passed. Twenty development trials failed numerical checks. The selected generated program beat SGD on held-out data and trailed Lion and RMSprop99. The IR and numerical probes support a bounded behavior-distinction claim against the tested anchor programs. They do not establish novelty in the optimizer literature. [Results](../results/prototype_results.json), [reference oracle](../src/cpu/neuroforge_ps/references.py)

A follow-up experiment needs independent task families, matched end-to-end budget, a frozen comparator and a held-out successor capability assay. The [proposed evaluation](proposal.md) specifies the interfaces and controls. The [original research report](research-postmortem-and-proposal.pdf) records the broader historical analysis.
