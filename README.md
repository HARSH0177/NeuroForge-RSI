# NeuroForge-RSI

An experimental codebase for symbolic optimizer discovery and for testing whether an editor can improve its own search policy. The GPU studies used synthetic recurrent-memory tasks with a MaleCNS-derived graph. The CPU prototype synthesized update programs on small quadratic and logistic problems.

**The archived experiments do not establish repeatable recursive improvement.** V2.4's adaptive and fixed editors tied in all three fresh-start replications. In V2.5C, the frozen Gen 2 editor beat the development-selected tuned Lion baseline on one of three proposal seeds, with an average difference of **−0.16875 Q** across seeds. The primary endpoint is recoverable from the partial checkpoint.

## Research map and fly circuit

![End-to-end NeuroForge research map](figures/diagrams/research-program.svg)

Teal boxes show archived research. Dashed amber boxes show the proposed successor evaluation, which is in development. Follow the implementation in the [circuit-to-trial diagram](figures/diagrams/circuit-to-trial.svg), [editor lineage and holdout diagram](figures/diagrams/editor-to-holdout.svg), and [checkpoint-to-figure diagram](figures/diagrams/checkpoint-to-figure.svg).

![DNge104 seed neurons inside the fly brain and ventral nerve cord](figures/diagrams/MaleCNS-anatomical-atlas.png)

The anatomical figure shows the DNge104 pair used to select a 160-neuron neighborhood. The model uses its binary mask of 2,601 directed connections. [Wiring detail](figures/diagrams/MaleCNS-wiring-detail.png) · [Paired anatomy and wiring view](figures/diagrams/NeuroForge-MaleCNS-circuit.png) · [Three views of the broader CNS](figures/diagrams/MaleCNS-three-views.svg)

MaleCNS data are credited to FlyEM at HHMI Janelia, the University of Cambridge, the MRC Laboratory of Molecular Biology and Google Research. The anatomical figures project atlas surfaces and skeletons; the three-view figure traces gallery images. [Dataset and CC BY attribution](https://male-cns.janelia.org/download/) · [Original gallery](https://male-cns.janelia.org/media/) · [Archived model wiring](data/NeuroForge_RSI_TrackA_Phase3C_GPU_Results.zip)

## How it works

```mermaid
flowchart LR
  E["EditorIR search policy"] -->|"parent and mutation"| R["Canonical RuleIR program"]
  R -->|"update weights and optimizer state"| T["Masked recurrent network trial"]
  T -->|"development Q and rule hash"| A["Search archive"]
  A --> E
  A -->|"freeze selected rule and comparator"| H["Independent holdout blocks"]
```

Read the [implemented architecture](docs/architecture.md) for the code interfaces, scoring and trial data flow, and the [proposed evaluation](docs/proposal.md) for a future, cost-matched successor assay.

## Experimental record

![V2.4 fresh-start Q gains by replicate](figures/v24-primary.svg)

V2.4's adaptive, fixed and random arms had identical fresh-start Q gains per replicate. The [successor assay](figures/v24-successor.svg) showed a small difference in one of three replications. [V2.4 aggregate](results/archive/V2_4_GPU_Results/aggregate.json)

![V2.5A final conflict accuracy by recall profile](figures/v25a-recall.svg)

The V2.5A calibration found useful separation in the [combined-stress recall learning curves](figures/v25a-learning.svg). All trained optimizers reached 100% final conflict accuracy in every [delayed-XOR profile](figures/v25a-xor.svg). [V2.5A records](results/archive/V2_5A_GPU_Results/records.json)

![V2.5B fresh transfer Q by search policy](figures/v25b-transfer.svg)

The V2.5B Gen 2 lineage changed the search trace and selected a higher learning-rate Lion variant. It beat the fixed editor on one transfer block and trailed Lion at 0.024. [V2.5B lineage](results/archive/V2_5B_GPU_Results/behavior_report.json), [transfer results](results/archive/V2_5B_GPU_Results/summary.json)

![V2.5C frozen Gen 2 and tuned baseline holdout Q for three search seeds](figures/v25c-holdout.svg)

The three proposal seeds share two neural holdout blocks. Secondary and exploratory topology comparisons remained incomplete at the latest checkpoint. [Per-seed differences](results/v25c-primary.csv), [checkpoint and protocol](results/archive/V2_5C_GPU_Results/)

![CPU program synthesis held-out Q for synth_002 and reference optimizers](figures/cpu-synthesis.svg)

The best generated CPU program scored 0.5885 on fresh seeds versus 0.6727 for RMSprop and 0.6023 for Lion. CPU Q and GPU Q measure different objectives. [CPU result ledger](results/prototype_results.json)

See the [experiment evidence table](docs/results.md), [negative-results postmortem](docs/postmortem.md) and [machine-readable figure data](results/figures/).

## Reproduce the results

From the repository root, use Python 3.10+ to check the generated figures and PowerShell 7 to audit the archived digests and primary GPU comparisons.

```sh
python scripts/build_evidence.py --check
pwsh -File scripts/Verify-Results.ps1
```

The [reproduction guide](docs/reproduction.md) covers CPU dependencies and tests, figure regeneration, GPU notebook runs and checkpoint resume. [Source](src/) and [notebooks](notebooks/) are organized by experiment. [Artifact manifest](results/artifact-manifest.csv), [license](LICENSE), [citation](CITATION.cff)
