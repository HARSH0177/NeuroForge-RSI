# Implemented architecture

The legacy system searches a bounded language of optimizer updates on synthetic recurrent-memory tasks. It uses a MaleCNS-derived connectivity mask as an experimental substrate. The task, training process, readout and scoring are engineered. The graph input and credited upstream dataset are documented in the [reproduction guide](reproduction.md#data-and-release-scope).

## Interfaces and data flow

```mermaid
flowchart LR
  Z["Phase 3C ZIP"] -->|"masks and I/O indices"| G["v21.load_graphs"]
  G -->|"mask, input and output indices"| M["v21.Graph"]
  C["Protocol and block ID"] -->|"init/train/val/OOD seeds"| T["v25a_tasks.batch"]
  T -->|"inputs, targets, read indices, conflict mask"| M
  E["EditorIR and archive"] --> P["choose_parent / choose_rule_edit"]
  P -->|"candidate code and trace"| V["RuleIR canonical / digest"]
  V -->|"bounded SSA and outputs"| R["Rule.step"]
  M -->|"w and clipped gradient"| R
  R -->|"new w, m, v"| M
  M -->|"conflict loss by evaluation step"| Q["v21.score"]
  Q -->|"Q and trial record"| L["Record cache and checkpoint"]
  L -->|"development Q only"| E
  L -->|"frozen-rule holdout Q"| H["Primary comparison"]
```

| Boundary | Contract and authoritative implementation |
| --- | --- |
| RuleIR | A program is a straight-line single-assignment instruction sequence and three output references for the update and next two state tensors. Inputs are weight, gradient, two state tensors, step and fixed scalar constants. Validation bounds the instruction count at 24 and checks operation arity and use-before-definition. Canonicalization removes dead instructions and renumbers registers before hashing. Syntactic identity is weaker than algebraic equivalence. [Engine](../src/V2_5C_GPU_Results/v21_engine.py) |
| Update execution | `Rule.step(w, g, m, v, t)` executes under `torch.no_grad()` and returns `(w + Δw, m_next, v_next)`. It checks state shape, dtype and device, finiteness, intermediate and resulting magnitudes, and an absolute update bound of 1. [Interpreter and reference rules](../src/V2_5C_GPU_Results/v21_engine.py) |
| Neural trial | `trial(program, profile, block, graphs, ins, outs, cfg, device)` initializes the masked recurrent network and zero optimizer state, trains with a delay curriculum and clips gradients at norm 1. V2.5B/C use 600 updates and evaluate every 100. Validation and out-of-distribution evaluation use distinct delay ranges and seeds. Records include canonical program, rule hash, graph, block, profile, status, update counts, evaluation curve, OOD metrics and elapsed training time. [Trial](../src/V2_5C_GPU_Results/v25b_engine.py), [task generator](../src/V2_5C_GPU_Results/v25a_tasks.py) |
| Neural score | For post-initialization validation checkpoints, Q equals 1 minus the mean conflict cross-entropy clipped above at 4 ln(2), divided by ln(2). The step-zero evaluation and the reported OOD accuracy are outside this mean. Failed trials receive −3 in V2.5B. Final accuracy can saturate even when loss-based Q differs. [Score](../src/V2_5C_GPU_Results/v21_engine.py), [trial score and failure handling](../src/V2_5C_GPU_Results/v25b_engine.py) |
| EditorIR | `choose_parent(program, archive, rng)` selects a parent. `choose_rule_edit(editor, parent, archive, rng, known, device)` applies policy over RuleIR edits and screens known or invalid proposals. `editor_self_edit` modifies bounded editor code. Rule programs and their search policy have separate hashes. V2.3b also computes a search signature from search-affecting code and checks enacted proposal traces. [Interpreter](../src/V2_5C_GPU_Results/v23_engine.py), [causal gate](../src/V2_5C_GPU_Results/v23b_engine.py) |
| Protocol and cache | V2.5C keys reusable trials by canonical rule digest, family, profile, graph and block. The protocol records the graph checksum, source digests, editor portfolio, tuning grid and fixed partitions. Checkpoint load checks compatibility and trial records before resume. Logical search can share a cached physical training run. [Driver](../src/V2_5C_GPU_Results/v25c_engine.py), [protocol](../results/archive/V2_5C_GPU_Results/protocol.json) |

## Where inheritance and selection happen

V2.3b required a search-affecting edit and paired development gains against the parent and controls before promotion. Its synthetic gate fixtures test semantics. V2.4 extended this direction with fresh-start editor comparisons and a separate successor-editor assay. It did not equalize outer-search, caching and rejected-edit costs. [V2.3b gate](../src/V2_5C_GPU_Results/v23b_engine.py), [V2.4 aggregate](../results/archive/V2_4_GPU_Results/aggregate.json), [V2.4 implementation](../notebooks/NeuroForge_RSI_V2_4_Resume_Fixed_v2_GPU.ipynb)

V2.5B generated a two-edit lineage through `PARENT:uniform→best` and `ADD_FILTER:rare_family`. Its behavioral fixture used synthetic archive scores to inspect proposal changes. Neural development scores selected rules within each fixed policy. The fresh transfer block scored those selections without feeding back into proposals. The search archive records editor and rule identities and events. [Lineage and fixture](../results/archive/V2_5B_GPU_Results/behavior_report.json), [search ledger](../results/archive/V2_5B_GPU_Results/searches.json)

V2.5C froze the V2.5B Gen 2 editor and conventional grid. Two development blocks (3201 and 3202) across three recall profiles ranked rules. Each editor received two proposals per search seed. The strongest eligible control was selected on development per search seed before scoring on blocks 4201 and 4202. The primary contrast is the equal-weight average of six paired profile/block cells per arm. Three proposal seeds share those neural blocks. [Configuration and endpoints](../results/archive/V2_5C_GPU_Results/protocol.json), [development selections](../results/archive/V2_5C_GPU_Results/searches.json)

## CPU synthesis branch

```mermaid
flowchart LR
  A["generate_unique(seed, count)"] -->|"canonical AST Program and digest"| B["score_on_block"]
  P["Reference programs and oracle parity"] --> B
  T["make_task(family, seed)"] -->|"quadratic or logistic task"| B
  B -->|"value_grad and one_step"| C["Development Q by program"]
  C -->|"best generated hash and named references"| H["Fresh-seed evaluation"]
  H -->|"holdout Q by program hash"| J["prototype_results.json"]
```

The NumPy prototype represents a rule as expression trees for next momentum, next second state and a direction. The evaluator applies the learning rate at the outer step. Canonicalization and a numerical probe filter duplicate behavior within the tested fixtures. Reference parity tests compare the interpreter to independent numerical implementations. `demo.run` selects the generated candidate on development seeds 1101/1102 and evaluates it and three reference rules on 2201/2202. The task and score differ from the GPU experiments. [IR](../src/cpu/neuroforge_ps/ir.py), [generator](../src/cpu/neuroforge_ps/generate.py), [benchmark](../src/cpu/neuroforge_ps/benchmark.py), [driver](../src/cpu/neuroforge_ps/demo.py)

## Proposed evaluation

The [proposed architecture](proposal.md) defines a future second-order capability test and its evidence requirements.
