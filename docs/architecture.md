# Architecture

## Legacy system as described in the historical audit

The [RuleIR engine](../src/V2_5C_GPU_Results/v21_engine.py) validates and canonicalizes symbolic learning rules before execution. The [EditorIR interpreter](../src/V2_5C_GPU_Results/v23_engine.py) chooses archive parents and proposes rule edits. The [V2.5C driver](../src/V2_5C_GPU_Results/v25c_engine.py) applies the frozen search policies, selects comparators on development blocks and evaluates the chosen rules on separate holdout blocks. The diagram shows the main components across versions.

```mermaid
flowchart TB
    E["EditorIR policy"] --> S["Search-policy interpreter"]
    A["Candidate archive"] --> S
    S --> R["RuleIR candidate"]
    R --> O["Optimizer execution"]
    O --> N["MaleCNS-derived recurrent testbed"]
    T["Task and seed configuration"] --> N
    N --> Q["GPU evaluation and Q scoring"]
    Q --> A
    Q --> G["Promotion or frozen-control comparison"]
    Q --> C["Trial ledger and checkpoints"]
```

Promotion and controlled inheritance varied by experiment. V2.4 evaluated accepted editor changes under a promotion gate. V2.5B used deliberate ungated inheritance to test behavior changes. V2.5C compared a frozen inherited editor with fixed and conventionally tuned controls.

## Proposed causal evaluation design

This prospective design asks whether a change to an improver increases its ability to discover better rules on independent tasks. Calibration cases should include known beneficial changes, neutral changes and changes that help development scores alone. Budget, task split, endpoint and analysis should be fixed before opening the confirmation data.

```mermaid
flowchart TB
    I["Known interventions and candidate improvers"] --> P["Paired experiment scheduler"]
    B["Fixed evolution, random search and conventional tuning"] --> P
    D["Matched budgets and frozen development split"] --> P
    P --> F["Freeze selected rules and improvers"]
    F --> H["Independent evaluator"]
    U["Sealed tasks and seeds"] --> H
    H --> R["Paired effects and uncertainty"]
    H --> N["Separate successor-improver evaluation"]
```

The historical [CPU synthesis prototype](../src/cpu/) explored expression generation, canonicalization, numerical checks and CPU evaluation. The causal evaluation framework above remains a research proposal.
