# Proposed second-order evaluation

This design is prospective. It extends the legacy distinction between changing an editor's behavior, discovering a better rule, and improving the ability to discover better rules. The design addresses V2.4's cost mismatch and V2.5C's limited task and seed coverage. [V2.4 budget caveat](../results/archive/V2_4_GPU_Results/aggregate.json), [V2.5C protocol](../results/archive/V2_5C_GPU_Results/protocol.json)

```mermaid
flowchart TB
  S["Versioned split, metric and budget manifest"] --> D["Paired development scheduler"]
  P["Incumbent, candidate and control improvers"] --> D
  D -->|"proposals, cost ledger, selected hashes"| F["Freeze candidate and comparator per replicate"]
  F --> H["Independent confirmation runner"]
  T["Sealed task families and blocks"] --> H
  H -->|"paired result ledger"| A["Capability effect and uncertainty"]
  F -->|"frozen improvers"| G["Successor-generation assay"]
  U["Distinct successor task partitions"] --> G
  G -->|"paired next-generation capability deltas"| A
```

| Proposed interface | Inputs, outputs and invariants |
| --- | --- |
| Protocol manifest | Content-addressed benchmark code and task partitions, score direction, failure penalties, budget units, primary comparator, smallest relevant effect and analysis plan. Freeze before confirmation. Keep held-out seeds and task instances inaccessible to the proposer and development runner. |
| Improver | Takes the same parent rule library, development observations, seed and budget as each paired control. Emits candidate edits, valid rule programs, ancestry and decision traces. Frozen controls include the incumbent, conventional tuning and fixed and randomized search over the same mutation catalog. |
| Scheduler | Runs paired trajectories across independent task blocks and search seeds, with matched training updates, proposal slots and accounting for search wall time and rejected proposals. Report logical and physical cost separately and publish cache policy. Retain timeouts, failures and rollbacks as outcome data under the manifest policy. |
| Freeze boundary | Store improver code hash, selected rule hash, development evidence, comparator ID and full budget ledger. Confirmation receives those frozen identities and a sealed task bundle. Holdout feedback cannot alter search or selection. |
| Independent evaluator | Emits one record per rule, task, seed and protocol with status, Q components, cost and optional diagnostic curves. Summarize paired effects at the prespecified independent replicate level. Treat shared neural blocks as shared in the uncertainty analysis. Report family-specific effects and all data exclusions. |
| Successor assay | Use frozen ancestor and candidate to generate successor improvers at matched cost on a distinct development partition. Sample independent successor tasks for transfer. Compare the successor-minus-parent capability gain between arms and record how many successor changes pass the gate. |

Calibrate before testing learned improvers. Use known effective interventions to measure sensitivity, no-op and behavior-only edits to measure false promotions, and edits that improve development scores but degrade independent performance to check the freeze boundary. Keep these engineering fixtures separate from experiment outcomes. Promote only when the prespecified paired improvement clears the practical margin and uncertainty floor and agreed failure and cost limits. Replicate on independent task families before drawing broad conclusions.

Reuse RuleIR validation, the legacy protocol and lineage conventions, and the CPU reference-oracle machinery as starting interfaces. A complete scheduler, sealed evaluator, cost-matched test and repeated successor assay remain prospective. [Legacy interfaces](architecture.md), [CPU references](../src/cpu/neuroforge_ps/references.py)
