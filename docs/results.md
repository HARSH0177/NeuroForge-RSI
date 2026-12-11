# Experiments and negative results

| Stage | Reported observation | Evidence status |
| --- | --- | --- |
| Phase 3C | Input archive for later GPU notebooks | [Original archive](../data/NeuroForge_RSI_TrackA_Phase3C_GPU_Results.zip) |
| Phase 4 through V2.3b | Earlier optimizer and editor iterations | [Historical records](../results/archive/) |
| V2.4 | Three complete replications, 244 GPU trials and 146,400 updates. Self-modifying and original fixed editors tied in every fresh-start replication. | [Final aggregate and ledgers](../results/archive/V2_4_GPU_Results/) |
| V2.5A | 64 GPU trials. Combined-stress recall separated Lion 0.024 (87.5%), Lion 0.012 (52.3%) and AdamW 0.012 (48.4%) on final conflict accuracy averaged over two seeds. Delayed XOR reached 100% for all three trained optimizers in every difficulty profile. | [Benchmark records](../results/archive/V2_5A_GPU_Results/) |
| V2.5B | 39 GPU trials. Inherited Gen 2 scored 0.487777 Q on one fresh-transfer block. The fixed editor scored 0.287059 and tuned Lion 0.024 scored 0.54075. The selected rule matched Lion 0.030. | [Capability diagnostic records](../results/archive/V2_5B_GPU_Results/) |
| V2.5C | The frozen Gen 2 editor won one of three search-seed comparisons against development-selected Lion 0.036. The mean difference was −0.16875 Q. | [Partial checkpoint records](../results/archive/V2_5C_GPU_Results/) |
| CPU optimizer synthesis | 24 generated programs and 128 development trials, with 108 completed and 20 failed. The best generated program scored 0.5885 Q on fresh seeds versus 0.6727 for RMSprop and 0.6023 for Lion. | [Prototype records](../results/prototype_results.json) |

The V2.5C checkpoint summary reports 158 completed 600-update GPU trials, including 132 development and 26 holdout trials. It reports that the primary holdout comparison was complete at that point and that 16 secondary-control and nine exploratory topology trials remained. No later completed checkpoint was available for this draft.

The [V2.5C table](../results/v25c-primary.csv) reports each comparison to five decimal places. The [verification script](../scripts/Verify-Results.ps1) selects trials by the frozen rule hashes from the checkpoint and recomputes the holdout averages. The three search seeds share the same two neural holdout blocks. The figure is descriptive and omits uncertainty intervals. The CPU prototype used different tasks, so its Q values are reported within that experiment only.

## Provenance

The [artifact manifest](../results/artifact-manifest.csv) identifies each recovered file, original archive or notebook, transformation, and SHA-256 digest. The V2.4 ledger counts and V2.5C primary averages were checked from the recovered records. The V2.5A, V2.5B and CPU summary figures follow the historical audits and link to their underlying records.
