# NeuroForge-RSI V2.1 — GPU Calibration Audit

**Date:** 2026-11-21  
**Input:** `NeuroForge_RSI_V2_1_GPU_Results.zip`  
**Decision:** CUDA and RuleIR engineering PASS; 200-step proxy-ranking gate FAIL; do not promote it to V2.2 candidate selection.

## File and execution integrity
- ZIP CRC: passed; engine SHA-256 matches the engine digest declared in the protocol.
- Device: NVIDIA Tesla T4, CUDA.
- Trials: 52/52 complete = 13 programs (5 standard optimizers, 7 generated, and a zero-update sensitivity fixture) x 2 topologies x 2 paired seed blocks.
- Graphs evaluated: MaleCNS and `rewired_00` only. Preflight parity checks covered all three rewired graphs plus MaleCNS.
- Neural updates: 26,400 completed, 26,408 attempted; 524.60 s total candidate-training time, excluding some overhead.
- Numerical equivalence: 20/20 optimizer checks passed (SGD, Momentum, Adam, AdamW, Lion across four graphs). Largest reported weight-update discrepancy: 1.1921e-6.
- Failures: 8/52 trials, all from two candidate programs `M01` and `M04` that failed immediately (two topologies x two seed blocks). All reference optimizers succeeded.

## Q: Mean validation conflict-loss learning score (higher is better)
Values averaged across two paired seed blocks. This is not accuracy.

| Rule | MaleCNS Q200 | MaleCNS Q600 | Rewired_00 Q200 | Rewired_00 Q600 |
|---|---:|---:|---:|---:|
| SGD | -0.0092 | -0.0021 | -0.0285 | -0.0236 |
| Momentum | +0.0080 | +0.0052 | -0.0138 | -0.0117 |
| Adam | +0.0023 | +0.2817 | -0.0048 | +0.1746 |
| AdamW | +0.0019 | +0.2689 | -0.0047 | +0.1228 |
| Lion | -0.0034 | **+0.3629** | -0.0023 | **+0.4492** |
| M07 (modified Lion momentum) | -0.0098 | +0.3141 | -0.0063 | +0.4196 |

`M07` inserts `abs` on the inherited Lion momentum state, while retaining the Lion weight-update equation. It is a functional generated learning program but not evidence that search improved on Lion. The generated programs were a frozen scheduled mutation list, not an evolutionary feedback loop.

## Proxy ranking and why the gate failed
The proposed 200-step screen was scored by the mean validation conflict loss at checkpoints up to step 200, while target ranking used checkpoints through step 600.

| Graph | Spearman rho all | Rho excluding failures | Top-3 recovery |
|---|---:|---:|---:|
| MaleCNS | 0.804 | 0.661 | **1/3** |
| Rewired_00 | 0.958 | 0.927 | 2/3 |

The gate required rho >= 0.5, viable-rho >= 0.5, top-quarter recall >= 0.5, and positive paired Adam-versus-zero-update sensitivity. MaleCNS failed top-quarter recall (1/3). The overall proxy gate was therefore False.

At 200 updates the MaleCNS top three were Momentum, Adam, AdamW; at 600 updates they were Lion, M07, Adam. A blind 200-step top-three filter would eliminate the two best long-horizon candidates.

### Post-hoc diagnostics, not new pass criteria
Calculated from the same existing checkpoint curves, **not** independent confirmation:

| Screen horizon | MaleCNS top-3 recovered | Rewired top-3 recovered |
|---|---:|---:|
| 100 | 1/3 | 2/3 |
| 200 | 1/3 | 2/3 |
| 300 | 2/3 | 3/3 |
| 400 | 2/3 | 3/3 |
| 500 | 3/3 | 3/3 |

Choosing 500 after seeing these results would overfit the proxy decision to this calibration set. It also saves only 100/600 updates before selection. The safe V2.2 starting policy is **run all viable programs for the full 600-step evaluation; reject only invalid or numerically unstable programs early**. If a cheaper ranking proxy is later desired, preregister its horizon and validate on fresh seeds, graphs, tasks, and rule candidates.

## Other observations
- MaleCNS Lion Q600 across blocks: 0.1947 and 0.5310; this is substantial between-block variation.
- M07 had longer-delay development diagnostic conflict accuracy 1.0 in both MaleCNS blocks, versus Lion 0.781 and 1.0. These are small development checks, not a protected held-out test or evidence of superior generalization.
- Both Lion and M07 reached 100% longer-delay diagnostic conflict accuracy on the one rewired graph. Thus there is no supported MaleCNS-topology advantage in this calibration.
- Current scores are development-only and the optimizers' hyperparameters have not been tuned independently.

## V2.2 implementation decision
1. Keep the verified RuleIR, static validation, hash deduplication, bounded updates, failure logging, and paired seeds.
2. Implement a **first-order** feedback-driven program-evolution loop with a fixed external evaluator. Do **not** enable self-editing EditorIR yet.
3. Use the **full 600-update budget** for all viable candidate scoring in the initial pilot; cap proposals/evaluations and allow checkpoints/resume.
4. Compare against tuned conventional optimizers, random program search, and a conventional fixed adaptive evolutionary search under matched end-to-end compute.
5. Keep development, selection, independent audit, and final sealed evaluation data separate. Do not select programs using the reported longer-delay development diagnostics as if they were held out.
6. Add more independent seeds, graph draws, and tasks before claiming an algorithmic or biological advantage.

No beneficial recursive self-improvement has yet been measured: V2.1 only validates the non-recursive RuleIR and candidate evaluation mechanism.
