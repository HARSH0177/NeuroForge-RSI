# NeuroForge-RSI

NeuroForge-RSI investigates whether a symbolic optimizer-discovery system can improve the way it searches for learning rules. Its legacy experiments used a recurrent neural testbed derived from MaleCNS connectivity. A later CPU prototype explored mathematical optimizer synthesis on small quadratic and logistic tasks.

The historical audits report a tie between the self-modifying and original fixed editors in all three V2.4 replications. In V2.5C, the frozen second-generation editor beat the development-selected tuned Lion control on one of three search seeds and had a reported mean holdout difference of **−0.16875 Q**. These findings concern the tested editor and benchmark. They provide no evidence of a repeatable improvement in discovery.

## Research record

- [Legacy architecture and proposed evaluation design](docs/architecture.md)
- [Research postmortem and proposal (PDF)](docs/research-postmortem-and-proposal.pdf)
- [Experiment timeline, negative results and provenance](docs/results.md)
- [V2.5C per-seed summary](results/v25c-primary.csv) and [comparison figure](figures/v25c-primary.svg)
- [Artifact inventory and reproduction status](docs/reproduction.md)

## Reproduce the reported comparisons

Run `pwsh -File scripts/Verify-Results.ps1` to check artifact hashes and recompute the V2.4 and V2.5C comparisons from the recovered records. The [reproduction guide](docs/reproduction.md) gives CPU synthesis and GPU checkpoint instructions.

| Directory | Contents |
| --- | --- |
| [notebooks](notebooks/) | Historical Colab notebooks with execution outputs and session metadata cleared |
| [src](src/) | Archived engine modules by experiment and the CPU synthesis package |
| [results](results/) | Original ledgers, protocols, CPU results and an artifact manifest |
| [data](data/) | Original Phase 3C input and the latest recovered V2.5C checkpoint |
| [figures](figures/) | Archived experiment figures and the V2.5C primary comparison |

The recovered V2.5C checkpoint contains the full primary comparison and is partial for the broader experiment. The CPU prototype passed all 37 bundled tests and reproduced the four archived holdout scores within an absolute tolerance of 10⁻¹². GPU outcomes were verified from saved records. Fresh GPU training was outside this verification run.
