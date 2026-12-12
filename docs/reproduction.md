# Reproduction guide

## Regenerate the figures and data

From the repository root with Python 3.10 or later, run the standard-library generator. It reads the committed ledgers and writes SVGs and their plot-ready CSVs, including source paths and fields.

```sh
python scripts/build_evidence.py
python scripts/build_evidence.py --check
```

The check compares every generated output without modifying files. Use the [evidence table](results.md#figure-provenance) to identify the inputs, selection rules and averaging units.

## Verify the archived results

Run the following from the repository root with PowerShell 7.

```sh
pwsh -File scripts/Verify-Results.ps1
```

The script checks staged SHA-256 digests, counts V2.4 trials, checks all three V2.4 primary ties and reconstructs the V2.5C frozen-editor comparison directly from checkpoint records and the development-selected hashes. Compare the resulting mean with [the per-seed table](../results/v25c-primary.csv).

## Run the CPU synthesis prototype

Open [the self-contained notebook](../notebooks/NeuroForge_ProgramSynthesis_CPU.ipynb) in Colab with a CPU runtime and run all cells. The notebook writes its Python modules, runs the bundled unit tests and saves new results. Run from a fresh notebook workspace so its output stays separate from the archived result JSON.

For a shell run, activate a Python 3.12 virtual environment and install the pinned NumPy version. These commands use the original notebook settings.

```sh
cd src/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m neuroforge_ps.demo --out prototype_results_rerun.json --candidates 24 --steps 80
```

Compare the new output with [the archived CPU results](../results/prototype_results.json). The release verification used Python 3.12.14 and NumPy 2.3.5. It passed 37 tests, ran 180 numerical parity checks and reproduced all four archived holdout scores within an absolute tolerance of 10⁻¹². Record your Python and NumPy versions when reporting a rerun.

## Run or resume V2.5C on GPU

1. Open [the V2.5C notebook](../notebooks/NeuroForge_RSI_V2_5C_Frozen_Editor_Confirmation_GPU.ipynb) in Colab and select a T4 GPU.
2. Run all cells. Provide the [original Phase 3C ZIP](../data/NeuroForge_RSI_TrackA_Phase3C_GPU_Results.zip) at the upload prompt. To continue the historical run, also provide the [158-trial checkpoint](../data/NeuroForge_RSI_V2_5C_GPU_Results_partial.zip) and verify that the notebook restores 158 trials.
3. Save each new checkpoint separately. Use the latest compatible checkpoint if the runtime interrupts. The [recorded protocol](../results/archive/V2_5C_GPU_Results/protocol.json) fixes the task profiles, development and holdout blocks, GPU trial horizon and source hashes.

The recovered checkpoint ends at the session limit after the primary comparison became computable. A continuation may add the remaining secondary and topology trials. A historical V2.4 notebook and its completed ledgers are also included.

## Earlier GPU notebooks

Use separate Colab T4 runtimes and output locations for each experiment. Start with the supplied Phase 3C graph ZIP and the notebook's default experiment configuration. Save the exact runtime versions, emitted protocol, preflight records and full outputs. The notebooks use their original Colab environment assumptions. The protocol and archive audit are the local reproducibility path when a matching GPU runtime is unavailable.

| Experiment | Entry point | Archived reference |
| --- | --- | --- |
| V2.4 | [Corrected resume notebook](../notebooks/NeuroForge_RSI_V2_4_Resume_Fixed_v2_GPU.ipynb) | [Complete three-replication aggregate and per-replication protocols](../results/archive/V2_4_GPU_Results/) |
| V2.5A | [Benchmark sensitivity](../notebooks/NeuroForge_RSI_V2_5A_Benchmark_Sensitivity_GPU.ipynb) | [Calibration protocol and raw trial curves](../results/archive/V2_5A_GPU_Results/) |
| V2.5B | [Editor capability](../notebooks/NeuroForge_RSI_V2_5B_Editor_Capability_GPU.ipynb) | [Protocol, lineage fixture and transfer records](../results/archive/V2_5B_GPU_Results/) |

## Data and release scope

The graph input is a derived 160-neuron MaleCNS v1.0 circuit with 2,601 directed edges. The Phase 3C archive includes graph masks, rewired controls, model weights and experiment artifacts. Its SHA-256 matches the V2.5C protocol. MaleCNS is a collaboration between FlyEM at HHMI Janelia, the University of Cambridge, the MRC Laboratory of Molecular Biology and Google Research. The upstream provider identifies the dataset license as CC BY. [MaleCNS download and attribution](https://male-cns.janelia.org/download/)

The [artifact manifest](../results/artifact-manifest.csv) records extracted members and the notebook metadata cleanup. The [research postmortem](research-postmortem-and-proposal.pdf) preserves the original 25 pages and diagrams after removing document metadata and an embedded attachment. Earlier intermediate ZIPs, serialized Phase 3 model checkpoints and third-party reference PDFs are outside this release draft. The standalone CPU development ZIP was unavailable, and its executable package and tests were recovered from the notebook. The latest V2.5C checkpoint found was partial. The original project software is available under the [MIT License](../LICENSE). Cite the software using [CITATION.cff](../CITATION.cff). MaleCNS data retain their upstream CC BY terms.
