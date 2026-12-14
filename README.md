# DiTCarbon: Predicting Runtime and Lifecycle Carbon for Diffusion Transformers

Official code and data repository for the AAAI-27 paper:

**DiTCarbon: Predicting Runtime and Lifecycle Carbon for Diffusion Transformers**
Jon Maravilla, Justin Kur, Kaiqi Zhao (Oakland University)

DiTCarbon is a configuration-derived framework that predicts runtime, device energy, and lifecycle carbon (operational + embodied CO2eq) for image and video Diffusion Transformer (DiT) workloads before execution, from model configurations, generation requests, public GPU specifications, and datacenter/grid factors. It supports zero-shot transfer across GPUs and model families, quantized execution, multi-GPU inference, and distributed training.

## Installation

Python 3.11 or newer is required (verified on Python 3.13.5). Install the pinned dependencies:

```bash
python -B -m pip install -r requirements.txt
```

The authoritative pins in [requirements.txt](requirements.txt) are `numpy==2.3.5`, `scikit-learn==1.7.1`, and `matplotlib==3.10.3`.

## Quick Start: Minimal Predictor Example

```python
from ditcarbon.pipeline import predict

result = predict(
    "workload_001",
    carbon_inputs={"pue": 1.10, "grid_intensity_g_per_kwh": 397.0},
)
print("Runtime (s):", result["runtime"]["e2e"])
print("Energy (Wh):", result["energy"]["e2e"])
print("Carbon (g CO2eq):", result["carbon"]["midpoint"])
```

### Supplying a workload

An ID loads a prepared operator ledger from `data/workload_operators.json` and its one-shot stages from `data/exact_stage_inputs.csv`. The equivalent explicit form is

```python
from ditcarbon.pipeline import load_workload, predict
from ditcarbon.workload import graph_stage_input

work = load_workload("workload_132")
work["graph_stage_inputs"] = graph_stage_input(work)
assert predict(work) == predict("workload_132")
```

For a custom mapping, follow the bundled schema for geometry, batch, steps, dtype, attention and guidance settings, hardware ID, text encoder parameters, and denoiser operators. Each operator has a name, FLOPs `F`, bytes `Q`, and a count including all steps. Supply the matching `graph_stage_inputs` with `batch_size`, `exact_total_text_flops` and positive `exact_vae_decoder_flops_per_sample`. If supplied, per-encode FLOPs times prompt count times batch must equal the text total. Class-conditional DiT has zero text parameters, tokens and FLOPs. Recompute inputs when changing the request.

The CPU API consumes these prepared inputs. It cannot trace arbitrary checkpoints. The parameter check sums the stored analytical terms. The [collection workflow](collection/README.md) includes separate graph preparation for the six supported held-out pipelines.

## Offline reproduction

Run from the repository root on CPU. The default suite reproduces Tables 1–5, Figures 2–3 and the parallel and training results without network or GPU access. **Table 6 requires a separate authorized input** and is reported as skipped.

```bash
python -B run_all.py
```

`run_all.py` validates all input schemas, executes the DiTCarbon predictor and baseline fits from the included datasets, regenerates the default CSV/JSON outputs under `results/` and Figures 2–3 under `figures/`, and compares with `reference/expected_metrics.json` at manuscript precision using numerical regression tolerances. Membership and counts must agree. Floating-point differences across linear algebra libraries are allowed for fitted Ridge MAPEs in Tables 2 and 3 (absolute tolerance 1e-9 percentage points, relative tolerance 1e-11).

Run the unit, scientific regression, parser, and hygiene tests:

```bash
python -B -m unittest discover -s tests -v
```

### Running Individual Experiments

Run `python -B experiments/primary.py` first when running individual downstream scripts, since `baselines.py`, `ablation.py`, `case_study.py`, and `make_figures.py` read from `results/primary_predictions.csv`, and `heldout_baselines.py` reads from `results/heldout_family_predictions.csv`.

```bash
python -B experiments/primary.py
python -B experiments/heldout_families.py
python -B experiments/baselines.py
python -B experiments/heldout_baselines.py
python -B experiments/quantization.py
python -B experiments/parallel_training.py
python -B experiments/a100_training.py
python -B experiments/ablation.py
python -B experiments/case_study.py
python -B experiments/make_figures.py
```

## Paper-to-Artifact Mapping

| Paper Artifact | Section | Reproducing Script | Primary Output(s) |
|---|---|---|---|
| Table 1 (136 primary + 15 held-out families) | Section 4.1 | `experiments/primary.py`, `experiments/heldout_families.py` | `results/primary_metrics.json`, `results/heldout_family_metrics.json` |
| Figure 2 (Predicted vs. measured energy, 136 configs) | Section 4.1 | `experiments/make_figures.py` | `figures/figure2.pdf`, `figures/figure2.png` |
| Table 2 (101-config matched baselines) | Section 4.2 | `experiments/baselines.py` | `results/baseline_metrics.json`, `results/baseline_predictions.csv` |
| Table 3 (15-config common held-out baselines) | Section 4.2 | `experiments/heldout_baselines.py` | `results/heldout_baseline_metrics.json`, `results/heldout_baseline_predictions.csv` |
| Table 4 (Quantization: 72 INT8/FP16 configs) | Section 4.3 | `experiments/quantization.py` | `results/quantization_metrics.json`, `results/quantization_predictions.csv` |
| Multi-GPU inference (36 V100 configs), FSDP (20 V100), DDP (12) | Section 4.4 | `experiments/parallel_training.py` | `results/parallel_training_metrics.json`, `results/multi_gpu_predictions.csv`, `results/training_predictions.csv`, `results/ddp_predictions.csv` |
| Single-GPU A100 PCIe 40 GB training (3 models x 3 trials) | Section 4.4 | `experiments/a100_training.py` | `results/a100_training_metrics.json`, `results/a100_training_predictions.csv` |
| Table 5 (Component ablation, 107 dev configs) | Section 4.5 | `experiments/ablation.py` | `results/ablation_metrics.json`, `results/ablation_predictions.csv` |
| Figure 3 & regional analysis (Norway vs. Bahrain) | Section 5 | `experiments/case_study.py`, `experiments/make_figures.py` | `results/figure3_source.csv`, `results/figure3_regions.csv`, `figures/figure3.pdf` |
| Table 6 (optional, five selected offerings) | Section 5 | `experiments/case_study.py` | `case_study_results.csv` in the external output directory |

## Datasets

All normalized measurement records and derived operator/stage inputs live under `data/`:

- `primary_measurements.csv` (136 rows: 107 development configs across A100, A10G, H100, V100 + 29 held-out L40S configs; 106 image, 30 video), paired with `exact_stage_inputs.csv`, `workload_operators.json`, and `repetition_summaries.csv` (106 rows).
- `heldout_family_samples.csv` (45 rows: 15 L40S configs x 3 repetitions across AuraFlow-v0.3, Z-Image-base, ERNIE-Image, Allegro-40x360P, Kandinsky-5.0-2B-T2V, EasyAnimate-V5.1-7B) and `heldout_family_workloads.json` (15 graph-derived workload inputs).
- `ridge_corpus.csv` (101 BF16 image configs), `energy_scaling_corpus.csv` (101 BF16 image configs), `ridge_video_corpus.csv` (30 video configs), and `heldout_family_features.csv` (15 held-out test feature vectors).
- `quantization_measurements.csv` (72 configs with 24 FP16 references and 48 quantized configurations across TensorRT and eager execution on A10G, A100, H100) and `quantization_operators.json`.
- `multi_gpu_measurements.csv` (36 V100 multi-GPU inference configs) and `parallel_workload_operators.json`.
- `fsdp_measurements.csv` (20 V100 FSDP training configs), `ddp_measurements.csv` (18 rows: 6 single-GPU baselines + 12 multi-GPU DDP configs), and `a100_training_trials.csv` (9 trials: DiT-B/2, DiT-L/2, and CogVideoX-2B x 3 seeds on A100 PCIe 40 GB).
- `grid_factors.csv` and `region_factors.csv` contain the selected electricity factors. See [data sources and units](THIRD_PARTY_NOTICES.md).

### Optional Table 6 replay

The July 22, 2026 Vast.ai screen considered 22 candidates. The five selected records, screenshots and price-derived results are excluded from this distribution. A current listing cannot reproduce a historical offer. If you have permission to use the original five-row extract for this comparison, run the following from the project root with both paths outside the checkout.

```bash
python -B experiments/case_study.py --offerings ../private/marketplace_offerings.csv --output-dir ../private/table6
```

The UTF-8 CSV must match the archived rows in table order, including the original field values. The header is

```csv
candidate_id,gpu_class,hardware_id,country,region_or_state,hourly_rate_usd,reliability_percent,minimum_duration_days,verified,vram_sufficient,execution_path_compatible,profile_ready
```

The script verifies the extract digest and eligibility, then writes five predictions to `case_study_results.csv`. Compare midpoint runtime in seconds, USD per 1,000 outputs and lifecycle grams per output with Table 6. This replays the five published predictions only. It cannot repeat selection from the original 22. Keep inputs and outputs private and follow the applicable [provider terms](https://vast.ai/terms).

## Expected Numerical Results

- **Primary inference (136 configs)**: 14.2% runtime MAPE (94.1% coverage, 1.34x median half-width, +1.98% bias) and 11.4% device-energy MAPE (97.8% coverage, 1.47x median half-width, -4.96% bias).
- **Development pool (107 configs)**: 13.1% runtime MAPE (96.3% coverage) and 10.1% energy MAPE (100.0% coverage).
- **Held-out L40S hardware (29 configs)**: 18.3% runtime MAPE (86.2% coverage) and 16.4% energy MAPE (89.7% coverage).
- **Held-out model families on L40S (15 configs)**: 11.5% runtime MAPE (93.3% coverage, 14.8% image / 6.6% video) and 10.8% energy MAPE (100.0% coverage, 12.42% image / 8.30% video).
- **101-config matched baselines**: Peak/TDP 60.4%, Fixed-mu 30.2%, Ridge regression 29.4%, Energy Scaling Law 19.5%, MLCO2 19.2%, DiTCarbon 10.9% (98.0% coverage).
- **15-config common held-out baselines**: Energy Scaling Law 19.15% (9 images), Ridge-Image 52.67% (9 images), Ridge-ImageVideo 51.36% (9 images) / 36.10% (6 videos) / 45.26% (all 15), DiTCarbon 12.42% / 8.30% / 10.77%.
- **Quantization (72 configs)**: MAPE and coverage pool FP16 and quantized rows. Ratios compare each of 48 quantized runs (including 13 eager W8A16 controls) with its matched, sometimes reused, FP16 reference. TensorRT energy MAPE / geometric mean ratio of 7.0% / 0.80x (A10G), 9.4% / 0.84x (A100), 7.4% / 0.74x (H100) with 100% coverage; eager results of 20.4% / 1.45x (A10G, 66.7% cov), 29.4% / 1.43x (A100, 61.9% cov), 31.6% / 1.72x (H100, 53.3% cov).
- **Multi-GPU & training**: 4.3% MAPE on 36 V100 multi-GPU inference configs; 12.7% MAPE and 20/20 coverage on 20 V100 FSDP configs; 18.7% energy MAPE and 3/3 coverage on single-GPU A100 PCIe 40 GB training (DiT-B/2, DiT-L/2, CogVideoX-2B); 11.3% MAPE on 12 DDP configs.
- **Regional analysis** — Norway (0.00591 g) and Bahrain (0.17274 g) differ by a factor of 29.2 in lifecycle carbon.

The V100 multi-GPU inference metric is the mean of `100 * abs(predicted_ratio - measured_ratio) / measured_ratio` over all 36 entries (4.32%, reported as 4.3% in the paper). DDP uses the single-GPU FSDP step time for each model and workload as its compute-time input.

## GPU Benchmark Collection

[Collection](collection/README.md) requires the separate [GPU environments](collection/environments.md), CUDA/NVML and access to applicable checkpoints. [Normalization and parsing](parsing/README.md) run on CPU with the Python standard library. These steps are separate from `run_all.py`.

## Hardware & Modeling Limitations

- Public hardware specifications do not fully determine kernel-level utilization or board power draw, so DiTCarbon reports non-probabilistic prediction intervals rather than statistical confidence intervals.
- Training evaluations use synthetic-latent single-step updates (excluding data loading and text/VAE preprocessing); full-run training totals remain analytical projections. Distributed training predictions require measured cluster-link bandwidth.
- Operational carbon estimates use annual-average location-based grid factors (EPA eGRID 2023 and Ember/Our World in Data) and fixed PUE/lifetime assumptions, which are configurable in `configs/ranges.json`.

## Repository Structure

- `ditcarbon/`: Core predictor implementation (workload, runtime, energy, carbon, power regime, training, pipeline).
- `configs/`: Hardware specifications (`configs/hardware/`), analytical model parameters (`configs/models/`), and fixed predictor/experiment ranges.
- `data/`: Normalized experimental measurements and graph-derived workload/operator records.
- `experiments/`: Offline evaluation, baseline, ablation, case-study, and figure-generation scripts.
- `reference/`: Validation-only reference metrics and cell predictions used by `run_all.py` and `tests/`.
- `collection/`: Standalone GPU benchmarking harnesses and environment notes.
- `parsing/`: Standalone raw JSON-to-CSV record parsers and fixtures.
- `tests/`: Unit, regression, parser, and repository hygiene tests.
- `results/`, `figures/`: Generated outputs from `run_all.py`.

## Citation

```bibtex
@inproceedings{maravilla2027ditcarbon,
  title     = {DiTCarbon: Predicting Runtime and Lifecycle Carbon for Diffusion Transformers},
  author    = {Maravilla, Jon and Kur, Justin and Zhao, Kaiqi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Licenses

Author-owned source code is licensed under the MIT License (`LICENSE`). Author-owned measurement and derived data are licensed under CC BY 4.0 (`LICENSE-DATA`). See [third-party notices](THIRD_PARTY_NOTICES.md) for configuration sources, terms, and data attribution.
