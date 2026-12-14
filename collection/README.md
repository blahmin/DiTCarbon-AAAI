# Collecting the paper workloads

Run from the repository root using the matching [GPU environment](environments.md). The commands below launch real measurements unless marked as dry runs. Use fresh output directories and a fresh working copy per host so cached engines and prior measurements cannot be mixed. Keep raw results local. They may contain host information.

Obtain [model access](../THIRD_PARTY_NOTICES.md) first. Cache the six A10G/V100 checkpoints with `python -B collection/prewarm_weights.py`. Shared inference and quantization loaders can fetch other authorized checkpoints on first use. Device-specific clock control requires permission. A failed, partial or unverified result must be investigated before scoring. See [normalization and parsing](../parsing/README.md) for the next step.

## Primary inference

Each shared plan uses a single GPU. Append `--dry-run` to check model adapter lookup, IDs and sample counts without CUDA. The A100 80 GB PCIe plan includes Latte at 16 frames and Mochi-1 at 19 frames in the same entry point. It has 36 cells, H100 SXM has 41 and L40S has 29. The harness uses separate warmups and measured seeds starting at 2000. If an inference or quantization plan supplies `source_prereg_sha256`, the collector copies it to `runplan_source_prereg_sha256` in the conditions record.

```bash
python -B collection/inference_e2e/run_e2e.py --runplan collection/inference_e2e/runplan_a100.json --results-dir raw
python -B collection/inference_e2e/run_e2e.py --runplan collection/inference_e2e/runplan_h100.json --results-dir raw
python -B collection/inference_e2e/run_e2e.py --runplan collection/inference_e2e/runplan_l40s.json --results-dir raw
```

The A10G generator joins the 25 primary IDs to their operators and graph stages. Run the writer before the matrix runner so the harness can join its local diagnostics. The offline scorer is authoritative for paper predictions. The A10G harness uses seed 0, randomized order within family and a 1710 MHz graphics clock.

```bash
python -B collection/a10g/generate_matrix.py --dry-run
python -B collection/a10g/generate_matrix.py
python -B collection/a10g/run_matrix.py --results-dir raw/a10g
```

## Held-out L40S families

The first two commands run on CPU using only Python. The freeze covers the 15-cell plan, six pinned revisions, local source files and manifests of expected component hashes. Generate it in the same checkout and environment used for measurement. Recreate it in a new directory if sources change.

```bash
python -B collection/heldout_families/make_plan.py --output raw/families/plan.json --freeze raw/families/freeze.json
python -B collection/heldout_families/worker.py --freeze raw/families/freeze.json --out raw/families --mode measure --cell aura_512x512_f1_s25 --dry-run
```

For the GPU workflow, set `HF_HUB_CACHE` to the same cache directory for all commands. The preparation step downloads large checkpoints. The optional graph command reads the six authorized snapshots from that cache. It verifies all 31 component hashes, strips three upstream path fields in temporary copies, verifies the resulting hashes, then traces with cached tokenizers and meta tensors. Keep the cache outside the repository. It requires the recorded library versions. The offline suite already includes the resulting operator and stage inputs.

```bash
export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
python -B collection/prewarm_weights.py --heldout
python -B collection/heldout_families/generate_predictions.py --out raw/graphs
python -B collection/heldout_families/worker.py --freeze raw/families/freeze.json --out raw/families --mode host
python -B collection/heldout_families/worker.py --freeze raw/families/freeze.json --out raw/families --mode measure --cell aura_512x512_f1_s25
```

For the complete campaign, run the last command once for each `cell_id` in the plan. Use one L40S 48 GB at 350 W. Each invocation measures three prompts with seeds 2000–2002. When the VAE counter delta is unresolved in a short interval, retain the warning and use the combined denoiser and decoder counter energy plus text. A zero delta does not establish zero decoder energy.

## Quantization

Run one command on the corresponding host. Append `--dry-run` to inspect the plans without building engines. Use a clean `collection/quantization/a10g/measure` directory for each A10G campaign.

```bash
python -B collection/quantization/run_quant.py --runplan collection/quantization/runplan_quant_a100.json --results-dir raw
python -B collection/quantization/run_quant.py --runplan collection/quantization/runplan_quant_h100.json --results-dir raw
python -B collection/quantization/a10g/run_plan.py
```

| GPU | TensorRT cases | Eager invocations | Shared eager FP16 controls | Scored rows |
|---|---:|---:|---:|---:|
| A100 | 9 | 14 | 7 | 30 |
| H100 | 15 | 10 | 5 | 30 |
| A10G | 9 | 1 | 1 inside the same invocation | 12 |

A100 and H100 automatically measure each eager FP16 reference once per workload and step count. The auxiliary record names and normalized IDs are in each plan. A100 includes CogVideoX-2B eager. A10G runs one eager DiT invocation containing FP16, W8A16 and W8A8. All TensorRT groups include the matched FP16 engine. Check INT8 dispatch and use the denoising boundary for Table 4. On A100 and H100, eager timing targets 12 seconds of accumulated denoising and requires at least one video or three image outputs. It stops after eight outputs if the duration target is still unmet.

## V100 inference and training

Use the PCIe V100 environment and one, two or four visible GPUs as required. The launcher uses the exact multi-GPU inference plan and training matrix in `multi_gpu/runplan.json` and `training/configs/matrix.json`. Append `--dry-run` to print every command without loading weights or using CUDA.

```bash
python -B collection/run_v100.py inference --out-dir raw/inference
python -B collection/run_v100.py fsdp --out-dir raw/fsdp
python -B collection/run_v100.py ddp --out-dir raw/ddp
```

Inference prepares cached text embeddings for five models and collects 36 multi-GPU runs and 20 unique single-GPU controls. Five controls also supply the V100 primary rows. Text-conditioned runs exclude cached text encoding. Class-conditional runs require no embeddings. Use the plan's mode, batch and geometry with four timed generations and seeds starting at 2000.

Training uses random initialization and synthetic latents, 40 warmup steps and 300 measured steps. FSDP has 20 cells. DDP has 12 comparisons plus six rank-one baselines. DDP predictions use the single-GPU FSDP step time as the compute-time baseline. The DDP no-sync differential is a separate diagnostic.

Examples for individual published cells follow. For CPU validation, invoke the script directly with `python -B` in place of the torchrun prefix and append `--dry_run`. The V100 scripts require PyYAML.

```bash
torchrun --standalone --nproc_per_node=4 collection/training/run_trace.py --model DiT-XL/2 --workload L --nproc 4 --checkpointing on --batch-per-gpu 2 --workload-contract v100_training --warmup 40 --measured 300 --basename fsdp_014 --out-dir raw/fsdp
torchrun --standalone --nproc_per_node=2 collection/training/run_ddp_trace.py --model DiT-B/2 --workload L --nproc 2 --checkpointing off --batch-per-gpu 2 --warmup 40 --measured 300 --basename ddp_02 --out-dir raw/ddp
```

## Single-A100 training

Use one **A100 PCIe 40 GB capped at 250 W**. Verify the model and power cap on the host before launching. The launcher creates nine synchronized trials (three models, seeds 2000–2002). Append `--dry-run` to print the commands.

```bash
python -B collection/a100_training/run_single_gpu.py --out-dir raw/a100_training
```
