# From collection outputs to CSV

Run from the repository root. Python’s standard library is sufficient. Each normalization command takes a complete campaign directory created by the [collection commands](../collection/README.md) and writes a fresh directory of scalar JSON files. The corresponding parser writes only the published CSV fields. Use new output paths. Keep raw traces, hardware identifiers and credentials out of the release.

```bash
python -B -m parsing.normalize a100 raw/campaign_a100 flat/a100
python -B -m parsing.parse_inference_e2e flat/a100 csv/a100.csv
python -B -m parsing.normalize h100 raw/campaign_h100 flat/h100
python -B -m parsing.parse_inference_e2e flat/h100 csv/h100.csv
python -B -m parsing.normalize l40s raw/campaign_l40s flat/l40s
python -B -m parsing.parse_inference_e2e flat/l40s csv/l40s.csv
python -B -m parsing.normalize a10g raw/a10g flat/a10g
python -B -m parsing.parse_a10g flat/a10g csv/a10g.csv
python -B -m parsing.normalize v100 raw/inference flat/v100
python -B -m parsing.parse_inference_e2e flat/v100 csv/v100.csv
python -B -m parsing.normalize multi_gpu raw/inference flat/multi_gpu
python -B -m parsing.parse_multi_gpu flat/multi_gpu csv/multi_gpu.csv
python -B -m parsing.normalize fsdp raw/fsdp flat/fsdp
python -B -m parsing.parse_fsdp flat/fsdp csv/fsdp.csv
python -B -m parsing.normalize ddp raw/ddp flat/ddp
python -B -m parsing.parse_ddp flat/ddp csv/ddp.csv
python -B -m parsing.normalize a100_training raw/a100_training flat/a100_training
python -B -m parsing.parse_a100_training flat/a100_training csv/a100_training.csv
python -B -m parsing.normalize heldout raw/families/results flat/heldout
python -B -m parsing.parse_heldout flat/heldout csv/heldout.csv
python -B -m parsing.normalize quant_a100 raw/campaign_quant_a100 flat/quant_a100
python -B -m parsing.parse_quantization flat/quant_a100 csv/quant_a100.csv
python -B -m parsing.normalize quant_h100 raw/campaign_quant_h100 flat/quant_h100
python -B -m parsing.parse_quantization flat/quant_h100 csv/quant_h100.csv
python -B -m parsing.normalize quant_a10g collection/quantization/a10g/measure flat/quant_a10g
python -B -m parsing.parse_quantization flat/quant_a10g csv/quant_a10g.csv
```

The normalizer uses the plans and the bundled CSVs for identifiers, settings, comparison joins and the single-GPU DDP compute-time inputs. New timing and energy values come from the indicated raw files. The five primary CSVs share a schema, as do the three quantization CSVs. Combine rows within each set by cell ID and retain a single header. Never overwrite the paper data with new measurements.

Shared inference uses the median of per-sample stage sums, the median denoiser duration and the aggregated Wh. A10G uses GPU-active stage timing and replay energy. V100 uses per-output timing and joules. The multi-GPU comparison joins each run to its corresponding single-GPU control. Held-out family records retain individual prompt seeds, time and total energy. FSDP uses the steady-state mean, DDP uses synchronized energy rounded to 0.01 J and A100 uses the synchronized counter window. Its normalizer accepts both `synchronized` and the archived `synchronized_v1` label for that protocol.

TensorRT values cover engine execution times the step count. Eager measurements use median denoising seconds and denoising energy. A10G expects exactly one timestamped file per TensorRT case and one three-condition eager file. The other devices use per-case files and shared auxiliary references. Inspect dispatch and collection quality before using new measurements.

The small `fixtures/` directories test only the scalar parser stage. Their rows are projections of published configurations.
