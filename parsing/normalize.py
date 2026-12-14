"""Project a complete collection campaign onto the published scalar schema."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "collection"
STAGES = ("text_encoder", "denoiser", "vae_decode")


def read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and data.get("status", "ok") not in ("run", "ok"):
        raise ValueError(f"Unsuccessful measurement in {path}")
    return data


def check(actual, expected, keys):
    for key in keys:
        if actual[key] != expected[key]:
            raise ValueError(f"Unexpected {key}: {actual[key]} vs {expected[key]}")


def positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid measurement {value}")
    return value


def primary(row, runtime, denoiser, wh):
    return dict(row, measured_runtime_s=positive(runtime),
                measured_denoiser_runtime_s=positive(denoiser), measured_energy_wh=positive(wh),
                measured_average_power_w=3600 * wh / runtime)


def inference(device, folder, roster):
    if device == "a10g":
        for row in roster.values():
            if row["device"] != "A10G":
                continue
            cid = "{model}@{height}x{width}_b{batch}".format(**row)
            raw = read(folder / (cid.replace("/", "_") + ".json"))
            check(raw, {"cell_id": cid, "model": row["model"]}, ("cell_id", "model"))
            measured = raw["measured"]
            times = measured["runtime_s"]
            yield primary(row, times["e2e_gpu_active"], times["denoiser"], measured["energy_wh"]["e2e"])
        return
    plan = read(COLLECTION / "inference_e2e" / f"runplan_{device}.json")
    for cell in plan["cells"]:
        raw = read(folder / (cell["cell_id"] + ".json"))
        check(raw["cell_config"], cell, ("cell_id", "device", "model", "height", "width",
                                         "frames", "steps", "batch", "dtype"))
        samples = raw["samples"]
        if len(samples) != cell["samples_planned"]:
            raise ValueError(f"Incomplete samples for {cell['cell_id']}")
        durations = []
        for i, sample in enumerate(samples):
            check(sample, {"i_sample": i, "seed": 2000 + i}, ("i_sample", "seed"))
            durations.append(sum(s["window_s"] for k in STAGES if (s := sample.get(k))))
        agg = raw["aggregates"]
        yield primary(roster[cell["primary_id"]], median(durations),
                      agg["per_stage"]["denoiser"]["time_s_median"], agg["e2e_energy_Wh_median"])


def parallel(group, folder, roster):
    runs = read(COLLECTION / "multi_gpu/runplan.json")
    pairs = {}
    for i, run in enumerate(runs, 1):
        if group == "v100" and "primary_id" not in run:
            continue
        raw = read(folder / f"inference_{i:02d}.summary.jsonl")
        check(raw, run, ("model", "mode", "batch", "nproc", "height", "width",
                         "frames", "steps", "guidance", "gens"))
        if group == "v100":
            yield primary(roster[run["primary_id"]], raw["mean_wall_s"] / run["batch"],
                          raw["mean_denoise_loop_s"] / run["batch"], raw["j_per_output"] / 3600)
        else:
            for rid in run["comparisons"]:
                pairs.setdefault(rid, {})[run["nproc"]] = positive(raw["j_per_output"])
    if group == "multi_gpu":
        for rid, row in roster.items():
            yield dict(row, measured_energy_j_per_output_n1=pairs[rid][1],
                       measured_energy_j_per_output_n=pairs[rid][int(row["nproc"])])


def training(group, folder, roster):
    for cell in read(COLLECTION / "training/configs/matrix.json"):
        if cell["regime"] != group:
            continue
        rid = cell["configuration_id"]
        raw = read(folder / f"{rid}.summary.jsonl")
        check(raw, cell, cell.keys() - {"configuration_id"})
        energy = positive(raw["j_per_step"])
        if group == "fsdp":
            yield dict(roster[rid], measured_step_ms=positive(raw["steady_state"]["mean"]),
                       measured_energy_j_per_step=energy, energy_boundary=raw["energy_boundary"])
        else:
            # Retain the single-GPU FSDP step time (measured_compute_ms) unchanged.
            yield dict(roster[rid], measured_energy_j_per_step=round(energy, 2))


def quantization(device, folder, roster):
    plan = read(COLLECTION / "quantization" / f"runplan_quant_{device}.json")

    def row(case, result):
        record = roster[case["evaluation_id"]]
        if record["backend"] == "TensorRT":
            if record["recipe"] != "fp16" and not result["dispatch"]["verdict"].startswith("GREEN"):
                raise ValueError(f"Unverified INT8 dispatch for {case['cell_id']}")
            seconds, joules = result["denoise_loop_s"], result["denoise_loop_energy_J"]
        else:
            seconds, joules = result["med_denoise_s"], result["energy_denoise_J"]
        return dict(record, measured_runtime_s=positive(seconds), measured_energy_J=positive(joules))

    if device == "a10g":
        for case in plan["tensorrt"]:
            path, = folder.glob(case["cell_id"] + "_*.json")
            raw = read(path)
            check(raw, dict(case, label=case["cell_id"], S=case["steps"]), ("label", "model", "l", "g", "S"))
            yield row(case, raw)
        path, = (folder / "eager").glob("measured_dit_eager_*.json")
        raw = read(path)
        check(raw, plan["eager"], ("steps", "g", "l"))
        for name, case in plan["eager"]["results"].items():
            yield row(case, raw["results"][name])
        return
    for case in plan["cells"]:
        raw = read(folder / (case["cell_id"] + ".json"))
        check(raw["cell_config"], case, ("config_id", "model", "device", "executor", "precision_path",
                                         "steps", "batch", "l", "g", "m_text_tokens"))
        if "fp16_control" in case and raw["result"]["aux_fp16_baseline_ref"] != case["fp16_control"] + ".json":
            raise ValueError("Incorrect eager FP16 reference")
        yield row(case, raw["result"])
    for control in plan["auxiliary_controls"]:
        raw = read(folder / (control["raw_id"] + ".json"))
        if f"_aux_eager_fp16_{raw['workload']}_S{raw['steps']}" != control["raw_id"]:
            raise ValueError("Incorrect FP16 control")
        yield row(control, raw["result"])


def heldout(folder, roster):
    for (cid, index), row in roster.items():
        sample = read(folder / (cid + ".json"))["samples"][int(index)]
        check(sample, {"i_sample": int(index), "seed": int(row["seed"])}, ("i_sample", "seed"))
        seconds = sum(positive(sample[k]["window_s"]) for k in STAGES)
        vae = sample["vae_decode"]["energy_counter_J"]
        if vae != 0 or "vae_decode" not in sample.get("energy_quality", {}).get(
            "short_stage_energy_not_independently_resolved", []
        ):
            positive(vae)
        joules = vae + sum(positive(sample[k]["energy_counter_J"]) for k in ("text_encoder", "denoiser"))
        yield dict(row, runtime_s=seconds, total_energy_J=joules, total_energy_Wh=joules / 3600)


def a100_training(folder, roster):
    for (cid, seed), row in roster.items():
        raw = read(folder / f"{cid}-primary-{seed}.summary.jsonl")
        protocol = raw["measurement_protocol"]
        if protocol not in ("synchronized", "synchronized_v1"):
            raise ValueError(f"Unexpected A100 measurement protocol: {protocol!r}")
        check(raw, dict(model=row["model"], model_seed=int(seed), workload=row["workload"],
                        measured_steps=300, warmup_steps=40, nproc=1),
              ("model", "workload", "model_seed", "measured_steps", "warmup_steps", "nproc"))
        total = positive(raw["energy_window_j_total_all_ranks"])
        yield dict(row, measured_steps=raw["measured_steps"], actual_parameters=raw["actual_parameters"], energy_window_j_total=total,
                   measured_energy_j_per_step=total / raw["measured_steps"],
                   **{"measured_step_ms_" + k: raw["steady_state"][k] for k in ("mean", "median", "std")})


def normalize(group, folder, output):
    device = group.removeprefix("quant_")
    dataset = {"heldout": "heldout_family_samples", "a100_training": "a100_training_trials",
               "multi_gpu": "multi_gpu_measurements", "fsdp": "fsdp_measurements",
               "ddp": "ddp_measurements"}.get(group, "quantization_measurements" if group.startswith("quant_")
                                               else "primary_measurements")
    with (ROOT / "data" / (dataset + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        id_field = "cell_id" if "cell_id" in fields else "configuration_id"
        def key(row):
            if group in ("heldout", "a100_training"):
                return row[id_field], row["sample" if group == "heldout" else "seed"]
            return row[id_field]

        roster = {}
        for row in reader:
            if "device" in row and row["device"].lower() != device:
                continue
            # Retain only identifiers, settings and fixed DDP compute inputs.
            roster[key(row)] = {k: v for k, v in row.items()
                                if (not k.startswith("measured_") or k == "measured_compute_ms")
                                and k not in ("total_energy_J", "total_energy_Wh", "runtime_s",
                                              "actual_parameters", "energy_window_j_total")}
    if group in ("fsdp", "ddp"):
        rows = list(training(group, folder, roster))
    elif group in ("v100", "multi_gpu"):
        rows = list(parallel(group, folder, roster))
    elif group.startswith("quant_"):
        rows = list(quantization(device, folder, roster))
    elif group == "heldout":
        rows = list(heldout(folder, roster))
    elif group == "a100_training":
        rows = list(a100_training(folder, roster))
    else:
        rows = list(inference(device, folder, roster))
    if not rows or len(rows) != len(roster) or {key(row) for row in rows} != set(roster):
        raise ValueError(f"Incomplete or duplicate {group} roster")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh scalar output directory")
    output.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        if set(row) != set(fields):
            raise ValueError("Scalar record schema mismatch")
        (output / f"record_{i:03d}.json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("a100", "h100", "l40s", "a10g", "v100", "multi_gpu",
                                          "fsdp", "ddp", "quant_a100", "quant_h100", "quant_a10g",
                                          "heldout", "a100_training"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("scalars", type=Path)
    args = parser.parse_args()
    print(normalize(args.group, args.raw, args.scalars), "scalar records")
