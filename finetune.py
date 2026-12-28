"""Compare FP32, PTQ and QAT after the same 10 + 3 epoch training budget."""

import argparse
import csv
from pathlib import Path
from shutil import copy2
from statistics import mean, stdev
from time import sleep

import torch

import lowbit
from train import (CHECKPOINTS, MODELS, OUT, calibrate, convert, get_loaders, initialize,
                   prepare_ptq, prepare_qat, test, train, write_csv)

RUN = "fixed_13_epochs"
INT4_RUN = "fixed_13_epochs_int4"
INT6_RUN = "fixed_13_epochs_int6"
RUNS = {4: INT4_RUN, 6: INT6_RUN, 8: RUN}
SEEDS = (0, 1, 2)
METHODS = ("fp32_ft", "ptq_ft", "qat_ft")


def wait_for_finetune(arch):
    """Wait for the final summary and the FP32 inputs needed by each low-bit run."""
    summary = OUT / RUN / arch / "summary.csv"
    weights = CHECKPOINTS / RUN / arch
    print(f"Waiting for {summary} and FP32 checkpoints (Ctrl+C to cancel)", flush=True)
    while True:
        if summary.is_file() and all(
            (weights / f"seed_{seed}" / name).is_file()
            for seed in SEEDS for name in ("fp32_epoch10.pt", "fp32_ft.pt")
        ):
            print(f"{MODELS[arch]} FP32 checkpoints ready", flush=True)
            return
        sleep(5)


def run_seed(arch, seed, loaders, *, bits=8):
    training, validation, calibration, testing = loaders
    relative = Path(arch) / f"seed_{seed}"
    run = RUNS[bits]
    logs, weights = OUT / run / relative, CHECKPOINTS / run / relative
    for folder in (logs, weights):
        folder.mkdir(parents=True, exist_ok=True)
    results = logs / "runs.csv"
    rows = {}
    if results.exists():
        with results.open(newline="") as file:
            for row in csv.DictReader(file):
                method = row["method"].lower()
                if method in METHODS and row["epoch"] == "13" and (weights / f"{method}.pt").exists():
                    rows[method] = row
    if len(rows) == len(METHODS):
        return [rows[m] for m in METHODS]

    print(f"{MODELS[arch]} | seed {seed} | W{bits}A{bits}", flush=True)
    base = initialize(architecture=arch, seed=seed)
    sampler = training.sampler.generator
    options = dict(val_loader=validation, patience=None, log_dir=logs)
    source = weights / "fp32_epoch10.pt"
    if bits in (4, 6):
        previous = CHECKPOINTS / RUN / relative
        if not source.exists() and (previous / source.name).exists():
            copy2(previous / source.name, source)
            if (previous / "fp32_ft.pt").exists():
                copy2(previous / "fp32_ft.pt", weights / "fp32_ft.pt")
        options["qat_eval"] = lambda net: lowbit.load(lowbit.pack(net, bits=bits), bits=bits)
    if not source.exists():
        train(training, base, epochs=10, seed=seed, name="fp32_1_10", lr=1e-3, **options)
        torch.save(dict(model=base.state_dict(), sampler=sampler.get_state()), source)

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)

    def fine_tune(method):
        base.load_state_dict(checkpoint["model"])
        sampler.set_state(checkpoint["sampler"])
        model = base
        if method == "qat_ft":
            model = prepare_qat(base) if bits == 8 else lowbit.prepare(base, qat=True, bits=bits)
        print(f"{method.upper()} | epochs 11-13", flush=True)
        train(training, model, epochs=3, seed=None, name=f"{method}_11_13", lr=1e-4, **options)
        return model

    def evaluate(method, model):
        if method == "fp32_ft":
            state = model.state_dict()
        elif bits in (4, 6):
            state = lowbit.pack(model, bits=bits)
            model = lowbit.load(state, bits=bits)
        else:
            model = convert(model)
            state = model.state_dict()
        correct, total = test(model, testing)
        path = weights / f"{method}.pt"
        torch.save(state, path)
        rows[method] = dict(model=MODELS[arch], seed=seed, method=method.upper(), epoch=13,
                            correct=correct, total=total, accuracy=correct / total,
                            file_kb=path.stat().st_size / 1000)
        write_csv(results, [rows[m] for m in METHODS if m in rows])
        print(f"{method.upper()} | epoch 13 | test {correct / total:.2%}", flush=True)

    if "fp32_ft" not in rows:
        rows.pop("ptq_ft", None)
        if (weights / "fp32_ft.pt").exists():
            base.load_state_dict(torch.load(weights / "fp32_ft.pt", map_location="cpu", weights_only=True))
            evaluate("fp32_ft", base)
        else:
            evaluate("fp32_ft", fine_tune("fp32_ft"))
    if "ptq_ft" not in rows:
        base.load_state_dict(torch.load(weights / "fp32_ft.pt", map_location="cpu", weights_only=True))
        observed = prepare_ptq(base.eval()) if bits == 8 else lowbit.prepare(base.eval(), qat=False, bits=bits)
        calibrate(observed, calibration)
        evaluate("ptq_ft", observed)
    if "qat_ft" not in rows:
        evaluate("qat_ft", fine_tune("qat_ft"))
    return [rows[m] for m in METHODS]


def main(bits=8):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    if bits in (4, 6):
        parser.add_argument("--wait-for-finetune", action="store_true",
                            help=f"Wait for finetune.py to finish before starting INT{bits}")
    args = parser.parse_args()
    architectures = list(MODELS) if args.model == "all" else [args.model]
    if bits in (4, 6) and args.wait_for_finetune:
        for arch in architectures:
            wait_for_finetune(arch)
    torch.set_num_threads(6)
    if bits in (4, 6):
        print(f"W{bits}A{bits} reference | packed {bits}-bit weights | {1 << bits}-level activations | FP32 arithmetic")
    loaders = get_loaders(batch_size=128, validation=True)
    for arch in architectures:
        rows = [row for seed in SEEDS for row in run_seed(arch, seed, loaders, bits=bits)]
        summary = []
        for method in METHODS:
            scores = [100 * float(r["accuracy"]) for r in rows if r["method"] == method.upper()]
            summary.append(dict(model=MODELS[arch], method=method.upper(), n=len(scores),
                                mean_accuracy_pct=mean(scores), sd_accuracy_pp=stdev(scores)))
            print(f"{MODELS[arch]} {method.upper()} {mean(scores):.3f} +/- {stdev(scores):.3f}%")
        write_csv(OUT / RUNS[bits] / arch / "summary.csv", summary)


if __name__ == "__main__":
    main()
