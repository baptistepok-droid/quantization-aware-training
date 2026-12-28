"""Compare smooth or hybrid QAT to the saved INT4, INT6 and INT8 STE baselines."""

import argparse
import csv
from functools import cache
from math import tau
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.ao import quantization as aq

import lowbit
from finetune import RUNS, SEEDS
from train import (CHECKPOINTS, MODELS, OUT, convert, get_loaders, initialize,
                   prepare_qat, test, train, write_csv)


def smooth_round(u):
    """Two applications of g(u) = u - sin(2*pi*u)/(2*pi) sharpen each step."""
    for _ in range(2):
        u = u - torch.sin(tau * u) / tau
    return u


class SmoothFakeQuantize(aq.FakeQuantize):
    """Per-tensor smooth rounding during training, hard rounding at evaluation."""

    def hard_round(self, x):
        return torch.fake_quantize_per_tensor_affine(
            x, self.scale, self.zero_point, self.quant_min, self.quant_max)

    def forward(self, x):
        if not self.training:
            # INT8 conversion can re-observe fused weights until observers freeze.
            return super().forward(x)
        if self.observer_enabled[0]:
            self.activation_post_process(x.detach())
            scale, zero = self.calculate_qparams()
            self.scale.copy_(scale)
            self.zero_point.copy_(zero)
        if not self.fake_quant_enabled[0]:
            return x
        return self.training_round(x)

    def training_round(self, x):
        # The zero point is an integer. Shift the clipping limits into centered code units.
        u = (x / self.scale).clamp(self.quant_min - self.zero_point, self.quant_max - self.zero_point)
        return self.scale * smooth_round(u)


class HybridFakeQuantize(SmoothFakeQuantize):
    """Use the STE baseline's discrete forward values with the smooth surrogate gradient."""

    def training_round(self, x):
        hard = self.hard_round(x.detach())
        soft = super().training_round(x)
        # The term in parentheses is zero in the forward pass. Only soft carries a gradient.
        return hard + (soft - soft.detach())


QUANTIZERS = {"smooth": SmoothFakeQuantize, "hybrid": HybridFakeQuantize}


def prepare_ablation(model, bits, method):
    fake_quant = QUANTIZERS[method]
    if bits != 8:
        return lowbit.prepare(model, qat=True, bits=bits, fake_quant=fake_quant)

    # Match the STE baseline's default_qat_qconfig, changing only the rounding rule.
    config = aq.QConfig(
        activation=fake_quant.with_args(observer=aq.MovingAverageMinMaxObserver,
            dtype=torch.quint8, qscheme=torch.per_tensor_affine,
            quant_min=0, quant_max=255, reduce_range=True),
        weight=fake_quant.with_args(observer=aq.MovingAverageMinMaxObserver,
            dtype=torch.qint8, qscheme=torch.per_tensor_symmetric,
            quant_min=-128, quant_max=127, reduce_range=False),
    )
    return prepare_qat(model, qconfig=config)


@cache
def data_loaders():
    return get_loaders(batch_size=128, validation=True)


def run_seed(arch, bits, seed, loaders=None, method="smooth"):
    relative = Path(arch) / f"seed_{seed}"
    reference = Path(RUNS[bits]) / relative
    folder = Path(f"ablation_{method}") / f"int{bits}" / relative
    logs, weights = OUT / folder, CHECKPOINTS / folder
    result, target = logs / "paired.csv", weights / f"qat_{method}.pt"
    # paired.csv is written atomically after testing and saving the checkpoint.
    if result.exists():
        with result.open(newline="") as file:
            row, = csv.DictReader(file)
        if (row["model"], int(row["bits"]), int(row["seed"]), int(row["epoch"])) != (
                MODELS[arch], bits, seed, 13) or not row.get(f"{method}_pct"):
            raise ValueError(f"Incompatible result in {result}")
        print(f"{MODELS[arch]} | INT{bits} | seed {seed} | {method} already completed, skipping")
        return row

    training, validation, _, testing = data_loaders() if loaders is None else loaders
    with (OUT / reference / "runs.csv").open(newline="") as file:
        ste, = [r for r in csv.DictReader(file) if r["method"] == "QAT_FT"]
    if (ste["model"], int(ste["seed"]), int(ste["epoch"]), int(ste["total"])) != (
            MODELS[arch], seed, 13, len(testing.dataset)):
        raise ValueError(f"Incompatible STE baseline in {reference}")

    print(f"{MODELS[arch]} | W{bits}A{bits} | seed {seed} | {method} QAT, epochs 11-13", flush=True)
    checkpoint = torch.load(CHECKPOINTS / reference / "fp32_epoch10.pt",
                            map_location="cpu", weights_only=True)
    model = initialize(architecture=arch, seed=seed)
    model.load_state_dict(checkpoint["model"])
    training.sampler.generator.set_state(checkpoint["sampler"])
    model = prepare_ablation(model, bits, method)
    logs.mkdir(parents=True, exist_ok=True)
    train(training, model, epochs=3, lr=1e-4, seed=None, patience=None, val_loader=validation,
          name=f"qat_{method}_11_13", log_dir=logs,
          qat_eval=convert if bits == 8 else lambda net: lowbit.load(lowbit.pack(net, bits=bits), bits=bits))

    if bits == 8:
        deployed = convert(model)
        state = deployed.state_dict()
    else:
        state = lowbit.pack(model, bits=bits)
        deployed = lowbit.load(state, bits=bits)
    correct, total = test(deployed, testing)
    if total != int(ste["total"]):
        raise ValueError("Mismatched test set size")
    weights.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    baseline = int(ste["correct"])
    row = {"model": MODELS[arch], "bits": bits, "seed": seed, "epoch": 13, "total": total,
           "ste_correct": baseline, f"{method}_correct": correct, "ste_pct": 100 * baseline / total,
           f"{method}_pct": 100 * correct / total, "delta_pp": 100 * (correct - baseline) / total}
    write_csv(result, [row])
    print(f"STE {row['ste_pct']:.2f}% | {method} {100 * correct / total:.2f}% | "
          f"difference {row['delta_pp']:+.2f} pp", flush=True)
    return row


def compare_methods(arch, bits):
    """Join completed runs by seed, regardless of which variant finished first."""
    data = {}
    for method in QUANTIZERS:
        folder = OUT / f"ablation_{method}" / f"int{bits}" / arch
        if not (folder / "paired.csv").exists():
            return
        with (folder / "paired.csv").open(newline="") as file:
            data[method] = {int(r["seed"]): r for r in csv.DictReader(file)}
    rows = []
    for seed in SEEDS:
        smooth, hybrid = data["smooth"][seed], data["hybrid"][seed]
        if any(smooth[k] != hybrid[k] for k in ("model", "bits", "epoch", "total", "ste_correct")):
            raise ValueError(f"Unmatched runs for {arch}, INT{bits}, seed {seed}")
        rows.append(dict(model=MODELS[arch], bits=bits, seed=seed, ste_pct=hybrid["ste_pct"],
                         smooth_pct=smooth["smooth_pct"], hybrid_pct=hybrid["hybrid_pct"],
                         hybrid_minus_ste_pp=hybrid["delta_pp"],
                         hybrid_minus_smooth_pp=round(float(hybrid["hybrid_pct"]) - float(smooth["smooth_pct"]), 5)))
    write_csv(OUT / "ablation_hybrid" / f"int{bits}" / arch / "comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=[*QUANTIZERS, "both"], default="smooth")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all")
    parser.add_argument("--bits", type=int, choices=RUNS, nargs="+", default=list(RUNS))
    args = parser.parse_args()
    torch.set_num_threads(6)
    for method in QUANTIZERS if args.method == "both" else [args.method]:
        run_method(method, MODELS if args.model == "all" else [args.model], args.bits)


def run_method(method, architectures, precisions):
    for arch in architectures:
        for bits in precisions:
            rows = [run_seed(arch, bits, seed, method=method) for seed in SEEDS]
            folder = OUT / f"ablation_{method}" / f"int{bits}" / arch
            write_csv(folder / "paired.csv", rows)
            summary = dict(model=MODELS[arch], bits=bits, n=len(rows))
            for key in ("ste_pct", f"{method}_pct", "delta_pp"):
                values = [float(r[key]) for r in rows]
                summary[f"mean_{key}"] = mean(values)
                summary[f"sd_{key}"] = stdev(values)
            write_csv(folder / "summary.csv", [summary])
            compare_methods(arch, bits)
            average = summary[f"mean_{method}_pct"]
            print(f"{MODELS[arch]} INT{bits} | STE {summary['mean_ste_pct']:.2f}% | "
                  f"{method} {average:.2f}% | "
                  f"paired difference {summary['mean_delta_pp']:+.2f} ± {summary['sd_delta_pp']:.2f} pp")


if __name__ == "__main__":
    main()
