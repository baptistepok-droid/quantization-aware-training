"""Print the poster and STE ablation results from saved CSVs without training."""

import csv
from statistics import mean

from plot_precision import ROOT, means


def ablation_score(arch, bits, method, ste):
    folder = ROOT / "results/cifar10" / f"ablation_{method}" / f"int{bits}" / arch
    rows = []
    for seed in range(3):
        path = folder / f"seed_{seed}" / "paired.csv"
        if not path.exists():
            continue
        with path.open(newline="") as file:
            row, = csv.DictReader(file)
        if (int(row["seed"]), int(row["bits"]), int(row["epoch"]), int(row["total"])) != (
                seed, bits, 13, 10000):
            raise ValueError(f"Incompatible result in {path}")
        rows.append(row)
    if len(rows) < 3:
        return f"{len(rows)}/3 seeds"
    if abs(mean(float(r["ste_pct"]) for r in rows) - ste) > 1e-6:
        raise ValueError(f"STE baseline mismatch in {folder}")
    score = mean(float(r[f"{method}_pct"]) for r in rows)
    return f"{score:.2f}"


def main():
    print("CIFAR-10 test accuracy (%) and serialized size (kB), seeds 0, 1, 2")
    print("Model   Format      kB    FP32     PTQ     QAT/STE      Smooth      Hybrid")
    for arch, name in (("miniunet", "U-Net"), ("simple", "MLP")):
        acc, kb = means(arch), means(arch, file_size=True)
        print(f"{name:<7} FP32  {kb[0]:7,.0f} {acc[0]:7.2f}")
        for bits, i in ((8, 1), (6, 3), (4, 5)):
            ste = acc[i + 1]
            smooth = ablation_score(arch, bits, "smooth", ste)
            hybrid = ablation_score(arch, bits, "hybrid", ste)
            print(f"{name:<7} INT{bits}  {kb[i]:7,.0f} {'-':>7} {acc[i]:7.2f} {ste:11.2f}"
                  f" {smooth:>11} {hybrid:>11}")


if __name__ == "__main__":
    main()
