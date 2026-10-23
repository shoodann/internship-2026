"""Plot saved empirical activation distributions and norms without loading a model. Coordinates are activation values, not vocabulary probabilities; matching norms does not imply matching distributions."""

import argparse
import csv
from pathlib import Path

import numpy as np


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(root.glob("item-*.npz"))
    if not files:
        raise RuntimeError(f"No latent activation files in {root}")
    reference = np.load(root / "input_reference.npz")["input_embedding"]
    stages = {"input_embedding": reference}
    for key in ("raw_hidden", "matrix_output", "aligned"):
        stages[key] = np.concatenate([np.load(path)[key] for path in files])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    rows = []
    for name, values in stages.items():
        flat = np.sort(values.ravel())
        take = np.linspace(0, len(flat)-1, min(20000, len(flat))).astype(int)
        axes[0].plot(flat[take], (take+1)/len(flat), label=name)
        q = np.linspace(.001, .999, 300)
        axes[1].plot(q, np.quantile(flat, q), label=name)
        norms = np.linalg.norm(values, axis=-1)
        axes[2].plot(np.sort(norms), np.arange(1, len(norms)+1)/len(norms), label=name)
        rows.append(dict(stage=name, vectors=len(values), mean=float(values.mean()), std=float(values.std()), variance=float(values.var()), mean_l2=float(norms.mean()), p01=float(np.quantile(flat,.01)), p99=float(np.quantile(flat,.99))))
    axes[0].set(xlabel="Activation value (symlog)", ylabel="Empirical CDF", title="Coordinate distributions")
    axes[0].set_xscale("symlog", linthresh=.01)
    axes[1].set(xlabel="Quantile", ylabel="Activation value (symlog)", title="Quantile comparison")
    axes[1].set_yscale("symlog", linthresh=.01)
    axes[2].set(xlabel="Vector L2 norm (log)", ylabel="Empirical CDF", title="Norm distributions")
    axes[2].set_xscale("log")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(root / "alignment_distributions.png", dpi=180)
    plt.close(fig)
    with (root / "alignment_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Alignment figure and statistics saved: {root.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    plot(parser.parse_args().input)


if __name__ == "__main__":
    main()
