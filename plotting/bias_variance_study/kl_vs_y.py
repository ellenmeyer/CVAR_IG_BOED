"""Plot analytical and estimated linear Gaussian KL against fixed y."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def plot_kl_vs_y(data_path, save_path):
    with np.load(data_path) as data:
        y = data["y_values"]
        analytical = data["analytical"]
        means = data["means"]
        variances = data["variances"]
        d, noise = float(data["d"]), float(data["noise"])
        M, L, trials = int(data["M"]), int(data["L"]), int(data["trials"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(y, analytical, color="black", linestyle=":", linewidth=2.5,
            label="Analytical KL", zorder=4)
    for index, (label, color) in enumerate((("Some reuse", "tab:blue"),
                                            ("No reuse ratio", "tab:orange"))):
        mean = means[:, index]
        two_std = 2 * np.sqrt(np.maximum(variances[:, index], 0))
        ax.plot(y, mean, color=color, linewidth=2, label=label)
        ax.fill_between(y, mean - two_std, mean + two_std,
                        color=color, alpha=0.2, label=f"{label} ±2 std")
    ax.set(xlabel="Observation y", ylabel="Utility (KL divergence)",
           title=f"Linear Gaussian KL vs y | d={d:g}, noise variance={noise:g}\n"
                 f"M={M}, L={L}, trials={trials}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300)
    print(f"Saved {save_path}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M", type=int, nargs="+", default=[500, 1000, 5000, 10000])
    parser.add_argument("--d", type=float, default=3.0)
    parser.add_argument("--noise", type=float, default=0.5)
    args = parser.parse_args()
    for M in args.M:
        name = f"kl_vs_y_M={M}_d={args.d}_noise={args.noise}"
        data_path = ROOT / "data" / "bias_variance_study" / f"{name}.npz"
        save_path = ROOT / "plots" / "bias_variance_study" / f"{name}.png"
        plot_kl_vs_y(data_path, save_path)
    plt.show()


if __name__ == "__main__":
    main()
