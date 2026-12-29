"""Refresh the SQ plots for every saved N with the newer reuse2 method.

The paper plotting scripts already handle both the old four-method archives
and the new five-method archives. Point them at plots/new_bias_variance and
include every saved sample size without changing those existing scripts.
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plotting.scripts.new_bias_variance import plot_sq_b_v_reuse_alpha_N as versus_N
from plotting.scripts.new_bias_variance import plot_sq_b_v_reuse_N_alpha as versus_alpha


def main():
    output = ROOT / "plots" / "new_bias_variance"
    for module in (versus_N, versus_alpha):
        module.MIN_N = 0
        module.PLOT_DIR = output
        module.main()


if __name__ == "__main__":
    main()
