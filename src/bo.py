import numpy as np
from skopt import gp_minimize
from skopt.space import Real
from skopt.learning import GaussianProcessRegressor
from skopt.learning.gaussian_process.kernels import Matern
from skopt.optimizer import Optimizer
import warnings
from src.oed2 import Experiment
warnings.filterwarnings("ignore")


def run_bayesian_optimization(
    experiment: "Experiment",
    alpha: float,
    N: int,
    bounds_1d: tuple | None = None,
    bounds_2d: tuple | None = None,
    n_calls: int = 30,
    n_initial_points: int = 5,
    kappa: float = 2.576,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Maximize experiment.SQ(alpha, N, d) using Bayesian Optimization
    with a Matérn-2.5 kernel and UCB acquisition function.

    SQ is treated as a DETERMINISTIC function (common random samples
    ensure no stochasticity for fixed seed), so the GP interpolates
    exactly rather than smoothing with observation noise.

    Parameters
    ----------
    experiment       : An instance of Experiment from your module.
    alpha            : Risk parameter passed to SQ.
    N                : Number of samples passed to SQ.
    bounds_1d        : Tuple (low, high) for 1D search. None to skip.
    bounds_2d        : Tuple ((lo1,hi1),(lo2,hi2)) for 2D. None to skip.
    n_calls          : Total BO iterations (including initial random).
    n_initial_points : Random evaluations before GP is fit.
    kappa            : UCB exploration parameter. Higher = more exploration.
    random_state     : Reproducibility seed for BO (not for SQ).
    verbose          : Print each evaluation.

    Returns
    -------
    dict with keys '1d' and/or '2d', each containing:
        'best_d'        : best design point found
        'best_sq'       : best SQ value found
        'all_d'         : all evaluated design points
        'all_sq'        : all SQ values evaluated
        'skopt_result'  : raw skopt OptimizeResult
    """

    # ------------------------------------------------------------------ #
    #  Matérn-2.5 kernel                                                  #
    #  - length_scale_bounds wide enough to adapt to your problem scale   #
    #  - nu=2.5 gives once-differentiable sample paths                    #
    # ------------------------------------------------------------------ #
    matern_kernel = Matern(
        length_scale=2.0,
        length_scale_bounds=(1e-2, 1e2),
        nu=2.5,
    )

    # ------------------------------------------------------------------ #
    #  GP with near-zero alpha: SQ is deterministic under CRN, so we     #
    #  interpolate exactly. alpha=1e-10 is pure numerical jitter to keep  #
    #  the Cholesky factorization stable — not modelling observation noise #
    # ------------------------------------------------------------------ #
    gpr = GaussianProcessRegressor(
        kernel=matern_kernel,
        alpha=1e-10,              # deterministic: no observation noise term
        normalize_y=True,         # stabilises GP fitting across value scales
        n_restarts_optimizer=5,   # avoid poor kernel hyperparameter fits
    )

    results = {}

    # ================================================================== #
    #  HELPER: build objective closure (skopt minimizes, so negate SQ)   #
    # ================================================================== #
    def make_objective(dim: int):
        def objective(d_list):
            if dim == 1:
                d = float(d_list[0])
            else:
                d = np.array(d_list, dtype=float)   # shape (2,)

            sq_val = experiment.SQ(alpha, N, d)

            if verbose:
                label = f"{d:.6f}" if dim == 1 else f"[{d[0]:.4f}, {d[1]:.4f}]"
                print(f"  d={label}  →  SQ={sq_val:.6f}")

            return -sq_val   # negate: skopt minimizes

        return objective

    # ================================================================== #
    #  1-D OPTIMIZATION                                                   #
    # ================================================================== #
    if bounds_1d is not None:
        print("\n" + "=" * 55)
        print("  1-D Bayesian Optimization")
        print(f"  Search space : d ∈ [{bounds_1d[0]}, {bounds_1d[1]}]")
        print(f"  Iterations   : {n_calls}  (initial random: {n_initial_points})")
        print(f"  Kernel       : Matérn ν=2.5  |  UCB κ={kappa}")
        print(f"  Noise model  : deterministic (CRN) — interpolating GP")
        print("=" * 55)
        
        result_1d = gp_minimize(
            func=make_objective(dim=1),
            dimensions=[Real(bounds_1d[0], bounds_1d[1], name="d")],
            base_estimator=gpr,
            acq_func="LCB",
            kappa=kappa,              # <-- top-level argument, version-safe
            n_calls=n_calls,
            n_initial_points=n_initial_points,
            noise=1e-10,
            random_state=random_state,
            verbose=False,
)

        best_d_1d  = float(result_1d.x[0])
        best_sq_1d = -result_1d.fun

        print(f"\n  ✓ Best d  = {best_d_1d:.6f}")
        print(f"  ✓ Best SQ = {best_sq_1d:.6f}")

        results["1d"] = {
            "best_d":       best_d_1d,
            "best_sq":      best_sq_1d,
            "all_d": np.array([float(x[0]) for x in result_1d.x_iters]),
            "all_sq": np.array([-float(y) for y in result_1d.func_vals]),
            "skopt_result": result_1d,
        }

    # ================================================================== #
    #  2-D OPTIMIZATION                                                   #
    # ================================================================== #
    if bounds_2d is not None:
        (lo1, hi1), (lo2, hi2) = bounds_2d

        print("\n" + "=" * 55)
        print("  2-D Bayesian Optimization")
        print(f"  Search space : d₁ ∈ [{lo1}, {hi1}],  d₂ ∈ [{lo2}, {hi2}]")
        print(f"  Iterations   : {n_calls}  (initial random: {n_initial_points})")
        print(f"  Kernel       : Matérn ν=2.5  |  UCB κ={kappa}")
        print(f"  Noise model  : deterministic (CRN) — interpolating GP")
        print("=" * 55)

        result_2d = gp_minimize(
        func=make_objective(dim=2),
        dimensions=[
            Real(lo1, hi1, name="d1"),
            Real(lo2, hi2, name="d2"),
        ],
        base_estimator=gpr,
        acq_func="LCB",
        kappa=kappa,              # <-- top-level argument, version-safe
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        noise=1e-10,
        random_state=random_state,
        verbose=False,
        )

        best_d_2d  = result_2d.x          # [d1, d2]
        best_sq_2d = -result_2d.fun

        print(f"\n  ✓ Best d  = [{best_d_2d[0]:.6f}, {best_d_2d[1]:.6f}]")
        print(f"  ✓ Best SQ = {best_sq_2d:.6f}")

        results["2d"] = {
            "best_d":       best_d_2d,
            "best_sq":      best_sq_2d,
            "all_d":        result_2d.x_iters,
            "all_sq":       [-y for y in result_2d.func_vals],
            "skopt_result": result_2d,
        }

    return results


# ====================================================================== #
#  CONVERGENCE PLOT                                                       #
# ====================================================================== #

def plot_convergence(results: dict, alpha):
    """Plot running-best SQ over BO iterations."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 4))
    if len(results) == 1:
        axes = [axes]

    for ax, (key, res) in zip(axes, results.items()):
        sq_vals     = np.array(res["all_sq"])
        best_so_far = np.maximum.accumulate(sq_vals)

        ax.plot(sq_vals,      "o--", alpha=0.5, label=r"$U_{\alpha}$ at each step")
        ax.plot(best_so_far,  "r-",  linewidth=2, label=r"Best $U_{\alpha}$ so far")
        ax.set_xlabel("BO Iteration")
        ax.set_ylabel(r"$U_{\alpha}$ value")
        ax.set_title(r"Convergence, $\alpha = %.2f$" %alpha)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


#BUILDING STUFF

# ====================================================================== #
#  BUILDING UTILITIES                                                     #
# ====================================================================== #

def load_buildings(building_num: int) -> np.ndarray:
    """
    Load building rectangles for a given building set index.
    Each row is [x_min, y_min, x_max, y_max].
    """
    with open(f'./buildings(1)/buildings_{building_num} (1).txt') as f:
        lines = f.readlines()[1:]  # skip header
    buildings = [[float(b) for b in line.split()] for line in lines]
    return np.array(buildings)


def is_in_building(d: np.ndarray, buildings: np.ndarray) -> bool:
    """
    Check if point d=[x, y] falls inside any building rectangle.
    Buildings format: [x_min, y_min, x_max, y_max].
    """
    x, y = d[0], d[1]
    for b in buildings:
        if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
            return True
    return False


def sample_valid_points(
    buildings: np.ndarray,
    bounds_2d: tuple,
    n: int,
    rng: np.random.Generator,
) -> list:
    """
    Sample n points uniformly at random that lie outside all buildings.
    """
    (lo1, hi1), (lo2, hi2) = bounds_2d
    points = []
    while len(points) < n:
        candidate = [rng.uniform(lo1, hi1), rng.uniform(lo2, hi2)]
        if not is_in_building(np.array(candidate), buildings):
            points.append(candidate)
    return points


def make_building_constraint(buildings: np.ndarray):
    """
    Returns a constraint function compatible with skopt's space_constraint
    parameter. Returns True if a point is VALID (outside all buildings).

    skopt's space_constraint expects a callable that takes a 2D array of
    points (n_points, n_dims) and returns a boolean array of shape (n_points,).
    """
    def constraint(X):
        X = np.atleast_2d(X)
        valid = np.ones(len(X), dtype=bool)
        for i, point in enumerate(X):
            valid[i] = not is_in_building(point, buildings)
        return valid
    return constraint


# ====================================================================== #
#  BUILDING-AWARE ACQUISITION                                             #
# ====================================================================== #

def get_valid_next_point(
    optimizer: Optimizer,
    buildings: np.ndarray,
    bounds_2d: tuple,
    kappa: float,
    n_candidates: int = 10000,
    rng: np.random.Generator = None,
) -> list:
    """
    Score n_candidates valid points (outside all buildings) via the GP
    surrogate using UCB, and return the best.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Sample large pool of valid candidates (all outside buildings)
    valid_candidates = sample_valid_points(buildings, bounds_2d, n_candidates, rng)
    # Uniform random draws almost never land exactly on a domain edge. Include
    # edge points so optima on the boundary can be proposed by the GP.
    (lo1, hi1), (lo2, hi2) = bounds_2d
    edge_x = np.linspace(lo1, hi1, 101)
    edge_y = np.linspace(lo2, hi2, 101)
    edge_points = ([[x, lo2] for x in edge_x] +
                   [[x, hi2] for x in edge_x] +
                   [[lo1, y] for y in edge_y] +
                   [[hi1, y] for y in edge_y])
    valid_candidates.extend(
        point for point in edge_points
        if not is_in_building(np.asarray(point), buildings)
    )

    # Access the fitted GP model — attribute name varies by skopt version:
    # try _gp first, then fall back to models[-1]
    if hasattr(optimizer, '_gp'):
        gp_model = optimizer._gp
    elif hasattr(optimizer, 'models') and len(optimizer.models) > 0:
        gp_model = optimizer.models[-1]
    else:
        raise AttributeError(
            "Cannot find fitted GP model on optimizer. "
            f"Available attributes: {[a for a in dir(optimizer) if not a.startswith('__')]}"
        )

    # Score via GP surrogate: LCB on -SQ ≡ UCB on SQ
    means, stds = gp_model.predict(valid_candidates, return_std=True)
    lcb_scores  = means - kappa * stds

    best_idx = int(np.argmin(lcb_scores))
    return valid_candidates[best_idx]



# ====================================================================== #
#  2-D BAYESIAN OPTIMIZATION (BUILDING-AWARE)                            #
# ====================================================================== #

def run_bayesian_optimization_2d(
    experiment,
    al: float,
    N: int,
    bounds_2d: tuple,
    building_num: int | None = None,
    n_calls: int = 30,
    n_initial_points: int = 8,
    kappa: float = 2.576,
    n_candidates: int = 10000,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Maximize experiment.SQ(alpha, N, d) over a 2D domain, optionally
    avoiding rectangular building regions.

    Building constraints are enforced by ONLY ever proposing and
    evaluating points outside buildings. The GP surrogate never sees
    building-interior values, so predictions near building boundaries
    are never distorted — high-value regions adjacent to buildings
    are found correctly.

    Parameters
    ----------
    experiment       : Experiment instance.
    al            : Risk parameter for SQ.
    N                : Sample count for SQ.
    bounds_2d        : ((lo1,hi1),(lo2,hi2)) search bounds.
    building_num     : Building set index to load. None = no buildings.
    n_calls          : Total evaluations (initial random + BO iterations).
    n_initial_points : Random valid evaluations before GP fitting starts.
    kappa            : UCB exploration parameter.
    n_candidates     : Valid random candidates scored per BO iteration.
    random_state     : Reproducibility seed.
    verbose          : Print each evaluation.
    """
    rng = np.random.default_rng(random_state)
    (lo1, hi1), (lo2, hi2) = bounds_2d

    # Load buildings if provided
    buildings = None
    if building_num is not None:
        buildings = load_buildings(building_num)

    matern_kernel = Matern(
        length_scale=1.0,
        length_scale_bounds=(1e-2, 1e2),
        nu=2.5,
    )
    gpr = GaussianProcessRegressor(
        kernel=matern_kernel,
        alpha=1e-10,
        normalize_y=True,
        n_restarts_optimizer=5,
    )

    # n_initial_points=0 because we handle initial sampling manually
    # to guarantee all starting points are outside buildings
    optimizer = Optimizer(
        dimensions=[
            Real(lo1, hi1, name="d1"),
            Real(lo2, hi2, name="d2"),
        ],
        base_estimator=gpr,
        acq_func="LCB",
        acq_func_kwargs={"kappa": kappa},   # <-- correct for your version
        n_initial_points=0,
        random_state=random_state,
    )

    print("\n" + "=" * 55)
    print("  2-D Bayesian Optimization (building-aware)")
    print(f"  Search space : d₁ ∈ [{lo1}, {hi1}],  d₂ ∈ [{lo2}, {hi2}]")
    print(f"  Iterations   : {n_calls}  (initial random: {n_initial_points})")
    print(f"  Kernel       : Matérn ν=2.5  |  UCB κ={kappa}")
    print(f"  Noise model  : deterministic (CRN) — interpolating GP")
    print(f"  Candidates/iter : {n_candidates}")
    if buildings is not None:
        print(f"  Buildings    : {len(buildings)} exclusion zones (never evaluated)")
    print("=" * 55)

    all_d  = []
    all_sq = []

    # ================================================================== #
    #  PHASE 1: Random valid initial points                               #
    # ================================================================== #
    if buildings is not None:
        initial_points = sample_valid_points(
            buildings, bounds_2d, n_initial_points, rng
        )
    else:
        initial_points = [
            [rng.uniform(lo1, hi1), rng.uniform(lo2, hi2)]
            for _ in range(n_initial_points)
        ]

    print(f"\n  Phase 1: {n_initial_points} random initial evaluations")
    for i, d_list in enumerate(initial_points):
        d      = np.array(d_list)
        sq_val = experiment.SQ(al, N, d)

        all_d.append(d_list)
        all_sq.append(sq_val)

        if verbose:
            print(f"  [{i+1:3d}/{n_calls}]  "
                  f"d=[{d[0]:.4f}, {d[1]:.4f}]  →  SQ={sq_val:.6f}")

    # Fit the surrogate once after the initial design, rather than refitting
    # after every initial point when its predictions are not yet used.
    optimizer.tell(all_d, [-value for value in all_sq])

    # ================================================================== #
    #  PHASE 2: BO iterations with building-aware candidate selection     #
    # ================================================================== #
    n_bo_iters = n_calls - n_initial_points
    print(f"\n  Phase 2: {n_bo_iters} BO iterations (UCB, building-aware)")

    for i in range(n_bo_iters):
        if buildings is not None:
            next_d = get_valid_next_point(
                optimizer=optimizer,
                buildings=buildings,
                bounds_2d=bounds_2d,
                kappa=kappa,
                n_candidates=n_candidates,
                rng=rng,
            )
        else:
            next_d = optimizer.ask()

        d      = np.array(next_d)
        sq_val = experiment.SQ(al, N, d)

        all_d.append(next_d)
        all_sq.append(sq_val)
        optimizer.tell(next_d, -sq_val)

        if verbose:
            iter_num = n_initial_points + i + 1
            print(f"  [{iter_num:3d}/{n_calls}]  "
                  f"d=[{d[0]:.4f}, {d[1]:.4f}]  →  SQ={sq_val:.6f}")

    # ================================================================== #
    #  Results                                                            #
    # ================================================================== #
    best_idx = int(np.argmax(all_sq))
    best_d   = all_d[best_idx]
    best_sq  = all_sq[best_idx]

    print(f"\n  ✓ Best d  = [{best_d[0]:.6f}, {best_d[1]:.6f}]")
    print(f"  ✓ Best SQ = {best_sq:.6f}")

    return {
        "best_d":    best_d,
        "best_sq":   best_sq,
        "all_d":     all_d,
        "all_sq":    all_sq,
        "optimizer": optimizer,
        "buildings": buildings,
    }

# ====================================================================== #
#  CONVERGENCE + SPATIAL PLOT                                             #
# ====================================================================== #

def plot_results_2d(results: dict, alpha):
    """
    Plot convergence and spatial distribution of evaluated points,
    with buildings drawn as grey rectangles.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.lines import Line2D

    buildings = results.get("buildings", None)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Convergence ------------------------------------------------- #
    sq_vals     = np.array(results["all_sq"])
    best_so_far = np.maximum.accumulate(sq_vals)

    ax1.plot(sq_vals,      "o--", alpha=0.5, label="SQ at each step")
    ax1.plot(best_so_far,  "r-",  linewidth=2, label="Best SQ so far")
    ax1.set_xlabel("BO Iteration")
    ax1.set_ylabel("SQ value")
    ax1.set_title("Convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Spatial ----------------------------------------------------- #
    all_d  = np.array(results["all_d"])
    all_sq = np.array(results["all_sq"])

    sc = ax2.scatter(
        all_d[:, 0], all_d[:, 1],
        c=all_sq, cmap="viridis", s=60, zorder=3,
    )
    plt.colorbar(sc, ax=ax2, label="SQ value")

    # Mark best point
    bd = results["best_d"]
    ax2.scatter(
        bd[0], bd[1], c="red", s=150,
        marker="*", zorder=5, label="Best d",
    )

    # Draw buildings as grey rectangles
    legend_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="red",
               markersize=12, label="Best d"),
    ]

    if buildings is not None:
        for b in buildings:
            rect = patches.Rectangle(
                (b[0], b[1]),
                b[2] - b[0],
                b[3] - b[1],
                linewidth=1,
                edgecolor="black",
                facecolor="grey",
                alpha=0.5,
                zorder=2,
            )
            ax2.add_patch(rect)

        # Use a Rectangle as the legend handle for buildings — 
        # this works correctly unlike patches.Patch base class
        legend_handles.append(
            patches.Rectangle(
                (0, 0), 1, 1,
                facecolor="grey",
                edgecolor="black",
                alpha=0.5,
                label="Buildings",
            )
        )

    ax2.legend(handles=legend_handles)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("d₁")
    ax2.set_ylabel("d₂")
    ax2.set_title("Evaluated Points")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig
