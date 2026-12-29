import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "buildings"
)


SAVE_DIR = os.path.join(
    BASE_DIR,
    "plots",
    "buildings"
)

os.makedirs(SAVE_DIR, exist_ok=True)

sys.path.append(BASE_DIR)


# ---------------------------------------------------------
# Load Building results
# ---------------------------------------------------------
def load_data(b_idx, noise, N, grid, Xsm, Ysm, Dsm):

    fname = (
        f"post_var_building={b_idx}"
        f"sym={Xsm},{Ysm},{Dsm}"
        f"_noise={noise}"
        f"_samples={N}"
        f"_grid_num={grid}"
        f".npz"
    )

    path = os.path.join(DATA_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing DATA file:\n{path}"
        )

    data = np.load(path)
    
    grid_num = data["sq"].shape[1]
    print(grid_num)
    design_x = np.linspace(0, 1, grid_num)
    design_y = design_x
    Xfull,Yfull = np.meshgrid(design_x,design_y)

    return {
        "sq": data["sq"],
        "alphas": data["alphas"],
        "grid_num": grid_num,
        "Xfull": Xfull,
        "Yfull": Yfull
    }


# ---------------------------------------------------------
# Read in Buildings
# ---------------------------------------------------------
def mask_buildings(sq, b_idx, Xfull, Yfull):
    buildings = open(f'./buildings(1)/buildings_{b_idx} (1).txt')
    buildings = buildings.readlines()[1:]
    buildings = [[float(b) for b in building.split()] for building in buildings]
    buildings = np.array(buildings)
    for b in buildings:
        #print(b[0], b[1], b[2], b[3])
        mask = (Xfull >= b[0]) & (Xfull <= b[2]) & (Yfull >= b[1]) & (Yfull <= b[3])
        sq[mask,:] = np.nan
    return sq

# -----------------------------------------------------
# Plot
# -----------------------------------------------------
def plot_building(alphas, sq, Xfull, Yfull, b_idx, samples, noise, Xsm, Ysm, Dsm):
    for j, a in enumerate(alphas):
        plt.figure()
        plt.title(r'Superquantile Risk $\alpha= $ %f' % a)
        #print(sq)
        plt.contourf(Xfull,Yfull, sq[:,:, j],levels = 50, corner_mask = False)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.colorbar()
        
        save_path = os.path.join(
        SAVE_DIR,
        f"post_var_building={b_idx},alpha={a},samples={samples},noise={noise},{Xsm},{Ysm},{Dsm}.png"
        )
        plt.savefig(
            save_path,
            dpi=300
        )
        print(f"Saved:\n{save_path}") 

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--noise",
        type=float,
        required=True
    )
    parser.add_argument(
            "--N",
            type=int,
            required=True
    )
    parser.add_argument(
            "--b",
            type=int,
            required=True
    )
    parser.add_argument("--grid",type=int, required=True)
    parser.add_argument("--Xsm",action='store_true')
    parser.add_argument("--Ysm",action='store_true')
    parser.add_argument("--Dsm",action='store_true')

    args = parser.parse_args()

    results = load_data(args.b, args.noise, args.N, args.grid, args.Xsm, args.Ysm, args.Dsm)

    sq = mask_buildings(results["sq"], args.b, results["Xfull"], results["Yfull"])
    
    plot_building(results["alphas"], sq, results["Xfull"], results["Yfull"], args.b, args.N, args.noise, args.Xsm, args.Ysm, args.Dsm)

    plt.show()


if __name__ == "__main__":
    main()