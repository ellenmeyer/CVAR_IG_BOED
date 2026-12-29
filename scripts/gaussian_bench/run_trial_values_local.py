"""Run the trial-preserving study with local processes when MPI sockets are unavailable."""

import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "data" / "gaussian_bench" / "trial_values" / "logs"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("estimator", choices=("sq", "eig"))
    p.add_argument("--noise", type=float, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    script = HERE / ("SQ_reuse_saveSQ.py" if args.estimator == "sq"
                     else "EIG_reuse_saveEIG.py")
    processes = []
    for rank in range(args.workers):
        path = LOGS / f"{args.estimator}_noise={args.noise}_rank={rank:03d}.log"
        if path.exists():
            raise FileExistsError(path)
        handle = path.open("w")
        proc = subprocess.Popen([
            sys.executable, "-u", str(script), "--noise", str(args.noise),
            "--N", "500", "1000", "--trials", "1000", "--d-points", "101",
            "--local-rank", str(rank), "--local-size", str(args.workers)],
            stdout=handle, stderr=subprocess.STDOUT)
        processes.append((proc, handle, path))
    errors = []
    for proc, handle, path in processes:
        code = proc.wait()
        handle.close()
        if code:
            errors.append((code, path))
        print(f"worker log {path}: exit {code}", flush=True)
    if errors:
        raise RuntimeError(f"Failed workers: {errors}")


if __name__ == "__main__":
    main()
