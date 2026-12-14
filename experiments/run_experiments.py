"""
Batería de experimentos.

Para cada instancia y algoritmo:
  * 5 réplicas (semillas 1..5) midiendo tiempo de pared,
  * 1 ejecución adicional con tracemalloc para la memoria pico (tracemalloc
    ralentiza Python, por eso no se mezcla con la medida de tiempo),
  * se guardan todas las fronteras en results/raw.json.

    python -m experiments.run_experiments [--time-limit 30] [--reps 5]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.model import load_instance  # noqa: E402
from exact_bb.solver import solve as solve_bb  # noqa: E402
from geo_heuristic.solver import solve as solve_geo  # noqa: E402
from metaheuristic.solver import solve as solve_sa  # noqa: E402

ALGOS = {"bb": solve_bb, "geo": solve_geo, "sa": solve_sa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--instances", default="instances/city_N*.json")
    ap.add_argument("--out", default="results/raw.json")
    a = ap.parse_args()
    files = sorted(glob.glob(a.instances), key=lambda p: int(p.split("N")[-1].split(".")[0]))
    raw = []
    for path in files:
        inst = load_instance(path)
        for name, fn in ALGOS.items():
            for rep in range(1, a.reps + 1):
                t = time.perf_counter()
                res = fn(inst, seed=rep, time_limit=a.time_limit)
                el = time.perf_counter() - t
                front = [list(f) for f, _ in res.pop("front")]
                raw.append({"instance": inst.name, "n": inst.n, "algo": name, "seed": rep,
                            "time_s": el, "front": front,
                            "meta": {k: v for k, v in res.items()}})
                print(f"{inst.name:10s} {name:4s} rep{rep} {el:8.3f}s |F|={len(front)}", flush=True)
            tracemalloc.start()
            fn(inst, seed=1, time_limit=a.time_limit)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            raw.append({"instance": inst.name, "n": inst.n, "algo": name, "memory_peak_kb": peak / 1024})
            print(f"{inst.name:10s} {name:4s} mem {peak / 1024:.1f} KiB", flush=True)
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(raw, f)


if __name__ == "__main__":
    main()
