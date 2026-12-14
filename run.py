"""
Punto de entrada único.

    python run.py --algo {bb,geo,sa,all} --instance instances/city_N10.json [--seed 1] [--time-limit 30]

Escribe la frontera aproximada en results/<instancia>_<algo>.json y la imprime.
"""
from __future__ import annotations

import argparse
import os
import time

from common.model import load_instance, save_front
from exact_bb.solver import solve as solve_bb
from geo_heuristic.solver import solve as solve_geo
from metaheuristic.solver import solve as solve_sa

ALGOS = {"bb": solve_bb, "geo": solve_geo, "sa": solve_sa}


def main() -> None:
    ap = argparse.ArgumentParser(description="Rutas multiobjetivo de drones")
    ap.add_argument("--algo", choices=list(ALGOS) + ["all"], default="all")
    ap.add_argument("--instance", required=True, help="fichero .json de instancia")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--time-limit", type=float, default=30.0, help="sólo B&B (s)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    inst = load_instance(a.instance)
    os.makedirs(a.out, exist_ok=True)
    for name in (ALGOS if a.algo == "all" else [a.algo]):
        t = time.perf_counter()
        res = ALGOS[name](inst, seed=a.seed, time_limit=a.time_limit)
        el = time.perf_counter() - t
        front = res.pop("front")
        path = os.path.join(a.out, f"{inst.name}_{name}.json")
        save_front(path, name, inst, front, {"time_s": el, **res})
        print(f"\n[{name}] {inst.name}: {len(front)} soluciones no dominadas en {el:.2f} s -> {path}")
        print(f"  {'dist (km)':>10} {'riesgo':>8} {'recargas':>8}")
        for f, _ in front:
            print(f"  {f[0]:10.2f} {f[1]:8.2f} {f[2]:8d}")


if __name__ == "__main__":
    main()
