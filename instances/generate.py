"""
Generador reproducible de instancias.

    python -m instances.generate            # genera N = 10, 15, 20, 25

Mapa de 20 x 20 km con el hub en el centro, entre 3 y 5 polígonos no-fly
(convexos y no convexos), estaciones de recarga, zonas sensibles (colegios,
hospitales, zonas con mucha gente) y un viento constante que hace el consumo
asimétrico. La capacidad de batería se ajusta para que:
  (a) cualquier tramo estación -> destino + reserva sea factible, y
  (b) un circuito razonable necesite 2-4 recargas, de modo que el tercer
      objetivo sí entre en conflicto con los otros dos.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.geometry import inflate_polygon, point_in_polygon, segment_blocked  # noqa: E402
from common.model import load_instance  # noqa: E402

SIZE = 20.0
HUB = (10.0, 10.0)


def random_polygon(rng: random.Random, cx: float, cy: float, r: float, concave: bool):
    k = rng.randint(5, 8)
    angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(k))
    pts = []
    for i, a in enumerate(angles):
        rr = r * (rng.uniform(0.45, 0.6) if concave and i % 2 else rng.uniform(0.8, 1.1))
        pts.append((round(cx + rr * math.cos(a), 3), round(cy + rr * math.sin(a), 3)))
    return pts


def free_point(rng, polys, others, min_sep=0.6):
    while True:
        p = (round(rng.uniform(0.8, SIZE - 0.8), 3), round(rng.uniform(0.8, SIZE - 0.8), 3))
        if any(point_in_polygon(p, inflate_polygon(pl, 0.25)) for pl in polys):
            continue
        if any(math.dist(p, q) < min_sep for q in others):
            continue
        return p


def make(n: int, seed: int, out_dir: str) -> str:
    rng = random.Random(seed)
    n_poly = 3 + (n >= 20) + (n >= 25)
    polys = []
    while len(polys) < n_poly:
        cx, cy = rng.uniform(3, 17), rng.uniform(3, 17)
        r = rng.uniform(1.2, 2.4)
        if math.dist((cx, cy), HUB) < r + 1.0:
            continue
        if any(math.dist((cx, cy), (sum(p[0] for p in q) / len(q), sum(p[1] for p in q) / len(q))) < r + 2.6
               for q in polys):
            continue
        polys.append(random_polygon(rng, cx, cy, r, concave=len(polys) % 2 == 1))

    pts = [HUB]
    dests = []
    for _ in range(n):
        p = free_point(rng, polys, pts)
        dests.append(p)
        pts.append(p)
    n_st = 3 if n <= 10 else 4
    stations = []
    for i in range(n_st):  # una estación por cuadrante, aprox.
        qx, qy = (i % 2), (i // 2)
        while True:
            p = (round(rng.uniform(2 + 8 * qx, 8 + 8 * qx), 3), round(rng.uniform(2 + 8 * qy, 8 + 8 * qy), 3))
            if not any(point_in_polygon(p, inflate_polygon(pl, 0.3)) for pl in polys) and \
                    all(math.dist(p, q) > 0.6 for q in pts):
                break
        stations.append(p)
        pts.append(p)

    sensitive = [{"center": [round(rng.uniform(2, 18), 3), round(rng.uniform(2, 18), 3)],
                  "sigma": round(rng.uniform(0.8, 2.0), 3),
                  "weight": round(rng.uniform(1.0, 3.0), 3)} for _ in range(6)]
    ang = rng.uniform(0, 2 * math.pi)
    wind = [round(0.2 * math.cos(ang), 4), round(0.2 * math.sin(ang), 4)]

    js = {
        "name": f"city_N{n}",
        "seed": seed,
        "units": {"coords": "km", "energy": "Wh"},
        "hub": list(HUB),
        "destinations": [list(p) for p in dests],
        "stations": [list(p) for p in stations],
        "no_fly": [[list(p) for p in pl] for pl in polys],
        "sensitive_zones": sensitive,
        "wind": wind,
        "energy_wh_per_km": 20.0,
        "battery_capacity_wh": 1e9,
        "safety_margin_km": 0.05,
    }
    path = os.path.join(out_dir, f"city_N{n}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(js, f, indent=1)

    # Ajuste de batería con las matrices reales
    inst = load_instance(path)
    st = inst.station_ids
    m = len(inst.points)
    b_min = max(inst.E[s][v] + (inst.reserve[v] if v != 0 else 0.0)
                for s in st for v in range(m) if v != s and v not in st)
    b_min = max(b_min, max(inst.E[0][v] + inst.reserve[v] for v in range(1, n + 1)))
    # circuito por vecino más cercano como referencia de energía total
    left, u, e_tot = set(range(1, n + 1)), 0, 0.0
    while left:
        v = min(left, key=lambda j: inst.D[u][j])
        e_tot += inst.E[u][v]
        left.remove(v)
        u = v
    e_tot += inst.E[u][0]
    js["battery_capacity_wh"] = round(max(1.05 * b_min, e_tot / 3.2), 1)
    # comprobación: ningún tramo directo entre puntos de interés atraviesa polígonos sin desvío
    assert all(not segment_blocked(inst.paths[(0, 1)][i], inst.paths[(0, 1)][i + 1], polys)
               for i in range(len(inst.paths[(0, 1)]) - 1))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(js, f, indent=1)
    return path


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for n, seed in [(10, 101), (15, 202), (20, 303), (25, 404)]:
        p = make(n, seed, here)
        print("generada", p)
