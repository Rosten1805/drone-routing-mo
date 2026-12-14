"""
Heurística geométrica: visibilidad + intersección de segmentos.

No busca optimalidad, busca rutas factibles y razonables en milisegundos.
Se apoya en tres ideas de geometría computacional:

1. Grafo de visibilidad (compartido en common/): los tramos que cruzarían una
   zona no-fly se sustituyen por la geodésica que rodea el polígono.
2. Construcción geométrica del circuito:
     a) Barrido angular alrededor del hub (sweep): se ordenan los destinos por
        ángulo polar y se prueba cada rotación en ambos sentidos.
     b) Inserción desde la envolvente convexa (Graham/Andrew): se parte del
        contorno convexo de {hub} ∪ destinos y se insertan los puntos interiores
        con el menor incremento de coste escalarizado λ.
3. Desenredado (uncrossing): un circuito euclídeo óptimo nunca se cruza a sí
   mismo. Detectamos pares de tramos que se cortan con el test de intersección
   de segmentos y deshacemos el cruce invirtiendo el subcamino (2-opt
   geométrico). Sólo se aplica cuando hay cruce, así que es muy barato.

Recorriendo varios λ obtenemos un conjunto de rutas que filtramos por
dominancia de Pareto.
"""
from __future__ import annotations

import math
from typing import Dict, List

from common.geometry import orientation, segments_cross_properly
from common.model import Instance
from common.pareto import ParetoArchive
from exact_bb.solver import simplex_weights


def convex_hull(idx: List[int], pts) -> List[int]:
    """Cadena monótona de Andrew, O(n log n). Devuelve índices en sentido antihorario."""
    P = sorted(idx, key=lambda i: pts[i])
    if len(P) <= 2:
        return P

    def build(seq):
        h = []
        for i in seq:
            while len(h) >= 2 and orientation(pts[h[-2]], pts[h[-1]], pts[i]) <= 0:
                h.pop()
            h.append(i)
        return h

    lower, upper = build(P), build(P[::-1])
    return lower[:-1] + upper[:-1]


def rotate_to_hub(cycle: List[int]) -> List[int]:
    k = cycle.index(0)
    c = cycle[k:] + cycle[:k]
    return c[1:]


def sweep_tours(inst: Instance) -> List[List[int]]:
    hx, hy = inst.hub
    pts = inst.points
    order = sorted(range(1, inst.n + 1), key=lambda i: math.atan2(pts[i][1] - hy, pts[i][0] - hx))
    tours = []
    for k in range(len(order)):
        t = order[k:] + order[:k]
        tours.append(t)
        tours.append(t[::-1])
    return tours


def hull_insertion(inst: Instance, cost) -> List[int]:
    pts = inst.points
    nodes = list(range(0, inst.n + 1))
    cycle = convex_hull(nodes, pts)
    if 0 not in cycle:
        # el hub queda dentro: lo insertamos donde menos cueste
        best = min(range(len(cycle)), key=lambda a: cost(cycle[a], 0) + cost(0, cycle[(a + 1) % len(cycle)])
                   - cost(cycle[a], cycle[(a + 1) % len(cycle)]))
        cycle.insert(best + 1, 0)
    left = [i for i in nodes if i not in cycle]
    while left:
        best = None
        for p in left:
            for a in range(len(cycle)):
                u, v = cycle[a], cycle[(a + 1) % len(cycle)]
                inc = cost(u, p) + cost(p, v) - cost(u, v)
                if best is None or inc < best[0]:
                    best = (inc, p, a)
        _, p, a = best
        cycle.insert(a + 1, p)
        left.remove(p)
    return rotate_to_hub(cycle)


def uncross(inst: Instance, tour: List[int], max_rounds: int = 50) -> List[int]:
    """Elimina auto-intersecciones del circuito con el test de segmentos (tema 7)."""
    pts = inst.points
    t = list(tour)
    for _ in range(max_rounds):
        seq = [0] + t + [0]
        found = False
        m = len(seq) - 1
        for i in range(m - 2):
            a, b = pts[seq[i]], pts[seq[i + 1]]
            for j in range(i + 2, m):
                if i == 0 and j == m - 1:
                    continue
                c, d = pts[seq[j]], pts[seq[j + 1]]
                if segments_cross_properly(a, b, c, d):
                    # invertir seq[i+1 .. j] elimina el cruce
                    seq[i + 1:j + 1] = seq[i + 1:j + 1][::-1]
                    found = True
                    break
            if found:
                break
        t = seq[1:-1]
        if not found:
            break
    return t


def solve(inst: Instance, seed: int = 0, time_limit: float = 0.0, step: float = 0.125) -> Dict:
    s1, s2, _ = inst.scales()
    archive = ParetoArchive(capacity=200)
    candidates: List[List[int]] = sweep_tours(inst)
    for lam in simplex_weights(step):
        def cost(u, v, lam=lam):
            return lam[0] * inst.D[u][v] / s1 + lam[1] * inst.R[u][v] / s2
        candidates.append(hull_insertion(inst, cost))
    n_cross = 0
    for t in candidates:
        u = uncross(inst, t)
        n_cross += u != t
        for tt in (t, u):
            archive.add(inst.evaluate(tt), tt)
    return {"front": sorted(archive.items), "candidates": len(candidates), "uncrossed": n_cross}
