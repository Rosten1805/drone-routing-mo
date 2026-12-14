"""
Utilidades de optimización multiobjetivo: dominancia de Pareto, archivo de
soluciones no dominadas, ordenación no dominada y crowding distance de NSGA-II,
hipervolumen 2D y diversidad de la frontera.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """a domina a b (minimización): no peor en todo y mejor en algo."""
    better = False
    for x, y in zip(a, b):
        if x > y + 1e-12:
            return False
        if x < y - 1e-12:
            better = True
    return better


def weakly_dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y + 1e-12 for x, y in zip(a, b))


def nondominated(items: List[Tuple[Sequence[float], object]]) -> List[Tuple[Sequence[float], object]]:
    """Filtra una lista de (objetivos, payload) dejando sólo la frontera; quita duplicados."""
    out: List[Tuple[Sequence[float], object]] = []
    for f, p in items:
        if any(weakly_dominates(g, f) for g, _ in out):
            continue
        out = [(g, q) for g, q in out if not dominates(f, g)]
        out.append((f, p))
    return out


def fast_nondominated_sort(objs: List[Sequence[float]]) -> List[List[int]]:
    """Ordenación por frentes de NSGA-II, O(M·n²)."""
    n = len(objs)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                S[p].append(q)
            elif dominates(objs[q], objs[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs: List[Sequence[float]]) -> List[float]:
    n = len(objs)
    if n <= 2:
        return [math.inf] * n
    cd = [0.0] * n
    m = len(objs[0])
    for k in range(m):
        order = sorted(range(n), key=lambda i: objs[i][k])
        lo, hi = objs[order[0]][k], objs[order[-1]][k]
        cd[order[0]] = cd[order[-1]] = math.inf
        if hi - lo < 1e-12:
            continue
        for a in range(1, n - 1):
            cd[order[a]] += (objs[order[a + 1]][k] - objs[order[a - 1]][k]) / (hi - lo)
    return cd


class ParetoArchive:
    """Archivo acotado de soluciones no dominadas; trunca por crowding (NSGA-II)."""

    def __init__(self, capacity: int = 60):
        self.capacity = capacity
        self.items: List[Tuple[Tuple[float, ...], tuple]] = []

    def add(self, f: Sequence[float], sol: Sequence[int]) -> bool:
        f = tuple(f)
        for g, _ in self.items:
            if weakly_dominates(g, f):
                return False
        self.items = [(g, s) for g, s in self.items if not dominates(f, g)]
        self.items.append((f, tuple(sol)))
        if len(self.items) > self.capacity:
            cd = crowding_distance([g for g, _ in self.items])
            worst = min(range(len(cd)), key=lambda i: cd[i])
            self.items.pop(worst)
        return True

    def dominated_by_any(self, f: Sequence[float]) -> bool:
        return any(weakly_dominates(g, f) for g, _ in self.items)


# --------------------------------------------------------------- indicadores
def normalize(points: List[Sequence[float]], ideal: Sequence[float], nadir: Sequence[float]):
    return [tuple((p[k] - ideal[k]) / max(nadir[k] - ideal[k], 1e-12) for k in range(len(ideal)))
            for p in points]


def hypervolume_2d(points: List[Sequence[float]], ref: Sequence[float]) -> float:
    """Hipervolumen exacto en 2D (minimización) mediante barrido."""
    pts = sorted({(p[0], p[1]) for p in points if p[0] < ref[0] and p[1] < ref[1]})
    front = []
    best_y = math.inf
    for x, y in pts:
        if y < best_y:
            front.append((x, y))
            best_y = y
    hv = 0.0
    prev_y = ref[1]
    for x, y in front:
        hv += (ref[0] - x) * (prev_y - y)
        prev_y = y
    return hv


def diversity(points: List[Sequence[float]]) -> float:
    """Distancia euclídea media entre todos los pares de soluciones (normalizadas)."""
    n = len(points)
    if n < 2:
        return 0.0
    s = 0.0
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += math.dist(points[i], points[j])
            c += 1
    return s / c
