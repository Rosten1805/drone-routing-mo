"""
Branch-and-Bound multiobjetivo por escalarización.

Idea general
------------
Un B&B "puro" con poda por dominancia sobre tres objetivos poda muy poco: casi
cualquier prefijo de ruta es incomparable con alguna solución del archivo. Por
eso combinamos dos cosas:

1. Recorremos un conjunto de vectores de pesos λ sobre el símplex y, para cada
   uno, resolvemos de forma EXACTA el TSP escalarizado
        min  λ1·f1/s1 + λ2·f2/s2 + λ3·f3/s3
   con un B&B en profundidad. Cada óptimo es un punto Pareto-óptimo soportado.
2. Todas las hojas completas que se alcanzan durante la búsqueda pasan por un
   archivo de Pareto, de modo que también aparecen puntos no soportados.

Cotas
-----
* Cota superior inicial: mejor solución del archivo para ese λ (la primera
  viene de un vecino más cercano con la misma escalarización + 2-opt). Es la
  "poda guiada por cotas heurísticas".
* Cota inferior de un nodo (prefijo 0 -> ... -> u, pendientes U):
        g(prefijo) + max( Σ_{x ∈ {u}∪U} min_salida(x),  Σ_{y ∈ U∪{0}} min_entrada(y) )
                   + λ3/s3 · ⌈(E_min(U) − batería) / B⌉⁺
  donde min_salida/min_entrada sólo miran vértices todavía alcanzables. Es
  válida porque insertar una estación nunca acorta un tramo (las geodésicas
  cumplen la desigualdad triangular) y cada recarga repone como mucho B.

Si se agota el presupuesto de tiempo de un λ, se devuelve la mejor solución
encontrada y se marca ese λ como no certificado.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

from common.model import Instance
from common.pareto import ParetoArchive


def simplex_weights(step: float = 0.25) -> List[Tuple[float, float, float]]:
    k = int(round(1 / step))
    out = []
    for a in range(k + 1):
        for b in range(k + 1 - a):
            c = k - a - b
            out.append((a / k, b / k, c / k))
    # quitamos el vector que sólo mira recargas: degenera en muchos empates
    return [w for w in out if w[0] + w[1] > 0]


def two_opt(tour: List[int], cost_fn) -> List[int]:
    best = list(tour)
    best_c = cost_fn(best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                c = cost_fn(cand)
                if c < best_c - 1e-9:
                    best, best_c, improved = cand, c, True
    return best


class ScalarBB:
    def __init__(self, inst: Instance, lam, scales, archive: ParetoArchive, deadline: float):
        self.I = inst
        self.n = inst.n
        self.lam = lam
        self.s = scales
        self.archive = archive
        self.deadline = deadline
        self.nodes = 0
        self.timed_out = False
        m = len(inst.points)
        l1, l2 = lam[0] / scales[0], lam[1] / scales[1]
        self.l3 = lam[2] / scales[2]
        # coste escalarizado de cada arco directo
        self.C = [[l1 * inst.D[i][j] + l2 * inst.R[i][j] if i != j else math.inf
                   for j in range(m)] for i in range(m)]
        self.l1, self.l2 = l1, l2
        targets = list(range(0, self.n + 1))
        allv = list(range(m))
        # listas ordenadas para calcular mínimos restringidos rápidamente.
        # Incluyen estaciones: un tramo con recarga u->s->v cuesta al menos C[u][s]
        # (el riesgo no cumple la desigualdad triangular, así que hay que contarlas).
        self.out_sorted = [sorted((j for j in allv if j != i), key=lambda j: self.C[i][j])
                           for i in range(self.n + 1)]
        self.in_sorted = [sorted((i for i in allv if i != j), key=lambda i: self.C[i][j])
                          for j in range(self.n + 1)]
        self.branch_order = [[j for j in lst if j <= self.n] for lst in self.out_sorted]
        self.min_e_out = [min(inst.E[i][j] for j in allv if j != i) for i in range(self.n + 1)]
        self.best_cost = math.inf
        self.best_tour: List[int] = []

    def scal(self, f) -> float:
        return self.l1 * f[0] + self.l2 * f[1] + self.l3 * f[2]

    def lower_bound(self, u: int, unvisited: int) -> float:
        C = self.C
        lb_out = 0.0
        lb_in = 0.0
        e_need = 0.0
        # mínimo de salida desde u hacia U (o hacia el hub si U está vacío)
        for x in [u] + [i for i in range(1, self.n + 1) if unvisited >> i & 1]:
            for j in self.out_sorted[x]:
                if j > self.n or (j == 0 and x != u) or (j != 0 and unvisited >> j & 1 and j != x):
                    lb_out += C[x][j]
                    break
            e_need += self.min_e_out[x]
        for y in [0] + [i for i in range(1, self.n + 1) if unvisited >> i & 1]:
            for i in self.in_sorted[y]:
                if i > self.n or i == u or (i != 0 and unvisited >> i & 1 and i != y):
                    lb_in += C[i][y]
                    break
        return max(lb_out, lb_in), e_need

    def run(self, seed_tour: Sequence[int]) -> None:
        f = self.I.evaluate(seed_tour)
        self.best_cost = self.scal(f)
        self.best_tour = list(seed_tour)
        full = 0
        for i in range(1, self.n + 1):
            full |= 1 << i
        self._dfs(0, full, [], 0.0, 0.0, 0, self.I.battery_capacity)

    def _dfs(self, u, unvisited, prefix, d, r, k, bat):
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            self.timed_out = True
        if self.timed_out:
            return
        I = self.I
        if unvisited == 0:
            dd, rr, kk, _, _ = I.step(u, 0, bat)
            f = (d + dd, r + rr, k + kk)
            self.archive.add(f, prefix)
            c = self.scal(f)
            if c < self.best_cost - 1e-12:
                self.best_cost, self.best_tour = c, list(prefix)
            return
        g = self.l1 * d + self.l2 * r + self.l3 * k
        lb, e_need = self.lower_bound(u, unvisited)
        k_lb = max(0, math.ceil((e_need - bat) / I.battery_capacity - 1e-9))
        if g + lb + self.l3 * k_lb >= self.best_cost - 1e-12:
            return
        # ramificamos en orden de coste creciente (mejores soluciones antes)
        for v in self.branch_order[u]:
            if v == 0 or not (unvisited >> v & 1):
                continue
            dd, rr, kk, nb, _ = I.step(u, v, bat)
            prefix.append(v)
            self._dfs(v, unvisited & ~(1 << v), prefix, d + dd, r + rr, k + kk, nb)
            prefix.pop()
            if self.timed_out:
                return


def solve(inst: Instance, seed: int = 0, time_limit: float = 60.0, step: float = 0.25) -> Dict:
    scales = inst.scales()
    archive = ParetoArchive(capacity=200)
    weights = simplex_weights(step)
    t0 = time.perf_counter()
    per_w = time_limit / len(weights)
    certified = 0
    nodes = 0
    for idx, lam in enumerate(weights):
        # presupuesto restante repartido entre los λ pendientes
        remaining = time_limit - (time.perf_counter() - t0)
        budget = max(per_w * 0.25, remaining / (len(weights) - idx))
        deadline = time.perf_counter() + budget
        bb = ScalarBB(inst, lam, scales, archive, deadline)
        # cota superior heurística: mejor del archivo o NN + 2-opt escalarizado
        cands = [t for _, t in archive.items]
        nn = inst.nearest_neighbour(key=lambda a, b: bb.C[a][b])
        cands.append(tuple(two_opt(nn, lambda t: bb.scal(inst.evaluate(t)))))
        seed_tour = min(cands, key=lambda t: bb.scal(inst.evaluate(t)))
        archive.add(inst.evaluate(seed_tour), seed_tour)
        bb.run(seed_tour)
        nodes += bb.nodes
        certified += 0 if bb.timed_out else 1
    front = sorted(archive.items)
    return {"front": front, "nodes": nodes, "weights": len(weights),
            "certified_weights": certified}
