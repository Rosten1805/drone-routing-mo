"""
Metaheurística: Simulated Annealing multiobjetivo (MOSA) con archivo NSGA-II.

Funcionamiento
--------------
* Se lanzan K cadenas de recocido, cada una con un vector de pesos λ distinto
  (repartidos sobre el símplex). Cada cadena minimiza su propia escalarización,
  así que cada una "tira" hacia una zona distinta de la frontera.
* Vecindario sobre permutaciones: 2-opt (invertir un tramo, 60 %), or-opt
  (mover un bloque de 1-3 destinos, 25 %) e intercambio de dos destinos (15 %).
* Aceptación de Metropolis: se acepta un empeoramiento Δ con prob. exp(-Δ/T).
  Enfriamiento geométrico de T0 a Tf a lo largo del presupuesto de iteraciones.
* Todo vecino evaluado se ofrece al archivo de Pareto. Cuando el archivo se
  llena se elimina la solución con menor crowding distance (criterio NSGA-II),
  lo que mantiene la frontera repartida en lugar de amontonada.
* Cada cierto número de pasos, una cadena se reinicia desde un miembro del
  archivo elegido por torneo de crowding: así se explora alrededor de las
  zonas menos pobladas de la frontera.

Es un algoritmo aleatorizado: con distinta semilla da fronteras distintas. Por
eso en los experimentos se miden media y desviación sobre cinco réplicas.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List

from common.model import Instance
from common.pareto import ParetoArchive, crowding_distance
from exact_bb.solver import simplex_weights


def neighbour(t: List[int], rng: random.Random) -> List[int]:
    n = len(t)
    r = rng.random()
    if r < 0.60:
        i, j = sorted(rng.sample(range(n), 2))
        return t[:i] + t[i:j + 1][::-1] + t[j + 1:]
    if r < 0.85:
        L = rng.randint(1, min(3, n - 1))
        i = rng.randrange(0, n - L + 1)
        block = t[i:i + L]
        rest = t[:i] + t[i + L:]
        k = rng.randrange(0, len(rest) + 1)
        if rng.random() < 0.5:
            block = block[::-1]
        return rest[:k] + block + rest[k:]
    i, j = rng.sample(range(n), 2)
    c = list(t)
    c[i], c[j] = c[j], c[i]
    return c


def solve(inst: Instance, seed: int = 0, time_limit: float = 0.0,
          iters_per_node: int = 6000, chains: int = 10,
          t0: float = 0.08, tf: float = 0.0005, archive_size: int = 40) -> Dict:
    rng = random.Random(seed)
    s = inst.scales()
    weights = simplex_weights(0.25)
    rng.shuffle(weights)
    weights = weights[:chains]
    archive = ParetoArchive(capacity=archive_size)
    n = inst.n
    total_iters = iters_per_node * n
    per_chain = total_iters // len(weights)
    restart_every = max(200, per_chain // 6)
    alpha = (tf / t0) ** (1.0 / max(1, per_chain))

    def scal(f, lam):
        return lam[0] * f[0] / s[0] + lam[1] * f[1] / s[1] + lam[2] * f[2] / s[2]

    evals = 0
    accepted = 0
    for c, lam in enumerate(weights):
        cur = list(range(1, n + 1))
        rng.shuffle(cur)
        if c == 0:
            cur = inst.nearest_neighbour()
        fc = inst.evaluate(cur)
        archive.add(fc, cur)
        T = t0
        for it in range(per_chain):
            cand = neighbour(cur, rng)
            f = inst.evaluate(cand)
            evals += 1
            archive.add(f, cand)
            delta = scal(f, lam) - scal(fc, lam)
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                cur, fc = cand, f
                accepted += 1
            T *= alpha
            if it and it % restart_every == 0 and len(archive.items) > 2:
                cd = crowding_distance([g for g, _ in archive.items])
                a, b = rng.sample(range(len(archive.items)), 2)
                pick = a if cd[a] >= cd[b] else b
                fc, sol = archive.items[pick]
                cur = list(sol)
    return {"front": sorted(archive.items), "evaluations": evals,
            "acceptance_rate": accepted / max(1, evals)}
