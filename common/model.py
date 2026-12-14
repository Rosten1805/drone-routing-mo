"""
Modelo formal del problema.

Índices de vértices:
    0                 -> hub central (origen y destino del circuito)
    1 .. N            -> destinos de entrega (se visitan exactamente una vez)
    N+1 .. N+S        -> estaciones de recarga (opcionales, se insertan si hace falta)

Cada arco (i, j) lleva un peso vectorial w = <distancia, riesgo, consumo>:
    * distancia: longitud de la geodésica que evita las zonas no-fly (km).
    * riesgo:    integral de la densidad de riesgo urbano a lo largo del trayecto.
    * consumo:   energía (Wh) dependiente de la dirección por efecto del viento,
                 por eso el grafo es DIRIGIDO: e(i, j) != e(j, i).

Una solución es una permutación de los destinos. El decodificador recorre el
circuito y, cuando la batería no alcanza para el siguiente tramo con reserva de
seguridad, intercala la estación de recarga con menor desvío. Así cualquier
permutación es factible y los tres algoritmos comparten la misma evaluación.

Objetivos (todos a minimizar):
    f1 = distancia total, f2 = riesgo acumulado, f3 = número de recargas.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .geometry import Point, Polygon, VisibilityGraph, dist

Objectives = Tuple[float, float, int]


@dataclass
class Instance:
    name: str
    hub: Point
    destinations: List[Point]
    stations: List[Point]
    no_fly: List[Polygon]
    sensitive: List[Dict]            # [{"center": [x, y], "sigma": s, "weight": w}]
    wind: Tuple[float, float]        # vector unitario * intensidad relativa
    battery_capacity: float          # Wh
    energy_per_km: float             # Wh/km en calma
    safety_margin: float = 0.05      # km de margen alrededor de los polígonos
    # matrices precalculadas
    D: List[List[float]] = field(default_factory=list)
    R: List[List[float]] = field(default_factory=list)
    E: List[List[float]] = field(default_factory=list)
    paths: Dict[Tuple[int, int], List[Point]] = field(default_factory=dict)
    direct: List[List[bool]] = field(default_factory=list)

    # ------------------------------------------------------------------ util
    @property
    def n(self) -> int:
        return len(self.destinations)

    @property
    def points(self) -> List[Point]:
        return [self.hub] + self.destinations + self.stations

    @property
    def station_ids(self) -> List[int]:
        return list(range(self.n + 1, self.n + 1 + len(self.stations)))

    # ----------------------------------------------------------- pesos base
    def risk_density(self, x: float, y: float) -> float:
        tot = 0.0
        for z in self.sensitive:
            cx, cy = z["center"]
            s = z["sigma"]
            tot += z["weight"] * math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
        return tot

    def _poly_weights(self, poly: Sequence[Point]) -> Tuple[float, float, float]:
        """Distancia, riesgo y energía de una polilínea."""
        d_tot = r_tot = e_tot = 0.0
        wx, wy = self.wind
        for a, b in zip(poly[:-1], poly[1:]):
            L = dist(a, b)
            if L == 0:
                continue
            d_tot += L
            # riesgo: regla del punto medio con pasos de ~100 m
            steps = max(1, int(L / 0.1))
            h = L / steps
            for k in range(steps):
                t = (k + 0.5) / steps
                r_tot += self.risk_density(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) * h
            # energía: viento de cara aumenta el consumo, de cola lo reduce
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            headwind = -(ux * wx + uy * wy)
            e_tot += L * self.energy_per_km * (1.0 + headwind)
        return d_tot, r_tot, e_tot

    def precompute(self) -> None:
        pts = self.points
        vg = VisibilityGraph(pts, self.no_fly, self.safety_margin)
        m = len(pts)
        self.D = [[0.0] * m for _ in range(m)]
        self.R = [[0.0] * m for _ in range(m)]
        self.E = [[0.0] * m for _ in range(m)]
        self.direct = vg.direct_visible
        for i in range(m):
            _, prev = vg.shortest_paths_from(i)
            for j in range(m):
                if i == j:
                    continue
                poly = vg.polyline(i, j, prev)
                self.paths[(i, j)] = poly
                self.D[i][j], self.R[i][j], self.E[i][j] = self._poly_weights(poly)
        st = self.station_ids
        # reserva: energía mínima para llegar desde v a alguna estación
        self.reserve = [0.0] * m
        for v in range(1, m):
            self.reserve[v] = min(self.E[v][s] for s in st if s != v) if v not in st else 0.0

    # ----------------------------------------------------------- decodificador
    def step(self, u: int, v: int, bat: float):
        """
        Un tramo u -> v partiendo con batería `bat`.
        Devuelve (dist, riesgo, recargas, batería_final, estación|-1).
        Regla: si al llegar a v no queda reserva para alcanzar una estación,
        se intercala la estación factible con menor desvío.
        """
        E = self.E
        need = self.reserve[v] if v != 0 else 0.0
        if bat - E[u][v] >= need - 1e-9:
            return self.D[u][v], self.R[u][v], 0, bat - E[u][v], -1
        B = self.battery_capacity
        D = self.D
        best, best_cost = -1, math.inf
        for s in self.station_ids:
            if bat >= E[u][s] - 1e-9 and B - E[s][v] >= need - 1e-9:
                c = D[u][s] + D[s][v]
                if c < best_cost:
                    best, best_cost = s, c
        if best < 0:  # no ocurre en instancias generadas con batería suficiente
            return math.inf, math.inf, 10 ** 6, 0.0, -1
        return (best_cost, self.R[u][best] + self.R[best][v], 1,
                B - E[best][v], best)

    def decode(self, tour: Sequence[int]) -> Tuple[Objectives, List[int]]:
        """
        Convierte una permutación de destinos en una ruta real con recargas.
        Devuelve (f1, f2, f3) y la secuencia completa de vértices.
        """
        seq = [0] + list(tour) + [0]
        route = [0]
        bat = self.battery_capacity
        d = r = 0.0
        k = 0
        for u, v in zip(seq[:-1], seq[1:]):
            dd, rr, kk, bat, s = self.step(u, v, bat)
            d += dd
            r += rr
            k += kk
            if s >= 0:
                route.append(s)
            route.append(v)
        return (d, r, k), route

    def nearest_neighbour(self, key=None) -> List[int]:
        key = key or (lambda u, v: self.D[u][v])
        left, u, tour = set(range(1, self.n + 1)), 0, []
        while left:
            v = min(left, key=lambda j: key(u, j))
            tour.append(v)
            left.remove(v)
            u = v
        return tour

    def scales(self) -> Tuple[float, float, float]:
        """Escalas de normalización para escalarizar (valores del vecino más cercano)."""
        d, r, k = self.evaluate(self.nearest_neighbour())
        return d, r, max(1.0, float(k))

    def evaluate(self, tour: Sequence[int]) -> Objectives:
        return self.decode(tour)[0]


# --------------------------------------------------------------------- E/S
def load_instance(path: str) -> Instance:
    with open(path, encoding="utf-8") as f:
        js = json.load(f)
    inst = Instance(
        name=js["name"],
        hub=tuple(js["hub"]),
        destinations=[tuple(p) for p in js["destinations"]],
        stations=[tuple(p) for p in js["stations"]],
        no_fly=[[tuple(p) for p in poly] for poly in js["no_fly"]],
        sensitive=js["sensitive_zones"],
        wind=tuple(js["wind"]),
        battery_capacity=js["battery_capacity_wh"],
        energy_per_km=js["energy_wh_per_km"],
        safety_margin=js.get("safety_margin_km", 0.05),
    )
    inst.precompute()
    return inst


def save_front(path: str, algo: str, inst: Instance, front, extra: Dict) -> None:
    out = {
        "algorithm": algo,
        "instance": inst.name,
        "front": [{"distance_km": f[0], "risk": f[1], "recharges": f[2],
                   "tour": list(t), "route": inst.decode(t)[1]} for f, t in front],
    }
    out.update(extra)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
