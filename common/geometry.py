"""
Primitivas de geometría computacional (tema 7).

Todo el control de zonas no-fly se apoya en tres piezas clásicas:
  * orientación de tres puntos (signo del producto vectorial),
  * test de intersección de segmentos con tratamiento de casos colineales,
  * test punto-en-polígono por ray casting.

Con ellas construimos el grafo de visibilidad: dos puntos se "ven" si el
segmento que los une no cruza el interior de ningún polígono prohibido.
"""
from __future__ import annotations

import heapq
import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]
Polygon = List[Point]

EPS = 1e-9


def orientation(p: Point, q: Point, r: Point) -> int:
    """+1 giro antihorario, -1 horario, 0 colineales."""
    v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if v > EPS:
        return 1
    if v < -EPS:
        return -1
    return 0


def on_segment(p: Point, q: Point, r: Point) -> bool:
    """¿Está q sobre el segmento pr? (asume p, q, r colineales)."""
    return (min(p[0], r[0]) - EPS <= q[0] <= max(p[0], r[0]) + EPS and
            min(p[1], r[1]) - EPS <= q[1] <= max(p[1], r[1]) + EPS)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Test clásico de intersección de segmentos p1p2 y q1q2 (incluye contacto)."""
    o1 = orientation(p1, p2, q1)
    o2 = orientation(p1, p2, q2)
    o3 = orientation(q1, q2, p1)
    o4 = orientation(q1, q2, p2)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, q1, p2):
        return True
    if o2 == 0 and on_segment(p1, q2, p2):
        return True
    if o3 == 0 and on_segment(q1, p1, q2):
        return True
    if o4 == 0 and on_segment(q1, p2, q2):
        return True
    return False


def segments_cross_properly(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Cruce estricto: los segmentos se cortan en un punto interior de ambos."""
    o1 = orientation(p1, p2, q1)
    o2 = orientation(p1, p2, q2)
    o3 = orientation(q1, q2, p1)
    o4 = orientation(q1, q2, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


def point_in_polygon(pt: Point, poly: Polygon) -> bool:
    """Ray casting horizontal. Los puntos del borde se consideran fuera."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if orientation(a, b, pt) == 0 and on_segment(a, pt, b):
            return False
        if (a[1] > y) != (b[1] > y):
            x_cross = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x < x_cross:
                inside = not inside
    return inside


def segment_blocked(a: Point, b: Point, polygons: Sequence[Polygon]) -> bool:
    """
    True si el segmento ab invade el interior de algún polígono no-fly.

    Se descarta primero por caja envolvente (barato) y luego:
      1) cruce propio con alguna arista del polígono, o
      2) el punto medio (o puntos intermedios) cae dentro del polígono,
         lo que cubre el caso de segmentos que van de vértice a vértice
         atravesando el polígono por dentro (diagonales).
    """
    minx, maxx = min(a[0], b[0]), max(a[0], b[0])
    miny, maxy = min(a[1], b[1]), max(a[1], b[1])
    for poly in polygons:
        px = [p[0] for p in poly]
        py = [p[1] for p in poly]
        if maxx < min(px) or minx > max(px) or maxy < min(py) or miny > max(py):
            continue
        n = len(poly)
        for i in range(n):
            if segments_cross_properly(a, b, poly[i], poly[(i + 1) % n]):
                return True
        for t in (0.25, 0.5, 0.75):
            m = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            if point_in_polygon(m, poly):
                return True
    return False


def inflate_polygon(poly: Polygon, margin: float) -> Polygon:
    """Desplaza cada vértice hacia fuera desde el centroide (margen de seguridad)."""
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    out = []
    for x, y in poly:
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy) or 1.0
        out.append((x + margin * dx / d, y + margin * dy / d))
    return out


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class VisibilityGraph:
    """
    Grafo de visibilidad sobre {puntos de interés} ∪ {vértices de los polígonos
    inflados}. El camino más corto que evita obstáculos poligonales siempre
    pasa por vértices de los obstáculos, así que Dijkstra sobre este grafo da
    la geodésica exacta (salvo el margen de inflado).
    """

    def __init__(self, points: Sequence[Point], polygons: Sequence[Polygon], margin: float):
        self.n_poi = len(points)
        self.blocking = [list(p) for p in polygons]
        corners: List[Point] = []
        for poly in polygons:
            corners.extend(inflate_polygon(poly, margin))
        # descartamos esquinas que caen dentro de otro polígono
        corners = [c for c in corners if not any(point_in_polygon(c, p) for p in polygons)]
        self.nodes: List[Point] = list(points) + corners
        n = len(self.nodes)
        self.adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
        self.direct_visible = [[False] * self.n_poi for _ in range(self.n_poi)]
        for i in range(n):
            for j in range(i + 1, n):
                if not segment_blocked(self.nodes[i], self.nodes[j], polygons):
                    d = dist(self.nodes[i], self.nodes[j])
                    self.adj[i].append((j, d))
                    self.adj[j].append((i, d))
                    if i < self.n_poi and j < self.n_poi:
                        self.direct_visible[i][j] = self.direct_visible[j][i] = True

    def shortest_paths_from(self, src: int) -> Tuple[List[float], List[int]]:
        n = len(self.nodes)
        d = [math.inf] * n
        prev = [-1] * n
        d[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > d[u]:
                continue
            for v, w in self.adj[u]:
                nd = du + w
                if nd < d[v]:
                    d[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return d, prev

    def polyline(self, src: int, dst: int, prev: List[int]) -> List[Point]:
        path = []
        u = dst
        while u != -1:
            path.append(self.nodes[u])
            if u == src:
                break
            u = prev[u]
        return path[::-1]
