"""
Cálculo de indicadores y gráficas a partir de results/raw.json.

    python -m experiments.analyze

Indicadores por ejecución:
  * Hipervolumen 2D (distancia, riesgo) normalizado con el ideal y el nadir de
    la unión de todas las fronteras de la instancia; punto de referencia (1.1, 1.1).
  * Diversidad: distancia euclídea media entre todos los pares de soluciones,
    con (distancia, riesgo, recargas) normalizados en [0, 1].
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.pareto import diversity, hypervolume_2d, nondominated, normalize  # noqa: E402
from common.model import load_instance  # noqa: E402

COL = {"bb": "#257de0", "geo": "#f47230", "sa": "#00b894"}
MRK = {"bb": "s", "geo": "^", "sa": "o"}
LBL = {"bb": "Branch-and-Bound", "geo": "Heurística geométrica", "sa": "MOSA (recocido)"}
TXT = "#333333"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TXT,
    "xtick.color": TXT, "ytick.color": TXT, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "lines.linewidth": 2,
})


def main(raw_path="results/raw.json", out="results"):
    raw = json.load(open(raw_path, encoding="utf-8"))
    runs = [r for r in raw if "front" in r]
    mem = {(r["instance"], r["algo"]): r["memory_peak_kb"] for r in raw if "memory_peak_kb" in r}
    insts = sorted({r["instance"] for r in runs}, key=lambda s: int(s.split("N")[1]))
    algos = ["bb", "geo", "sa"]
    ns = {r["instance"]: r["n"] for r in runs}

    table = {}
    best_fronts = {}
    for ins in insts:
        allpts = [tuple(p) for r in runs if r["instance"] == ins for p in r["front"]]
        ideal = [min(p[k] for p in allpts) for k in range(3)]
        nadir = [max(p[k] for p in allpts) for k in range(3)]
        for a in algos:
            rr = [r for r in runs if r["instance"] == ins and r["algo"] == a]
            hvs, divs, sizes = [], [], []
            for r in rr:
                pn = normalize(r["front"], ideal, nadir)
                hvs.append(hypervolume_2d([p[:2] for p in pn], (1.1, 1.1)))
                divs.append(diversity(pn))
                sizes.append(len(r["front"]))
            times = [r["time_s"] for r in rr]
            ks = [p[2] for r in rr for p in r["front"]]
            table[(ins, a)] = {
                "n": ns[ins], "time_mean": st.mean(times), "time_sd": st.pstdev(times),
                "mem_kb": mem.get((ins, a), float("nan")),
                "hv_mean": st.mean(hvs), "hv_sd": st.pstdev(hvs),
                "div_mean": st.mean(divs), "div_sd": st.pstdev(divs),
                "size": st.mean(sizes), "k_min": min(ks), "k_max": max(ks),
                "best_d": min(p[0] for r in rr for p in r["front"]),
                "best_r": min(p[1] for r in rr for p in r["front"]),
                "certified": [r["meta"].get("certified_weights") for r in rr][0],
            }
            union = nondominated([(tuple(p), None) for r in rr for p in r["front"]])
            best_fronts[(ins, a)] = [f for f, _ in union]

    # ------------------------------------------------------------- tabla
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({f"{k[0]}|{k[1]}": v for k, v in table.items()}, f, indent=1)
    lines = ["| Instancia | Algoritmo | Tiempo medio (s) | Memoria pico (KiB) | |F| | HV (media ± sd) | Diversidad | Recargas |",
             "|---|---|---|---|---|---|---|---|"]
    for ins in insts:
        for a in algos:
            v = table[(ins, a)]
            lines.append(f"| {ins} | {a} | {v['time_mean']:.3f} ± {v['time_sd']:.3f} | {v['mem_kb']:.0f} | "
                         f"{v['size']:.1f} | {v['hv_mean']:.3f} ± {v['hv_sd']:.3f} | "
                         f"{v['div_mean']:.3f} ± {v['div_sd']:.3f} | {v['k_min']}–{v['k_max']} |")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    N = [ns[i] for i in insts]
    # ------------------------------------------------------- tiempo vs N
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for a in algos:
        y = [table[(i, a)]["time_mean"] for i in insts]
        e = [table[(i, a)]["time_sd"] for i in insts]
        ax.errorbar(N, y, yerr=e, color=COL[a], marker=MRK[a], markersize=7, capsize=3,
                    label=LBL[a], markeredgecolor="white", markeredgewidth=1)
    ax.axhline(30, color="#9c9c9c", lw=1, ls="--")
    ax.text(N[-1], 19, "límite de tiempo B&B (30 s)", fontsize=8, color="#6b6b6b", ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("Número de destinos N")
    ax.set_ylabel("Tiempo medio (s, escala log)")
    ax.set_xticks(N)
    ax.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_time.png"))
    plt.close(fig)

    # ------------------------------------------------- HV y diversidad
    for key, ylabel, fname in (("hv", "Hipervolumen normalizado", "fig_hv.png"),
                               ("div", "Distancia media entre soluciones", "fig_div.png")):
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        w = 0.26
        for k, a in enumerate(algos):
            xs = [i + (k - 1) * (w + 0.02) for i in range(len(insts))]
            ys = [table[(ins, a)][f"{key}_mean"] for ins in insts]
            es = [table[(ins, a)][f"{key}_sd"] for ins in insts]
            ax.bar(xs, ys, width=w, color=COL[a], label=LBL[a], yerr=es, capsize=2,
                   error_kw={"ecolor": TXT, "elinewidth": 1})
        ax.set_xticks(range(len(insts)))
        ax.set_xticklabels([f"N={n}" for n in N])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, fname))
        plt.close(fig)

    # ---------------------------------------------------- fronteras
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, ins in zip(axs.flat, insts):
        for a in algos:
            pts = sorted(best_fronts[(ins, a)])
            if a == "bb":  # cuadrado hueco: deja ver si coincide con otra técnica
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=60, marker="s",
                           facecolor="none", edgecolor=COL[a], linewidth=1.6, label=LBL[a], zorder=4)
            else:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=26 if a == "sa" else 40,
                           marker=MRK[a], color=COL[a], edgecolor="white", linewidth=0.6,
                           label=LBL[a], zorder=3 if a == "geo" else 2)
        ax.set_title(f"{ins} (N={ns[ins]})", fontsize=10, color=TXT)
        ax.set_xlabel("Distancia (km)")
        ax.set_ylabel("Riesgo acumulado")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "fig_fronts.png"))
    plt.close(fig)

    # --------------------------------------------- recargas vs distancia
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ins = insts[-1]
    for k, a in enumerate(algos):
        pts = best_fronts[(ins, a)]
        ax.scatter([p[0] for p in pts], [p[2] + (k - 1) * 0.08 for p in pts], marker=MRK[a],
                   color=COL[a], s=30, edgecolor="white", linewidth=0.6, label=LBL[a])
    ax.set_xlabel("Distancia (km)")
    ax.set_ylabel("Recargas")
    ax.set_title(f"{ins}: distancia frente a recargas", fontsize=10, color=TXT)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_recharges.png"))
    plt.close(fig)


def plot_map(instance_path="instances/city_N25.json", front_path="results/city_N25_sa.json",
             out="results/fig_map.png"):
    """Mapa de la instancia con la ruta de compromiso (la más cercana al ideal)."""
    import numpy as np
    inst = load_instance(instance_path)
    fr = json.load(open(front_path, encoding="utf-8"))["front"]
    F = [(s["distance_km"], s["risk"], s["recharges"]) for s in fr]
    lo = [min(f[k] for f in F) for k in range(3)]
    hi = [max(f[k] for f in F) for k in range(3)]
    sc = [sum(((f[k] - lo[k]) / max(hi[k] - lo[k], 1e-9)) ** 2 for k in range(3)) for f in F]
    sol = fr[int(np.argmin(sc))]
    fig, ax = plt.subplots(figsize=(5.4, 5.6))
    xs = np.linspace(0, 20, 160)
    X, Y = np.meshgrid(xs, xs)
    Z = np.vectorize(inst.risk_density)(X, Y)
    ax.contourf(X, Y, Z, levels=10, cmap="Greys", alpha=0.45)
    for poly in inst.no_fly:
        p = poly + [poly[0]]
        ax.fill([q[0] for q in p], [q[1] for q in p], color="#e24d8b", alpha=0.35, lw=0)
        ax.plot([q[0] for q in p], [q[1] for q in p], color="#b0306a", lw=1.2)
    route = sol["route"]
    for u, v in zip(route[:-1], route[1:]):
        path = inst.paths[(u, v)]
        ax.plot([q[0] for q in path], [q[1] for q in path], color="#257de0", lw=1.6, zorder=3)
    d = inst.destinations
    ax.scatter([p[0] for p in d], [p[1] for p in d], s=26, color="#1b1b1b", zorder=4, label="Destino")
    ax.scatter([p[0] for p in inst.stations], [p[1] for p in inst.stations], s=70, marker="P",
               color="#008a17", zorder=4, edgecolor="white", label="Estación de recarga")
    ax.scatter([inst.hub[0]], [inst.hub[1]], s=120, marker="*", color="#f2a600", edgecolor="#1b1b1b",
               zorder=5, label="Hub")
    ax.plot([], [], color="#e24d8b", lw=6, alpha=0.5, label="Zona no-fly")
    ax.plot([], [], color="#257de0", lw=2, label="Ruta")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(f"N=25 · ruta de compromiso: {sol['distance_km']:.1f} km, riesgo "
                 f"{sol['risk']:.1f}, {sol['recharges']} recargas", fontsize=9, color=TXT)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
    plot_map()
