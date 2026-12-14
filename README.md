# Planificación multiobjetivo de rutas de drones en entornos urbanos

Actividad 2 · Diseño y análisis de algoritmos · Cristina Cañadas Gómez-Limón

Un dron sale del hub central, entrega en N destinos (una sola vez cada uno) y vuelve.
Por el camino tiene que esquivar zonas *no-fly*, pasar lo menos posible por zonas
sensibles y recargar batería sólo cuando no queda otra. Como no existe una ruta que sea
la mejor en todo a la vez, lo que buscamos es la **frontera de Pareto** entre:

| Objetivo | Qué mide |
|---|---|
| f1 · distancia | km recorridos siguiendo geodésicas que rodean las zonas no-fly |
| f2 · riesgo | integral de la densidad de riesgo urbano a lo largo de la ruta |
| f3 · recargas | número de paradas en estaciones de recarga |

## Estructura

```
common/          modelo, geometría (intersección de segmentos, visibilidad), Pareto/NSGA-II
exact_bb/        Branch-and-Bound escalarizado con cotas inferiores y cota superior heurística
geo_heuristic/   barrido angular + inserción desde envolvente convexa + desenredado de cruces
metaheuristic/   Simulated Annealing multiobjetivo con archivo truncado por crowding (NSGA-II)
instances/       generador reproducible y dataset (city_N10/15/20/25.json)
experiments/     batería de experimentos y análisis (HV, diversidad, gráficas)
results/         fronteras, tablas y figuras generadas
run.py           punto de entrada único
```

## Puesta en marcha

Requiere Python ≥ 3.9 con `numpy` y `matplotlib` (sólo para las gráficas).

```bash
make install                                   # dependencias
make run                                       # los tres algoritmos sobre city_N10.json
make run INSTANCE=instances/city_N25.json ALGO=sa SEED=3
python run.py --algo bb --instance instances/city_N15.json --time-limit 30
```

Cada ejecución imprime la frontera y la guarda en `results/<instancia>_<algo>.json`
con el orden de visita (`tour`) y la ruta real con estaciones intercaladas (`route`).

Para reproducir todos los experimentos de la memoria (≈ 10 min, el grueso es el B&B):

```bash
make experiments    # 5 réplicas por algoritmo e instancia + memoria pico con tracemalloc
make analyze        # results/summary.md y figuras fig_*.png
```

## Formato de instancia (.json)

```json
{
  "name": "city_N10",
  "hub": [10.0, 10.0],
  "destinations": [[x, y], ...],
  "stations": [[x, y], ...],
  "no_fly": [[[x, y], [x, y], ...], ...],
  "sensitive_zones": [{"center": [x, y], "sigma": 1.2, "weight": 2.0}, ...],
  "wind": [wx, wy],
  "energy_wh_per_km": 20.0,
  "battery_capacity_wh": 563.7,
  "safety_margin_km": 0.05
}
```

Coordenadas en km. Los pesos de cada arco ⟨distancia, riesgo, consumo⟩ se calculan al
cargar la instancia: la distancia sobre el grafo de visibilidad, el riesgo integrando
la densidad a lo largo del trayecto y el consumo con un término de viento que hace el
grafo dirigido (ir contra el viento cuesta más que volver).

## Resultados

La tabla completa está en `results/summary.md` y las figuras en `results/`:
`fig_time.png` (tiempo vs N, escala log), `fig_hv.png` (hipervolumen),
`fig_div.png` (diversidad), `fig_fronts.png` (fronteras), `fig_recharges.png` y
`fig_map.png` (ruta de compromiso en N=25).
