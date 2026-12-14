# Uso rápido:
#   make run                       -> los tres algoritmos sobre la instancia por defecto (N=10)
#   make run INSTANCE=instances/city_N25.json ALGO=sa
#   make instances                 -> regenera las instancias (semillas fijas)
#   make experiments               -> 5 réplicas x 3 algoritmos x 4 instancias + memoria pico
#   make analyze                   -> indicadores (HV, diversidad) y gráficas en results/
PY ?= python3
INSTANCE ?= instances/city_N10.json
ALGO ?= all
SEED ?= 1
TIME_LIMIT ?= 30

.PHONY: run instances experiments analyze all clean install

install:
	$(PY) -m pip install -r requirements.txt

run:
	$(PY) run.py --algo $(ALGO) --instance $(INSTANCE) --seed $(SEED) --time-limit $(TIME_LIMIT)

instances:
	$(PY) -m instances.generate

experiments:
	$(PY) -m experiments.run_experiments --time-limit $(TIME_LIMIT) --reps 5

analyze:
	for n in 10 15 20 25; do $(PY) run.py --algo all --instance instances/city_N$$n.json --time-limit $(TIME_LIMIT) > /dev/null; done
	$(PY) -m experiments.analyze

all: instances experiments analyze

clean:
	rm -rf results/*.png results/*.md results/summary.json __pycache__ */__pycache__
