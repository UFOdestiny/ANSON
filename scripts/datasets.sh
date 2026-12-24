# Sourced by the run scripts: dataset and run lists from configs/benchmark.yaml.
#   sets          generated datasets of the test sets and training pools (test sets in `test_union` expand to parts)
#   pool_sets     generated datasets of the training pools
#   second_run    name of the second sampling run of the training pools of a backbone (<model><second_run_suffix>)
#   backbones     the reported backbones
source scripts/environment.sh
sets() { "$PY" -c "from uqbench.config import generated, load_yaml as y; b = y('benchmark'); \
print(' '.join(generated(b['test_sets'] + b['training_pools'])))"; }
pool_sets() { "$PY" -c "from uqbench.config import generated, load_yaml as y; \
print(' '.join(generated(y('benchmark')['training_pools'])))"; }
second_run() { "$PY" -c "import sys; from uqbench.config import load_yaml as y; \
print(sys.argv[1] + y('benchmark')['second_run_suffix'])" "$1"; }
backbones() { "$PY" -c "from uqbench.config import load_yaml; print(' '.join(load_yaml('benchmark')['backbones']))"; }
