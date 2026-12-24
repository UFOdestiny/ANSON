# ANSON

Code for *ANSON: Joint Answer-or-None Modeling for Coherent Confidence Estimation in LLM Reasoning*.

Responses sampled from a reasoning model can agree on an answer and all be wrong. ANSON (ANSwer-Or-None) estimates
the probabilities of all distinct sampled answers and of "none correct" jointly. Its evidence pooling module averages
the hidden-state evidence of responses with the same answer, so agreement does not count as independent
confirmation. Its joint outcome estimation module gives "none correct" a learned score that competes with every
answer in one softmax. Each response takes the probability of its answer, so the confidences are coherent by
construction: equivalent responses share one confidence, and distinct answers plus "none correct" sum to one.

![ANSON framework](assets/framework.png)

## Method

For a question with K sampled responses grouped into answer clusters c (n_c responses each):

- **Evidence pooling.** A linear probe on each response's hidden states (end of the final answer and end of
  reasoning) gives a logit s_k, weighted per answer format d (mathematics, multiple choice, short answer):
  g_k = ψ_d s_k. Each answer receives the mean evidence of its responses, ḡ_c.
- **Joint outcome estimation.** u_c = log(n_c / K) + ḡ_c and u_∅ = θ₀ + θ₁ log K;
  π = softmax(u_1, ..., u_m, u_∅). Response k gets q_k = π_c(k) (0 without an extractable answer).
- **Training.** ψ, θ₀ and θ₁ minimize the log loss of the correct answer (or ∅) on the training pools. Each
  training question enters with its first 2, 4 and 8 responses, which identifies θ₁. The probe gives training
  responses out-of-fold logits.

## Contents

- `anson/`: ANSON (`ANSON`, `HiddenProbe`, `AnswerModel`) and the projection used by the ablation "softmax → projection".
- `uqbench/`: the pipeline: data preparation, sampling, teacher-forced replay, labels and answer clusters, evaluation,
  and the black-box backbone.
- `configs/`: the protocol (`benchmark.yaml`) and the model registry (`models.yaml`).
- `scripts/`: download, run and Slurm entry points.

## Installation

Python 3.11; run everything from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

`requirements.txt` pins the tested versions. The GPU stages need a CUDA build of PyTorch and vLLM that matches your
hardware. `flash-attn` is optional; without it, replay uses PyTorch SDPA attention.

## Configuration

Paths, caches and credentials come from `.env` (process environment > `.env` > defaults; relative paths are anchored
to the repository root). [`.env.example`](.env.example) lists every variable:

| Variable | Default | Content |
|---|---|---|
| `MODELS_DIR` | `models` | Model weights; a model without a local folder is loaded from its Hugging Face id |
| `DATASETS_DIR` | `datasets` | Raw downloads and processed datasets |
| `OUTPUT_DIR` | `outputs` | Per-run generations, replay signals, labels, clusters and scores |
| `RESULTS_DIR` | `results` | Metric tables |
| `CONFIG_DIR` | `configs` | Alternative `benchmark.yaml` / `models.yaml` |
| `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE` | Hugging Face defaults | Caches |
| `HF_TOKEN` | unset | Gated datasets (GPQA) |
| `ANTHROPIC_API_KEY` | unset | LLM-assisted labels and the black-box backbone |
| `PYTHON` | `python` | Interpreter used by the scripts |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | `3` | BLAS threads; the reported results use 3 |
| `SLURM_ACCOUNT`, `SLURM_PARTITION` | unset | `scripts/submit_benchmark.sh` |
| `PROJECT_ROOT`, `UQ_ENV_FILE` | repository root, `.env` | Anchor of relative paths; alternative env file |

The protocol is in `configs/benchmark.yaml`: test sets, training pools, K = 8 responses per test question, two
sampling runs of 4 responses per training question, seed 0, ECE with 15 bins. Decoding settings are in
`configs/models.yaml`.

## Data and models

```bash
bash scripts/download_data.sh      # raw datasets at pinned revisions -> $DATASETS_DIR (accept the GPQA terms and set HF_TOKEN first)
bash scripts/download_models.sh    # backbones -> $MODELS_DIR
```

`download_data.sh` fetches each dataset at the revision behind the paper's splits and runs
`python -m uqbench.pipeline.data`, which writes the ten test sets and the two training pools to
`$DATASETS_DIR/processed/` (seed 0). Test sets: MATH-500, MATH (non-500), OlympiadBench, Minerva-Math, AIME 2024–2026,
GPQA-Diamond, GPQA-Ext., MMLU-Pro, SuperGPQA and TriviaQA. Training pools: 3,998 questions (2,998 MATH training
problems, 500 MMLU-Pro and 500 TriviaQA questions), deduplicated against every test question and split into 3,198
training and 800 validation questions.

| Model | Role |
|---|---|
| Qwen3-8B (thinking mode) | Backbone |
| R1-Distill-Qwen-7B | Backbone |
| gpt-oss-20b (medium reasoning effort) | Backbone |
| Claude Haiku 5.5 (Message Batches API) | Black-box backbone; grader, answer-equivalence judge and short-answer extractor of the labels |
| gpt-oss-120b | Optional open-model labeler (`uqbench.labeling.local`) |

## Running the pipeline

```bash
bash scripts/run_benchmark.sh qwen3-8b 0,1,2,3
```

runs, for one backbone on the given GPUs:

1. `scripts/run_gpu.sh`: sampling (vLLM) and teacher-forced replay (token statistics and hidden states) on the test
   sets and training pools;
2. the same on the training pools for the second sampling run (`<model>-x8`), which gives K = 8 responses per
   training question;
3. `scripts/run_labels.sh <model> <model>-x8`: answer clusters, rule-based and LLM-assisted grading of mathematics
   answers, answer-equivalence judgments and short-answer extraction (Anthropic Message Batches; verdicts are cached);
4. `scripts/run_cpu.sh`: `python -m uqbench.pipeline.evaluate`, which fits ANSON on the training pools, scores the
   test sets and writes `$RESULTS_DIR/<model>/metrics.csv` (AUROC, Brier score and ECE per test set and method,
   with the pooled mathematics sets as `math_all`) and `hyperparameters.json`.

Each stage can also be run on its own: `python -m uqbench --help` lists the stages and
`python -m uqbench <stage> --help` their options. `bash scripts/submit_benchmark.sh <model>` submits the same run as a
Slurm job (account and partition from `.env`). `bash scripts/run_blackbox.sh` runs the black-box backbone through
Message Batches, where ANSON's evidence is the verbal confidence; results go to
`$OUTPUT_DIR/claude-haiku-5-5/results/blackbox_metrics.csv`.

## Runs and variants

Runs are keys of `configs/models.yaml` (`--model`):

| Run key | Meaning |
|---|---|
| `qwen3-8b`, `r1-distill-qwen-7b`, `gpt-oss-20b` | Main runs of the three backbones |
| `<backbone>-x8` | Second sampling run of the training pools (same decoding, independent seeds) |
| `qwen3-8b-pf25`, `-pf50`, `-pf75` | Shared-prefix runs: every response continues the first main-run response after 25 / 50 / 75% of the median length of the other responses |
| `claude-haiku-5-5` | Black-box backbone (`uqbench.blackbox`) |

ANSON rows of `metrics.csv` (`blackbox_metrics.csv` for the black-box backbone) and of the score files:

| Method | Meaning |
|---|---|
| `ANSON` | The method |
| `ANSON w/o null` | No "none correct" outcome (softmax over the answers only) |
| `ANSON w/o votes` | No log vote share in u_c |
| `ANSON w/o probe` | No hidden-state evidence (vote shares and ∅ only) |
| `ANSON (votes + ∅)`, `ANSON (+ verbal)` | Black-box ANSON without evidence and with verbal-confidence evidence |

## Using ANSON

```python
from anson import ANSON
from uqbench.records import load_pool, load_questions

pool = load_pool("qwen3-8b")                    # training pools, both sampling runs
anson = ANSON()
anson.fit([q for q in pool if q.split == "train"], [q for q in pool if q.split == "val"])
for q in load_questions("qwen3-8b", "aime"):
    conf = anson.score(q)                       # one probability per response
    log_pi, members = anson.log_outcomes(q)     # log probabilities of the answers and, last, of "none correct"
```

## Repository layout

```text
anson/              model.py (ANSON: probe, joint softmax), projection.py (ablation), features.py (trace statistics)
uqbench/            pipeline that runs and evaluates ANSON (python -m uqbench <stage>)
  pipeline/         data, generate, replay, evaluate
  labeling/         regrade (clusters, math grading, answer equivalence), extract (short answers), local (open-model labels)
  blackbox/         API-only backbone through the Anthropic Message Batches API
  records.py        Question records: K responses with their signals, clusters and labels
  estimator.py      fit/score interface of the estimators
  calibration.py    post-hoc calibration maps fitted on the validation pool
  metrics.py        AUROC, Brier score, ECE, AURC
  verify.py         answer extraction, grading and clustering
  diagnostics.py    answer-structure statistics and mean confidence on unanimous and split questions
  verbal.py         verbal-confidence prompt and parser (black-box evidence)
  io.py, artifacts.py  JSONL helpers, multi-GPU workers, readers of stored signals
  config.py         paths from .env, configs, model weights (local folder or Hugging Face id)
  cli.py            python -m uqbench <stage>
configs/            benchmark.yaml (protocol), models.yaml (runs and decoding)
scripts/            download, run and Slurm entry points
assets/             framework figure
```

## License

Code is released under the [MIT license](LICENSE). Datasets and model weights keep their upstream licenses.
