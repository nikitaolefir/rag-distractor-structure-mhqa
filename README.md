# distractor-structure-mhqa

Code for my MSc thesis on the structure of retrieved context in multi-hop question answering
(Data Science for Economics, Università degli Studi di Milano).

The thesis asks two questions. Does the *arrangement* of distracting passages affect multi-hop
answer correctness, when their number, individual relevance and position are held fixed? And do
answer-independent structural features of the retrieved set predict correctness beyond retrieval
recall?

The first question is answered by a controlled experiment (Study 1), the second by an
observational analysis (Study 2), and Study 3 re-cuts Study 1 by dataset, hop count and question
type. Study 1 finds no effect in eleven of twelve reader-by-condition-by-measure cells, with
minimum detectable effects of 1.1 to 2.6 percentage points. Study 2 finds that structure adds
predictive signal beyond recall, position and difficulty, worth less than one point of AUC and
concentrated in one dataset of three.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Datasets (HotpotQA, 2WikiMultiHopQA, MuSiQue) are loaded through `dsmhqa/data.py`. Readers are
`Qwen/Qwen2.5-7B-Instruct` and `mistralai/Mistral-7B-Instruct-v0.2`, run locally. Run everything
from the repository root with `PYTHONPATH=.`.

## Order of the pipeline

```bash
PYTHONPATH=. python scripts/00_pilot.py --config configs/default.yaml
PYTHONPATH=. python scripts/01_build_pairs.py --config configs/default.yaml --pool retrieved
PYTHONPATH=. python scripts/06_audit.py --config configs/default.yaml
PYTHONPATH=. python scripts/02_run_study1.py --config configs/default.yaml --reader qwen2.5-7b
PYTHONPATH=. python scripts/02_run_study1.py --config configs/default.yaml --reader mistral-7b-instruct
PYTHONPATH=. python scripts/07_report.py --exclude-qids results/s1_excluded_qids.json
PYTHONPATH=. python scripts/08_sensitivity.py --config configs/default.yaml
PYTHONPATH=. python scripts/03a_features.py --config configs/default.yaml
PYTHONPATH=. python scripts/03_study2.py --config configs/default.yaml --features results/study2_features_*.csv
PYTHONPATH=. python scripts/09_figures.py
PYTHONPATH=. python scripts/10_subsample.py
PYTHONPATH=. python scripts/11_tables.py
```

Run one reader per invocation. Two 7B models do not fit in memory at the same time.

The audit in `06_audit.py` is a gate rather than a report: it checks that every question
identifier belongs to the split the configuration declares, that the two conditions hold the same
number of distractors and share no passage, that no distractor contains the answer string, and
that the relevance and similarity-to-gold gaps stay inside their tolerances. It has to pass before
the readers are run.

## Layout

- `dsmhqa/` — the package. `construction.py` builds the matched pairs, `entities.py` extracts the
  specific entities the clique construction is defined on, `pool.py` and `retrieval.py` build the
  retrieved distractor pools, `graph.py` builds the retrieval graph and its features,
  `nested.py` and `stats.py` hold the nested models, McNemar's test and DeLong's test,
  `audit.py` the checks above, `report.py` the shared reporting helpers.
- `scripts/` — numbered entry points, run in the order above.
- `configs/default.yaml` — every threshold used for the final study.
- `configs/preregistration.md` — what was fixed before the runs, what was revised after seeing
  data and why, and where the provenance is incomplete.
- `figures/`, `tables/` — the figures and LaTeX tables used in the thesis, regenerated from
  `results/` by `09_figures.py`, `10_subsample.py` and `11_tables.py`.
- `results/` — run artefacts, not tracked.

## Reproducing the reported numbers

The construction thresholds in `configs/default.yaml` were not committed before the final runs.
`configs/preregistration.md` records that, and `08_sensitivity.py` recomputes the primary result
with each threshold moved in turn, which is what the thesis reports in place of a frozen
protocol.

The Study 1 sample is 1800 pairs drawn with seed 20260713, of which 1700 are analysed; the first
100 processed are listed in `results/s1_excluded_qids.json` and excluded, because they were run
before the conditions file was shuffled and form a single-dataset block in identifier order.
`10_subsample.py` reproduces what that ordering was worth.
