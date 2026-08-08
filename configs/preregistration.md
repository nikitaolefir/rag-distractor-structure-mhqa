# Pre-registration and analysis provenance

**Status: this is NOT a pre-registration in the strict sense, and must never be described as one.**
It is an honest, dated record of what was fixed in advance, what was revised after seeing data, and
why. Written 2026-08-04, after the studies were run. Every claim below is checkable against the
git history and the artefacts in `results/`.

---

## 1. What was actually fixed in advance

The design decisions below were made before any full run and are visible in the early commits.

| decision | fixed at | commit |
|---|---|---|
| paired within-question design, McNemar's exact test | proposal stage | `0c211be` (2026-07-13) |
| exact match + token-F1 as answer scoring | 2026-07-16 | `08d110d` |
| target effect size 3 pp, α = 0.05, power 0.80 | 2026-07-21 | `3b771a2` (`scripts/power_calc.py`) |
| cohesion-based construction (v1) and its thresholds | 2026-07-22 | `b12c181` |
| ≥ 2 open reader models; all model ids and prompts recorded | proposal stage | — |

The **primary comparison** was fixed throughout: accuracy under clustered vs diffuse distractors,
same question in both arms, evidence and distractor count held constant.

**H1 (pre-stated):** clustered distractors reduce accuracy more than diffuse ones.
H1 was **rejected with a sign reversal** — every point estimate is ≥ 0. H1 has not been rewritten;
see `REMEDIATION.md` R10.

---

## 2. What was revised after seeing data, and why

Three revisions. Each was motivated by a defect found in the data, not by an unwanted result; each
is documented with the evidence that triggered it.

**R-1 · Construction v1 → v2 (entity-clique), 2026-07-23.**
The v1 balance table showed clustered distractor sets sitting systematically closer to the gold
evidence (similarity-to-gold gap 0.053 vs 0.008), i.e. arrangement was confounded with distractor
difficulty. v2 redefines the manipulation as a graph property (clique in the shared-specific-entity
graph vs mutually disconnected) and adds an explicit similarity-to-gold match.
*Note:* the later same-sample test (`REMEDIATION.md` R1) showed the v1 effect did **not** come from
this confound — it came from the v1 rule's exclusive domain of applicability. The revision was still
correct, but its original justification was wrong, and the thesis reports both.

**R-2 · Validation-only split policy, 2026-07-27.**
`results/conditions.json` was found to mix HotpotQA train (507 of 668 items) with validation, while
the config declared `split: validation`. Train-sourced items were answered 14.8 pp (Qwen) and
10.1 pp (Mistral) more accurately — a memorisation signature. Policy fixed to validation only for
all datasets, applied symmetrically; MuSiQue train was tested as a power top-up and rejected on the
same criterion (+7.0 pp like-for-like gap, Fisher p = 0.006).

**R-3 · Retrieved distractor pools and a strengthened manipulation, 2026-07-28/08-01.**
Qualitative inspection showed the dataset-pool manipulation was half the strength described in the
proposal (cohesion gap 0.224 vs the worked example's 0.48; only 2 % of pairs reached it). Pools were
enlarged by retrieval (50 candidates), which raised yield ~15× and allowed the thresholds below.
Constraint costs were **measured before choosing**: hygiene filters 0 % of yield, hard cohesion-gap
threshold 26 %, hard entity matching a further 48 %. Hard entity matching was rejected because it
would have cut an already power-limited sample roughly in half; the entity gap is recorded as a
covariate and controlled in analysis instead (that control is null — `REMEDIATION.md` R10).

---

## 3. Frozen thresholds for the final study

`configs/default.yaml` at the time of the final runs:

```
construction: n_distractors 3 · dup_cap 0.88 · sim_lo 0.50 · diffuse_max 0.25 · floor 0.32
              tol 0.08 · gtol 0.08 · gap_min 0.40 · etol 99.0 (off) · cap 200 · min_shared 1
retrieval:    top_k 20 · pool_size 50 · df_frac 0.002 · gold_dup 0.88 · filler 5
graph:        sim_threshold 0.5 · resolution 1.0
embedding:    sentence-transformers/all-MiniLM-L6-v2
readers:      Qwen/Qwen2.5-7B-Instruct · mistralai/Mistral-7B-Instruct-v0.2
```

**Known limitation:** these values are not yet committed to git, so no commit hash can be cited for
them. This is a real gap in provenance and is recorded as such rather than glossed over.
The sensitivity grid (§5) exists precisely because these thresholds cannot be claimed as
pre-registered.

---

## 4. Sample and power

Final Study 1 sample: 1800 pairs drawn with seed 20260713 from 5032 available
(quota 750 HotpotQA / 650 2Wiki / 400 MuSiQue), manifest in `results/study1_sample_manifest.json`.
**1700 analysed** — the first 100 processed are excluded because they were run before the conditions
file was shuffled and are therefore a non-random, single-dataset block. That exclusion is
pre-specified in the sense that it was decided on discovering the ordering bias and applied before
any pooled analysis; the biased subset's result (+13.0 pp, p = 0.002) is reported alongside the
corrected one so the reader can see what the ordering was worth.

Achieved MDE: 1.08–2.58 pp across the 2 readers × 2 context cells × 3 metrics grid, i.e. below the
3 pp target in every cell.

---

## 5. Sensitivity

Because the thresholds in §3 cannot be claimed as frozen-in-advance, the headline result is
reported across a one-axis-at-a-time grid around them (`results/sensitivity/`). Axes: `sim_lo`,
`diffuse_max`, `gap_min`, `df_frac`, `dup_cap`, and an alternative embedding model. The claim being
supported is that the null does not depend on a particular threshold setting, not that the exact
point estimate is stable to three decimals.

---

## 6. Deviations from the proposal, listed

- Study 4 (structure-aware selector) not attempted — declared optional in the proposal.
- `qpp_multhp` was mean query IDF, not multHP (Samadi & Rafiei 2023); renamed `avg_idf` and the
  multHP comparison claim withdrawn.
- The Dado et al. (2026) comparison is an answer-aware predictor **in the spirit of** their
  description, not a reimplementation; their prediction target (gain from using RAG) also differs
  from ours (answer correctness), and `Thesis-Topic-Defence.tex` Table 2 must be corrected.
- Distractors in the final study are retrieved rather than dataset-supplied. This is closer to the
  thesis title ("retrieved context") than the original design and was anticipated by the proposal's
  own feasibility note, but it is a change and is reported as one.
