# When the Baseline Set Is Incomplete: A Pre-RL Audit of LLM Policy Diversity on Qwen3.8-27B

**Wasif Waseem** — Mechanical Engineering (Year 2), University of Birmingham Dubai  
**[Read the 4-Page Technical Report (PDF)](Masala_One_Technical_Report_Dec2026.pdf)**

---

![Novelty collapse across missing baselines and unbiased fresh random-state action agreement](figures/fig1_baseline_collapse.png)

## Summary

Before running reinforcement learning (RL) on `Qwen3.8-27B` (`FP8 c3a462cc` at `T=1.0, p=1.0` for H200 rollouts; `BF16 1d4bf0f2` for A100 pilots and H200 LoRA), we audited 64 zero-shot chat completions across two deterministic Python policy-synthesis domains (`local_routing` and `perishable_inventory`) using 256-state behavioral descriptors and both per-seed and best-single-heuristic scoring.

- **Two missing baselines cut apparent novel passers by 80% combined:** Restoring omitted ontology heuristics (`priority_first`, `largest_lot_first`) and adding greedy revenue maximization (`greedy_revenue`) dropped apparent novel passers from **15 → 3** (strict), **29 → 6** (relaxed per-seed), and **30 → 6** (relaxed best-single), leaving only **3 distinct strategies** at `τ = 0.18` (**2** at tied `τ = 0.20`).
- **`greedy_revenue` alone drove 70–75% of the drop:** 8 of 16 passing inventory policies were exact (`7`) or near (`1`, 98.4%) copies of greedy single-step revenue maximization hiding behind unique alpha-normalized ASTs.
- **Leave-one-baseline-out (LOBO) fragility:** Dropping `priority_first` alone triples routing novelty (`4 → 11–12`), and dropping `greedy_revenue` alone inflates inventory novelty (`2 → 16–18`), while dropping any other baseline changes novel counts by `0–2`.
- **Unbiased fresh random-state validation (`seed=99999`):** On 256 unseen randomly sampled states disjoint from clustering probes, within-cluster exact action agreement (**95.1%** routing, **84.7%** inventory) still cleanly separated from between-cluster (**82.9%**, **40.2%**) and handwritten baselines (**68.9%**, **28.5%**).

## One-Command Reproduction (Python 3 stdlib only)

No `pip install`, GPU, or external packages required. Runs in ~25 seconds on CPU:

```bash
python reproduce_audit.py
```

This verifies all `7/7` receipt SHA-256 checksums (`data/SHA256SUMS.json`), confirms `0.00` relaxed-interpreter parity across all 25 originally compiled policies, and reproduces:
1. **Table I:** `3B → 4B → 5B` progression (strict & relaxed; per-seed & best-single scoring).
2. **Table II:** Leave-One-Baseline-Out (LOBO) sensitivity across both families.
3. **Table III & Fig. 1(b):** Threshold sensitivity (`τ ∈ {0.15, 0.18, 0.20}`), distinct strategy cluster counts, alpha-normalized AST uniqueness, and unbiased 256-state random action agreement (`seed=99999`).
4. **Section IV:** Exact paired (`N=12`) and brief-level (`N=6`) 95% confidence intervals for the earlier Colab A100 weight-steering pilot (`weight-edit-v1`).

## Key Tables

| Baseline Set | Sandbox | Per-Seed Pass (Nov.) | Best-Single Pass (Nov.) | Peak `q_seed` (Routing / Inventory) |
|---|---|---:|---:|---:|
| `3B` (logged `STRONG`) | Strict | 15/64 (15) | 15/64 (15) | 1.236 / 1.086 |
| `4B` (+`priority_first`, `largest_lot_first`) | Strict | 12/64 (12) | 14/64 (12) | 1.090 / 1.070 |
| `5B` (+`greedy_revenue`) | Strict | **7/64 (3)** | **12/64 (3)** | 1.090 / 1.021 |
| `3B` (logged `STRONG`) | Relaxed | 29/64 (29) | 33/64 (30) | 1.236 / 1.086 |
| `4B` (+`ONTOLOGY`) | Relaxed | 20/64 (20) | 29/64 (22) | 1.090 / 1.070 |
| `5B` (+`greedy_revenue`) | Relaxed | **14/64 (6)** | **21/64 (6)** | 1.090 / 1.021 |

## Repository Contents

- [`Masala_One_Technical_Report_Dec2026.pdf`](Masala_One_Technical_Report_Dec2026.pdf) — Full 4-page IEEE technical report.
- [`reproduce_audit.py`](reproduce_audit.py) — Zero-dependency audit reproduction script.
- `src/` — Self-contained simulator, AST sandbox, handwritten baselines, and 256-state behavioral descriptor modules (`masala_inventive_policy_v2.py`, `masala_inventive_tasks_v2.py`, `masala_inventive_baselines.py`, `masala_v05_bd.py`).
- `data/` — All 128 raw H200 `DEV-1` completions (`theta-check-samples.json`), Stage-1/Stage-2 Modal receipts, pre-`DEV-1` locked draft (`7b5804303e3f`), A100 weight-steering blind ratings & patch manifest, and `SHA256SUMS.json`.
- `figures/` — Paper figures plus the archived early-pilot SFT & weight-steering paired-CI plot ([`fig_pilots_paired_ci.png`](figures/fig_pilots_paired_ci.png)).
