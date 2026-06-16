# Content Distribution Algorithm: A/B Test & Causal Impact Analysis

An end-to-end experimentation case study built on synthetic data designed to mirror the realities of growth/recommendation experimentation at a short-video content platform (creator ecosystem, content distribution, recommendation efficiency).

## Why this project

This is a self-directed portfolio project, not real company data. It was built to demonstrate, with full transparency, the experimentation and causal inference toolkit used in Data Science roles focused on content/recommendation/growth: experiment design, integrity checks, variance reduction, heterogeneous treatment effect estimation, and — most importantly — catching a regression that an aggregate-only dashboard would miss.

## The scenario

A platform's ranking team ships a new "For You Page" algorithm intended to lift watch time. The notebook walks through the full lifecycle of evaluating it:

1. **Experiment design** — hypothesis, primary/guardrail metrics, power analysis (MDE, required sample size)
2. **Data generation** — synthetic dataset (60,000 users) with deliberately embedded, known ground-truth effects: heterogeneous lift by user segment and region, a novelty-decay effect over time, and a hidden diversity regression for power users
3. **Integrity checks** — Sample Ratio Mismatch (SRM) test, pre-period covariate balance check
4. **Primary metric analysis** — Welch's t-test, confidence interval, relative lift
5. **CUPED variance reduction** — using pre-experiment data to tighten confidence intervals
6. **Guardrail diagnosis** — aggregate metrics look safe; segment-level slicing reveals a significant content-diversity drop in power users (a Simpson's Paradox case)
7. **Novelty effect analysis** — weekly trend showing the lift decays over the test window
8. **Heterogeneous treatment effects** — T-learner uplift model (two Random Forests) + Qini curve to evaluate targeted rollout efficiency
9. **Core metrics framework** — a reusable North Star → input → guardrail metric tree for future experiments on this surface
10. **Stakeholder recommendation** — phased rollout plan with rationale

## Files

| File | Description |
|---|---|
| `analysis.ipynb` | Full executed notebook — code, statistical outputs, charts |
| `analysis_report.html` | Static HTML export of the notebook (viewable without Jupyter) |
| `executive_summary_memo.pdf` | One-page stakeholder-facing summary memo |
| `experiment_data.csv` | Generated synthetic dataset (one row per user) |
| `weekly_watch_time.csv` | Weekly watch-time panel data used for the novelty-decay analysis |
| `build_notebook.py` | Script that programmatically generates `analysis.ipynb` (for reproducibility) |

## How to run it yourself

```bash
pip install pandas numpy scipy scikit-learn statsmodels matplotlib seaborn jupyter
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

## Methods used

Welch's t-test, chi-square (SRM), CUPED, difference-by-segment diagnosis (Simpson's Paradox), T-learner uplift modeling (Random Forest), Qini curve evaluation, power analysis.

## Note on the data

All data in this repository is synthetically generated with a fixed random seed (see `build_notebook.py`). No proprietary or real user data is used. Effect sizes were chosen to be realistic but are not drawn from any real platform's metrics.
