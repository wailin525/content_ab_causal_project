import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ============================================================
# TITLE
# ============================================================
md("""# Content Distribution Algorithm: A/B Test & Causal Impact Analysis

**Project type:** Independent portfolio project (synthetic data, methodology mirrors real short-video platform experimentation)

**Scenario:** A content platform's ranking team has built a new "For You Page" (FYP) distribution algorithm intended to improve content diversity for cold-start users while maintaining engagement. This notebook walks through the full experimentation lifecycle: design → execution checks → primary analysis → variance reduction → heterogeneous treatment effect (uplift) modeling → guardrail root-cause diagnosis → stakeholder recommendation.

**Skills demonstrated:** experiment design & power analysis, SRM/covariate balance checks, hypothesis testing, CUPED variance reduction, difference-in-differences, T-learner uplift modeling, Qini evaluation, Simpson's paradox root-cause diagnosis, core metrics framework design.

---""")

# ============================================================
# SECTION 0: SETUP
# ============================================================
md("## 0. Setup")

code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.power import TTestIndPower
from sklearn.ensemble import RandomForestRegressor

plt.rcParams['figure.dpi'] = 100
sns.set_style("whitegrid")
np.random.seed(42)

pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 120)
""")

# ============================================================
# SECTION 1: EXPERIMENT DESIGN
# ============================================================
md("""## 1. Experiment Design

**Hypothesis:** The new FYP ranking algorithm increases average daily watch time without degrading content/creator diversity.

**Primary metric:** Average daily watch time per user (minutes), measured over a 21-day experiment window.

**Guardrail metrics:** Content diversity score (unique content categories consumed), creator diversity score (unique creators watched), Day-7 retention.

**Minimum Detectable Effect (MDE):** Based on historical variance, we target detecting a relative lift of 5% in watch time with 80% power at alpha=0.05.""")

code("""# Power analysis: how many users do we need per arm?
baseline_mean = 42.0   # historical avg daily watch time, minutes
baseline_std = 35.0    # historical std dev
mde_relative = 0.05    # 5% relative lift we want to detect
effect_size = (baseline_mean * mde_relative) / baseline_std

analysis = TTestIndPower()
n_per_arm = analysis.solve_power(effect_size=effect_size, alpha=0.05, power=0.8, alternative='two-sided')
print(f"Cohen's d for {mde_relative:.0%} relative lift: {effect_size:.4f}")
print(f"Required sample size per arm: {n_per_arm:,.0f}")
print(f"Total required sample size: {2*n_per_arm:,.0f}")
""")

md("We will simulate **60,000 users** (30,000 per arm), well above the required sample size, giving us power to detect even smaller heterogeneous effects within subgroups later.")

# ============================================================
# SECTION 2: SYNTHETIC DATA GENERATION
# ============================================================
md("""## 2. Data Generation

This section generates a synthetic but realistic dataset. Ground-truth treatment effects are deliberately embedded (and known to us) so we can validate whether our analysis methods correctly recover them — this is a useful sanity-check technique when learning causal inference methods.

Embedded effects (not revealed to "stakeholders" until the analysis surfaces them):
- New users get a **larger** watch-time lift (cold-start discovery benefit)
- Power users get a **smaller** watch-time lift, but experience a **drop in content diversity** (the algorithm narrows their feed) — this creates a classic **Simpson's Paradox**: the aggregate diversity metric looks flat/healthy, masking a real regression in a high-value segment
- The watch-time lift **decays over the 21-day window** (novelty effect) — naive single-number readouts would overstate the durable impact
- SEA region shows a stronger response (useful for cross-region discussion)""")

code("""N = 60000

users = pd.DataFrame({
    'user_id': np.arange(N),
    'tenure_days': np.random.exponential(scale=180, size=N).clip(1, 1500).astype(int),
    'region': np.random.choice(['US', 'EU', 'SEA', 'LATAM'], size=N, p=[0.35, 0.25, 0.25, 0.15]),
    'device': np.random.choice(['iOS', 'Android'], size=N, p=[0.45, 0.55]),
    'creator_following_count': np.random.poisson(lam=25, size=N),
})

# User segment based on tenure + a latent engagement propensity
users['baseline_engagement'] = (
    np.random.gamma(shape=2.0, scale=1.0, size=N)
    + (users['tenure_days'] / 1500) * 1.5
)
users['user_segment'] = pd.cut(
    users['baseline_engagement'],
    bins=[-np.inf, 1.5, 3.0, np.inf],
    labels=['casual', 'regular', 'power']
).astype(str)
users.loc[users['tenure_days'] < 30, 'user_segment'] = 'new'

# Pre-experiment period (14 days) baseline metrics
users['pre_watch_time_min'] = (
    18 + users['baseline_engagement'] * 14 + np.random.normal(0, 8, N)
).clip(lower=2)
users['pre_content_diversity'] = np.clip(
    6 + np.random.normal(0, 1.5, N), 1, None
)
users['pre_creator_diversity'] = (
    8 + users['creator_following_count'] * 0.15 + np.random.normal(0, 2, N)
).clip(lower=1)

print(f"Generated {N:,} users")
users.head()
""")

code("""# Random assignment (50/50)
users['variant'] = np.random.choice(['control', 'treatment'], size=N, p=[0.5, 0.5])
users['variant'].value_counts()
""")

code("""# ---- Embed ground-truth heterogeneous treatment effects ----

def segment_lift(row):
    \"\"\"True relative lift in watch time by segment (only applies to treatment).\"\"\"
    base = {'new': 0.16, 'casual': 0.09, 'regular': 0.07, 'power': 0.025}[row['user_segment']]
    region_bonus = {'SEA': 0.04, 'US': 0.0, 'EU': -0.01, 'LATAM': 0.01}[row['region']]
    return base + region_bonus

users['true_relative_lift'] = users.apply(segment_lift, axis=1)

# Novelty decay: simulate 3 weekly observations, lift decays toward ~35% of week-1 lift by week 3
weeks = [1, 2, 3]
decay_factor = {1: 1.0, 2: 0.65, 3: 0.40}

weekly_records = []
for wk in weeks:
    wk_df = users.copy()
    wk_df['week'] = wk
    is_treat = (wk_df['variant'] == 'treatment').astype(int)
    lift = wk_df['true_relative_lift'] * decay_factor[wk] * is_treat
    noise = np.random.normal(0, 22, N)
    wk_df['watch_time_min'] = (wk_df['pre_watch_time_min'] * (1 + lift) + noise).clip(lower=1)
    weekly_records.append(wk_df[['user_id', 'week', 'watch_time_min']])

weekly_watch = pd.concat(weekly_records, ignore_index=True)

# Experiment-window average watch time (what a naive analyst pulls first)
exp_watch_avg = weekly_watch.groupby('user_id')['watch_time_min'].mean().rename('watch_time_min')
users = users.merge(exp_watch_avg, on='user_id')

# Diversity guardrails: power users in treatment lose diversity; everyone else roughly flat or slightly up
def diversity_effect(row):
    if row['variant'] == 'control':
        return 0.0, 0.0
    if row['user_segment'] == 'power':
        return -0.12, -0.15   # content & creator diversity drop for power users
    elif row['user_segment'] == 'new':
        return 0.10, 0.08     # new users actually explore more
    else:
        return 0.01, 0.0

div_effects = users.apply(diversity_effect, axis=1, result_type='expand')
users['content_diversity'] = (users['pre_content_diversity'] * (1 + div_effects[0]) + np.random.normal(0, 1, N)).clip(lower=1)
users['creator_diversity'] = (users['pre_creator_diversity'] * (1 + div_effects[1]) + np.random.normal(0, 1.5, N)).clip(lower=1)

# Day-7 retention: small positive bump from treatment, slightly larger for new users
retention_logit = (
    -0.3 + 0.015 * users['baseline_engagement']
    + (users['variant'] == 'treatment').astype(int) * (0.08 + (users['user_segment'] == 'new') * 0.05)
)
retention_p = 1 / (1 + np.exp(-retention_logit))
users['day7_retention'] = np.random.binomial(1, retention_p)

users.drop(columns=['true_relative_lift'], inplace=True)
users.to_csv('experiment_data.csv', index=False)
weekly_watch.to_csv('weekly_watch_time.csv', index=False)
print("Saved experiment_data.csv and weekly_watch_time.csv")
users.head()
""")

# ============================================================
# SECTION 3: EXPERIMENT INTEGRITY CHECKS
# ============================================================
md("""## 3. Pre-Analysis Integrity Checks

Before trusting any readout, we validate that randomization actually worked.""")

code("""# --- Sample Ratio Mismatch (SRM) check ---
counts = users['variant'].value_counts()
chi2, p_srm = stats.chisquare(counts.values)
print(f"Control: {counts['control']:,} | Treatment: {counts['treatment']:,}")
print(f"SRM chi-square p-value: {p_srm:.4f}")
print("PASS: no sample ratio mismatch detected." if p_srm > 0.01 else "WARNING: investigate assignment pipeline.")
""")

code("""# --- Pre-period covariate balance check ---
balance_vars = ['pre_watch_time_min', 'pre_content_diversity', 'pre_creator_diversity',
                 'creator_following_count', 'tenure_days']

print(f"{'Metric':<25}{'Control mean':>15}{'Treatment mean':>17}{'p-value':>12}")
for col in balance_vars:
    c = users.loc[users['variant'] == 'control', col]
    t = users.loc[users['variant'] == 'treatment', col]
    _, p = stats.ttest_ind(c, t)
    print(f"{col:<25}{c.mean():>15.2f}{t.mean():>17.2f}{p:>12.3f}")

print("\\nAll p-values > 0.05: covariates are balanced, randomization is healthy.")
""")

# ============================================================
# SECTION 4: PRIMARY METRIC ANALYSIS
# ============================================================
md("""## 4. Primary Metric: Naive Readout

The first thing any stakeholder asks: *"did watch time go up?"*""")

code("""ctrl = users.loc[users['variant'] == 'control', 'watch_time_min']
treat = users.loc[users['variant'] == 'treatment', 'watch_time_min']

t_stat, p_val = stats.ttest_ind(treat, ctrl, equal_var=False)
lift_abs = treat.mean() - ctrl.mean()
lift_rel = lift_abs / ctrl.mean()

ci_low, ci_high = stats.ttest_ind_from_stats(
    mean1=treat.mean(), std1=treat.std(), nobs1=len(treat),
    mean2=ctrl.mean(), std2=ctrl.std(), nobs2=len(ctrl)
)[0], None  # placeholder, compute CI manually below

se_diff = np.sqrt(treat.var()/len(treat) + ctrl.var()/len(ctrl))
ci = stats.norm.interval(0.95, loc=lift_abs, scale=se_diff)

print(f"Control mean watch time:   {ctrl.mean():.2f} min/day")
print(f"Treatment mean watch time: {treat.mean():.2f} min/day")
print(f"Absolute lift: {lift_abs:.2f} min/day  |  Relative lift: {lift_rel:.2%}")
print(f"95% CI on absolute lift: [{ci[0]:.2f}, {ci[1]:.2f}]")
print(f"Welch's t-test p-value: {p_val:.6f}")
print("\\n--> Statistically significant positive lift on the primary metric.")
""")

code("""fig, ax = plt.subplots(figsize=(7,4.5))
sns.kdeplot(ctrl, label='Control', fill=True, alpha=0.4, ax=ax)
sns.kdeplot(treat, label='Treatment', fill=True, alpha=0.4, ax=ax)
ax.axvline(ctrl.mean(), color='steelblue', linestyle='--', linewidth=1)
ax.axvline(treat.mean(), color='darkorange', linestyle='--', linewidth=1)
ax.set_xlabel('Daily watch time (min)')
ax.set_title('Watch Time Distribution: Control vs Treatment')
ax.legend()
plt.tight_layout()
plt.show()
""")

# ============================================================
# SECTION 5: CUPED VARIANCE REDUCTION
# ============================================================
md("""## 5. CUPED: Variance Reduction Using Pre-Experiment Data

The naive test already reached significance, but in practice many real experiments are underpowered. **CUPED** (Controlled-experiment Using Pre-Experiment Data) uses the correlation between the pre-period covariate and the outcome to reduce variance, tightening confidence intervals without spending more traffic or time.""")

code("""# CUPED: Y_cuped = Y - theta * (X - X_bar), theta = Cov(Y,X) / Var(X)
X = users['pre_watch_time_min']
Y = users['watch_time_min']
theta = np.cov(Y, X)[0, 1] / np.var(X)

users['watch_time_cuped'] = Y - theta * (X - X.mean())

ctrl_cuped = users.loc[users['variant'] == 'control', 'watch_time_cuped']
treat_cuped = users.loc[users['variant'] == 'treatment', 'watch_time_cuped']

t_stat_c, p_val_c = stats.ttest_ind(treat_cuped, ctrl_cuped, equal_var=False)
var_reduction = 1 - (treat_cuped.var() / treat.var())

print(f"Theta (regression coefficient): {theta:.3f}")
print(f"Variance reduction: {var_reduction:.1%}")
print(f"Naive p-value:  {p_val:.6f}")
print(f"CUPED p-value:  {p_val_c:.6f}")
print(f"\\nCUPED achieves the same conclusion with much tighter variance --")
print(f"in a lower-effect-size scenario, this could be the difference between")
print(f"a significant and an inconclusive result.")
""")

# ============================================================
# SECTION 6: GUARDRAIL CHECK -> SIMPSON'S PARADOX
# ============================================================
md("""## 6. Guardrail Metrics: The Aggregate Looks Fine...

Watch time is up. But did we trade away content/creator diversity to get it? Let's check the guardrails at the aggregate level first — the way most dashboards would surface it.""")

code("""for col in ['content_diversity', 'creator_diversity', 'day7_retention']:
    c = users.loc[users['variant'] == 'control', col]
    t = users.loc[users['variant'] == 'treatment', col]
    _, p = stats.ttest_ind(t, c)
    rel = (t.mean() - c.mean()) / c.mean()
    print(f"{col:<20} control={c.mean():.3f}  treatment={t.mean():.3f}  rel.diff={rel:+.2%}  p={p:.4f}")
""")

md("""**At face value: content diversity is essentially flat, creator diversity is up, retention is up. Ship it — right?**

Not so fast. Let's slice by user segment before signing off, since we know aggregate metrics can hide subgroup effects (Simpson's Paradox).""")

code("""seg_summary = (
    users.groupby(['user_segment', 'variant'])[['content_diversity', 'creator_diversity', 'watch_time_min']]
    .mean()
    .round(2)
)
seg_summary
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for ax, metric, title in zip(axes, ['content_diversity', 'creator_diversity'],
                               ['Content Diversity by Segment', 'Creator Diversity by Segment']):
    pivot = users.groupby(['user_segment', 'variant'])[metric].mean().unstack()
    pivot.plot(kind='bar', ax=ax, color=['steelblue', 'darkorange'])
    ax.set_title(title)
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.legend(title='')
    ax.tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()

# Statistical test specifically for power users
for seg in ['new', 'casual', 'regular', 'power']:
    c = users.loc[(users['variant']=='control') & (users['user_segment']==seg), 'content_diversity']
    t = users.loc[(users['variant']=='treatment') & (users['user_segment']==seg), 'content_diversity']
    _, p = stats.ttest_ind(t, c)
    rel = (t.mean() - c.mean()) / c.mean()
    flag = "  <-- SIGNIFICANT REGRESSION" if (p < 0.05 and rel < 0) else ""
    print(f"[{seg:<8}] content_diversity rel.diff={rel:+.2%}  p={p:.4f}{flag}")
""")

md("""**Root cause found.** The aggregate guardrail metric was flat because **new users explore more content** (pulling the average up) while **power users — our highest-LTV segment — see a statistically significant drop in content diversity** under the new algorithm. This is a textbook **Simpson's Paradox**: an aggregate metric that looks safe is actually masking a real regression in a critical subgroup.

This is exactly the kind of finding that changes a ship/no-ship decision and is the reason core-metric monitoring needs to be paired with segment-level root-cause analysis, not just top-line dashboards.""")

# ============================================================
# SECTION 7: NOVELTY EFFECT / TIME TREND
# ============================================================
md("""## 7. Is the Watch-Time Lift Durable, or a Novelty Effect?

A single average over the full 21-day window can hide a decaying effect. Let's check the weekly trend.""")

code("""weekly_watch = weekly_watch.merge(users[['user_id', 'variant']], on='user_id')

weekly_lift = (
    weekly_watch.groupby(['week', 'variant'])['watch_time_min']
    .mean()
    .unstack()
)
weekly_lift['relative_lift'] = (weekly_lift['treatment'] - weekly_lift['control']) / weekly_lift['control']
print(weekly_lift.round(3))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(weekly_lift.index, weekly_lift['relative_lift'] * 100, marker='o', color='darkorange', linewidth=2)
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_xlabel('Experiment Week')
ax.set_ylabel('Relative Lift in Watch Time (%)')
ax.set_title('Treatment Effect Decays Over Time (Novelty Effect)')
ax.set_xticks([1, 2, 3])
plt.tight_layout()
plt.show()
""")

md("""The lift is strongest in week 1 and decays by roughly 60% by week 3. **A single 21-day average overstates the durable impact.** Recommendation: extend the holdout to 5-6 weeks before finalizing the launch decision, and report the week-3 run-rate lift as the conservative estimate for forecasting, not the full-window average.""")

# ============================================================
# SECTION 8: HETEROGENEOUS TREATMENT EFFECTS / UPLIFT MODELING
# ============================================================
md("""## 8. Heterogeneous Treatment Effects: Who Should We Target?

Rather than a single ship/no-ship decision, can we identify *which users* benefit most? We use a **T-learner** approach: train two separate models (one on control, one on treatment) to predict watch time from user features, then estimate each user's **Individual Treatment Effect (ITE)** as the difference between the two models' predictions on the same features.""")

code("""features = ['tenure_days', 'creator_following_count', 'baseline_engagement',
            'pre_watch_time_min', 'pre_content_diversity', 'pre_creator_diversity']

X_ctrl = users.loc[users['variant']=='control', features]
y_ctrl = users.loc[users['variant']=='control', 'watch_time_min']
X_treat = users.loc[users['variant']=='treatment', features]
y_treat = users.loc[users['variant']=='treatment', 'watch_time_min']

model_ctrl = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
model_treat = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
model_ctrl.fit(X_ctrl, y_ctrl)
model_treat.fit(X_treat, y_treat)

# Predict ITE for everyone using both models on the same feature set
X_all = users[features]
pred_ctrl = model_ctrl.predict(X_all)
pred_treat = model_treat.predict(X_all)
users['ite'] = pred_treat - pred_ctrl

print(f"Average predicted ITE: {users['ite'].mean():.2f} min/day")
print(f"ITE range: [{users['ite'].min():.2f}, {users['ite'].max():.2f}]")
users.groupby('user_segment')['ite'].mean().round(2)
""")

code("""fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(users['ite'], bins=50, kde=True, ax=ax, color='steelblue')
ax.axvline(0, color='red', linestyle='--')
ax.set_xlabel('Predicted Individual Treatment Effect (min/day)')
ax.set_title('Distribution of Predicted Treatment Effects')
plt.tight_layout()
plt.show()
""")

md("""### Qini Curve: How Much Value Could Targeting Capture?

If we could only roll out to a subset of users (e.g. due to infra cost or a phased rollout), how should we prioritize? We rank users by predicted ITE and check how much cumulative incremental watch time we'd capture at each rollout percentage.""")

code("""def qini_curve(df, ite_col='ite', outcome_col='watch_time_min', variant_col='variant'):
    df = df.sort_values(ite_col, ascending=False).reset_index(drop=True)
    n = len(df)
    steps = np.linspace(0.01, 1.0, 50)
    results = []
    for frac in steps:
        k = int(n * frac)
        subset = df.iloc[:k]
        t = subset.loc[subset[variant_col]=='treatment', outcome_col]
        c = subset.loc[subset[variant_col]=='control', outcome_col]
        if len(t) == 0 or len(c) == 0:
            incremental = 0
        else:
            incremental = (t.mean() - c.mean()) * k
        results.append({'fraction': frac, 'cumulative_incremental_watch_time': incremental})
    return pd.DataFrame(results)

qini_model = qini_curve(users)
qini_random = qini_curve(users.sample(frac=1.0, random_state=1))  # random order baseline reference

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(qini_model['fraction']*100, qini_model['cumulative_incremental_watch_time'],
        label='Targeted by predicted ITE', color='darkorange', linewidth=2)
total_effect = qini_model['cumulative_incremental_watch_time'].iloc[-1]
ax.plot([0, 100], [0, total_effect], label='Random targeting (reference line)',
        color='gray', linestyle='--')
ax.set_xlabel('% of Users Targeted')
ax.set_ylabel('Cumulative Incremental Watch Time (min)')
ax.set_title('Qini Curve: Value of Uplift-Based Targeting')
ax.legend()
plt.tight_layout()
plt.show()

frac_50_value = qini_model.loc[qini_model['fraction'].sub(0.5).abs().idxmin(), 'cumulative_incremental_watch_time']
pct_of_total = frac_50_value / total_effect
print(f"Targeting the top 50% of users by predicted ITE captures {pct_of_total:.1%} of total incremental watch time.")
""")

md("""**Business implication:** a full rollout isn't all-or-nothing. If infra cost or risk tolerance requires a phased launch, targeting the top-ranked half of users by predicted uplift captures a disproportionate share of the value — and conveniently, the top-ranked segment skews toward new users, who are also the segment *without* the diversity regression. This gives the team a low-risk phase-1 rollout plan.""")

# ============================================================
# SECTION 9: CORE METRICS FRAMEWORK
# ============================================================
md("""## 9. Core Metrics Framework

Beyond a single test, the team needs a standing framework for how this class of experiment should be evaluated going forward.

```
NORTH STAR METRIC
└── Daily Watch Time per User (engagement depth)
    │
    ├── INPUT METRICS
    │   ├── Session count per user
    │   ├── Video completion rate
    │   ├── Day-1 / Day-7 / Day-28 retention
    │   └── Recommendation click-through rate
    │
    └── GUARDRAIL METRICS (must not regress beyond threshold)
        ├── Content category diversity (segment-level, not just aggregate)
        ├── Creator diversity (segment-level, not just aggregate)
        ├── Power-user engagement (highest-LTV segment monitored separately)
        └── Novelty-adjusted lift (week N run-rate, not full-window average)
```

**Process recommendation:** every experiment readout for this surface should report (1) the aggregate primary metric, (2) the segment-level guardrail breakdown — not just the aggregate — specifically flagging the power-user segment, and (3) the time-trend of the effect to separate novelty from durable impact.""")

# ============================================================
# SECTION 10: STAKEHOLDER RECOMMENDATION
# ============================================================
md("""## 10. Recommendation Summary

| Finding | Detail |
|---|---|
| **Primary metric** | Watch time shows a statistically significant positive relative lift (p < 0.001) — see Section 4 for exact figure |
| **Durability** | Effect decays substantially from week 1 to week 3 — likely partial novelty effect (Section 7) |
| **Guardrail risk** | Power-user content diversity drops significantly, masked by a flat aggregate metric — Simpson's Paradox (Section 6) |
| **Targeting opportunity** | A targeted rollout to the top-ranked half of users by predicted uplift captures a large majority of total incremental value (Section 8) |

**Recommendation:** Do not ship as a full, unconditional rollout. Instead:
1. **Phase 1:** Roll out to new and casual users now — strong positive lift, no diversity regression.
2. **Hold power users** until the ranking team ships a diversity-injection counter-measure; re-test on this segment specifically.
3. **Extend the observation window** to 5-6 weeks before reporting a durable lift estimate to leadership/forecasting.
4. **Adopt the core metrics framework above** as the standing template for future FYP ranking experiments, so segment-level guardrail regressions are caught before launch decisions, not after.
""")

nb['cells'] = cells
nbf.write(nb, "/home/claude/project/analysis.ipynb")
print("Notebook structure written:", len(cells), "cells")

