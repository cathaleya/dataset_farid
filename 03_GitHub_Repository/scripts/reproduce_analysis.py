"""
Reproducible Psychometric, Inferential, and Persona Cross-Tabulation Analysis
Manuscript: Differentiating Teacher Professional Development through Data-Driven Personas:
            A Triangulated Framework for Cross-Curricular Numeracy Integration (SSHO-D-26-05353)
Ethical Clearance: No. 871/UN39.14/PT.01.05/VI/2026 (LPPM Universitas Negeri Jakarta)
"""

import os
from math import lgamma
import numpy as np
import pandas as pd
from scipy import stats

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tna_survey_anonymized_N52.csv")
df = pd.read_csv(DATA_PATH)
print(f"Loaded anonymized TNA & Persona dataset: N = {len(df)} teachers")

def cronbach_alpha(data: pd.DataFrame) -> float:
    d = data.dropna()
    k = d.shape[1]
    item_vars = d.var(axis=0, ddof=1)
    total_var = d.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_vars.sum() / total_var)

def mcdonald_omega(data: pd.DataFrame) -> float:
    d = data.dropna()
    corr = d.corr().values
    eigvals, eigvecs = np.linalg.eigh(corr)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    loadings = eigvecs[:, 0] * np.sqrt(max(eigvals[0], 0))
    if np.sum(loadings) < 0:
        loadings = -loadings
    uniq = np.clip(1 - loadings ** 2, 0.001, 1.0)
    sum_l2 = (np.sum(loadings)) ** 2
    return sum_l2 / (sum_l2 + np.sum(uniq))

print("\n=== 1. INTERNAL CONSISTENCY RELIABILITY (N = 52) ===")
all_pos = [
    "Q1_Freq_Integ", "Q2_Ease_Task", "Q3_Collab_Freq", "Q4_Facilitate",
    "Q5_Concept_Und", "Q6_Self_Efficacy", "Q7_Growth_Mindset",
    "Q8_Tech_Use", "Q9_Motivation", "Q10_Principal_Sup", "Q12_Collab_Qual",
]
print(f"Overall 11 positive Likert items: alpha = {cronbach_alpha(df[all_pos]):.3f}, omega = {mcdonald_omega(df[all_pos]):.3f}")

subscales = {
    "Numeracy Practice & Task Design (Q1, Q2, Q4)": ["Q1_Freq_Integ", "Q2_Ease_Task", "Q4_Facilitate"],
    "Conceptual Understanding, Self-Efficacy & Motivation (Q5, Q6, Q7, Q9)": ["Q5_Concept_Und", "Q6_Self_Efficacy", "Q7_Growth_Mindset", "Q9_Motivation"],
    "Collaboration & Institutional Support (Q3, Q10, Q12)": ["Q3_Collab_Freq", "Q10_Principal_Sup", "Q12_Collab_Qual"],
}
for label, cols in subscales.items():
    print(f"  {label}: alpha = {cronbach_alpha(df[cols]):.3f}, omega = {mcdonald_omega(df[cols]):.3f}")

print("\n=== 2. DESCRIPTIVE STATISTICS (N = 52) ===")
for col in all_pos + ["Q11_Workload"]:
    s = df[col].dropna()
    print(f"  {col:18s}: M = {s.mean():.2f}, SD = {s.std(ddof=1):.2f}, Mdn = {s.median():.1f}, IQR = {s.quantile(0.75) - s.quantile(0.25):.2f}")

def run_mann_whitney(group_col: str, g1, g2, vars_list):
    print(f"\n=== MANN-WHITNEY U: {g1} vs. {g2} ===")
    for col in vars_list:
        s1 = df[df[group_col] == g1][col].dropna()
        s2 = df[df[group_col] == g2][col].dropna()
        u_stat, p_val = stats.mannwhitneyu(s1, s2, alternative="two-sided")
        r_rb = 1 - (2 * u_stat) / (len(s1) * len(s2))
        print(f"  {col:18s}: {g1}(n={len(s1)}) M={s1.mean():.2f} vs {g2}(n={len(s2)}) M={s2.mean():.2f} | U={u_stat:.1f}, p={p_val:.4f}, r={r_rb:.3f}")

key_vars = ["Q5_Concept_Und", "Q6_Self_Efficacy", "Q1_Freq_Integ", "Q2_Ease_Task", "Q4_Facilitate", "Q8_Tech_Use", "Q9_Motivation"]
run_mann_whitney("School_Sector", "Public", "Private", key_vars)
run_mann_whitney("Is_Math", True, False, key_vars)

print("\n=== 3. SPEARMAN CORRELATIONS (N = 52) ===")
corr_vars = ["Q5_Concept_Und", "Q6_Self_Efficacy", "Q1_Freq_Integ", "Q2_Ease_Task", "Q8_Tech_Use", "Q9_Motivation", "Exp_Years"]
for i, c1 in enumerate(corr_vars):
    for c2 in corr_vars[i + 1:]:
        rho, p = stats.spearmanr(df[c1], df[c2], nan_policy="omit")
        if p < 0.05 or "Exp_Years" in (c1, c2):
            print(f"  {c1:18s} <-> {c2:18s}: rho = {rho:+.3f}, p = {p:.4f}")

print("\n=== 4. PERSONA COUNTS & SCHOOL SECTOR CROSS-TABULATION (N = 52) ===")
ct = pd.crosstab(df["Persona"], df["School_Sector"], margins=True)
print(ct)

obs = pd.crosstab(df["Persona"], df["School_Sector"]).values
chi2, p_chi2, dof, _ = stats.chi2_contingency(obs)

def log_prob(tbl):
    n = tbl.sum()
    num = sum(lgamma(r + 1) for r in tbl.sum(axis=1)) + sum(lgamma(c + 1) for c in tbl.sum(axis=0))
    den = lgamma(n + 1) + sum(lgamma(x + 1) for x in tbl.flatten())
    return num - den

p_obs = log_prob(obs)
rng = np.random.default_rng(42)
labels = np.array([0] * int(obs[:, 0].sum()) + [1] * int(obs[:, 1].sum()))
row_sizes = obs.sum(axis=1)
cuts = np.cumsum(row_sizes)[:-1]
n_sim = 200000
cnt = 0
for _ in range(n_sim):
    perm = rng.permutation(labels)
    tbl = np.array([[(g == 0).sum(), (g == 1).sum()] for g in np.split(perm, cuts)])
    if log_prob(tbl) <= p_obs + 1e-12:
        cnt += 1
print(f"\nChi-square({dof}) = {chi2:.2f}, p = {p_chi2:.3f}; Fisher-Freeman-Halton exact (MC {n_sim}) p = {cnt / n_sim:.3f}")
