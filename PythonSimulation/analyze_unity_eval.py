import csv
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# Configure crisp Japanese font & thesis styling
plt.rcParams["font.family"] = ["Meiryo", "Noto Sans JP", "Yu Gothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "unity_eval_results")
RAW_CSV = os.path.join(OUT_DIR, "raw_trials.csv")
TS_CSV = os.path.join(OUT_DIR, "unity_seed100_timeseries.csv")

COND_ORDER = [
    "TheoreticalRef",
    "UnityKanayamaSync",
    "UnityKanayamaAsync",
    "UnityOpenLoop",
    "UnityKanayamaCollision",
]

COND_LABELS_JP = {
    "TheoreticalRef": "条件1：理論目標軌道\n(K=3.0，拘束なし)",
    "UnityKanayamaSync": "条件2：同期＋Kanayama\n(K=3.0，衝突無効)",
    "UnityKanayamaAsync": "条件3：非同期＋Kanayama\n(K=0.0，衝突無効)",
    "UnityOpenLoop": "条件4：Open Loop\n(K=3.0，FBなし)",
    "UnityKanayamaCollision": "条件5：同期＋Kanayama\n(K=3.0，物理接触あり)",
}

COND_SHORT_JP = {
    "TheoreticalRef": "理論軌道\n(基準)",
    "UnityKanayamaSync": "同期＋\nKanayama",
    "UnityKanayamaAsync": "非同期＋\nKanayama",
    "UnityOpenLoop": "Open Loop\n(FBなし)",
    "UnityKanayamaCollision": "同期＋\n物理接触",
}

COND_COLORS = {
    "TheoreticalRef": "#4C72B0",
    "UnityKanayamaSync": "#2CA02C",
    "UnityKanayamaAsync": "#FF7F0E",
    "UnityOpenLoop": "#D62728",
    "UnityKanayamaCollision": "#9467BD",
}


# ========= Exact Statistical Functions (No scipy dependency required) =========
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta (Lentz's method)."""
    MAXIT = 300
    EPS = 3.0e-14
    FPMIN = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    else:
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf_two_sided(t_abs: float, df: float) -> float:
    """Two-sided p-value for Student's t-distribution."""
    if not math.isfinite(t_abs):
        return 0.0
    if df <= 0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, betainc_reg(0.5 * df, 0.5, x)))


def student_t_crit_95(df: int) -> float:
    """97.5th percentile of Student's t-distribution (for two-sided 95% CI) via bisection."""
    lo, hi = 1.5, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_sf_two_sided(mid, float(df)) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def welch_ttest(x: np.ndarray, y: np.ndarray):
    """Two-sided Welch's t-test."""
    n1, n2 = len(x), len(y)
    m1, m2 = float(np.mean(x)), float(np.mean(y))
    v1 = float(np.var(x, ddof=1))
    v2 = float(np.var(y, ddof=1))
    se2 = v1 / n1 + v2 / n2
    if se2 <= 0.0:
        return 0.0, float(n1 + n2 - 2), 1.0
    t_stat = (m1 - m2) / math.sqrt(se2)
    num = se2 * se2
    den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df = num / den if den > 0 else float(n1 + n2 - 2)
    p_val = student_t_sf_two_sided(abs(t_stat), df)
    return t_stat, df, p_val


def mann_whitney_u(x: np.ndarray, y: np.ndarray):
    """Two-sided Mann-Whitney U test with exact tie correction and continuity correction."""
    n1, n2 = len(x), len(y)
    combined = np.concatenate([x, y])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    ranks = np.empty(len(combined), dtype=np.float64)
    tie_sum = 0.0
    i = 0
    N = len(combined)
    while i < N:
        j = i + 1
        while j < N and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_sum += t * t * t - t
        i = j

    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)
    mean_u = 0.5 * n1 * n2
    var_u = (n1 * n2 / 12.0) * ((N + 1.0) - tie_sum / (N * (N - 1.0)))
    if var_u <= 0.0:
        return u1, 0.0, 1.0
    # Continuity-corrected z-score (matches scipy.stats.mannwhitneyu default)
    z = (abs(u1 - mean_u) - 0.5) / math.sqrt(var_u)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return u1, z, min(1.0, max(0.0, p_val))


def paired_ttest(x: np.ndarray, y: np.ndarray):
    """Two-sided paired t-test on d = x - y."""
    d = x - y
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    if sd_d <= 0.0:
        return 0.0, float(n - 1), 1.0, mean_d, sd_d
    t_stat = mean_d / (sd_d / math.sqrt(n))
    p_val = student_t_sf_two_sided(abs(t_stat), float(n - 1))
    return t_stat, float(n - 1), p_val, mean_d, sd_d


def wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray):
    """Two-sided Wilcoxon signed-rank test with exact tie correction."""
    d = x - y
    nz = d[d != 0.0]
    n = len(nz)
    if n == 0:
        return 0.0, 0.0, 1.0
    abs_d = np.abs(nz)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_sum += t * t * t - t
        i = j

    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_plus, w_minus)
    mean_w = n * (n + 1.0) / 4.0
    var_w = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_sum / 48.0
    if var_w <= 0.0:
        return w_stat, 0.0, 1.0
    z = abs(w_plus - mean_w) / math.sqrt(var_w)
    p_val = math.erfc(z / math.sqrt(2.0))
    return w_stat, z, min(1.0, max(0.0, p_val))


def holm_correction(p_vals):
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def summarize_array(arr: np.ndarray):
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = student_t_crit_95(n - 1) if n > 1 else 0.0
    ci_half = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    median = float(np.median(arr))
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - ci_half,
        "ci95_high": mean + ci_half,
        "ci95_half": ci_half,
        "median": median,
        "q25": q25,
        "q75": q75,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def fmt_p(p: float) -> str:
    if p < 1e-10:
        return f"{p:.2e}"
    elif p < 0.001:
        return f"{p:.3e}"
    else:
        return f"{p:.4f}"


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "n.s."


def main():
    # Self-check statistical implementation
    assert abs(student_t_sf_two_sided(2.0226909, 39.0) - 0.05) < 1e-6, "t-dist self-check failed"

    # Load raw trials
    by_cond = defaultdict(list)
    with open(RAW_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {"condition": row["condition"], "seed": int(row["seed"])}
            for k, v in row.items():
                if k not in ("condition", "seed"):
                    parsed[k] = float(v)
            by_cond[row["condition"]].append(parsed)

    for c in COND_ORDER:
        by_cond[c].sort(key=lambda r: r["seed"])
        assert len(by_cond[c]) > 0, f"Missing trials for {c}"

    metrics_list = [
        "rmse_cell", "rmse_mm", "max_err_mm", "motor_sat_pct",
        "mu_I_norm", "mu_I_phys",
        "var_I_norm", "var_I_phys",
        "var_cell_norm", "var_cell_phys",
        "tau_max_norm", "tau_max_phys",
        "overlap_pct", "coverage_pct",
        "oob_pct", "offmat_pct",
        "phys_contacts_eval", "phys_contacts_total", "min_dist_mm",
    ]

    summary = {
        "metadata": {
            "grid": "4x4 (16 cells, 1 cell = 90 dots = 6.0 unit = 122.63 mm)",
            "robots": 4,
            "seeds": [int(r["seed"]) for r in by_cond[COND_ORDER[0]]],
            "n_trials": len(by_cond[COND_ORDER[0]]),
            "total_steps": 5000,
            "transient_steps": 400,
            "eval_steps": 4600,
            "dt_phys_s": 0.02,
            "base_time_scale": 0.40,
            "dt_norm_s": 0.008,
            "eval_duration_phys_s": 92.0,
            "eval_duration_norm_s": 36.8,
            "kanayama_gains": {"gainKx": 0.5, "gainKy": 0.1, "gainKtheta": 0.5},
            "omega_ref_clamp_rad_s": 6.0,
            "v2_floor": 1e-4,
            "toio_constants": {
                "DotPerM": 411.0 / 0.560,
                "UnifiedMatScale": 15.0,
                "motor_max": 115,
                "cube_delay_s": 0.13,
                "motor_tau_s": 0.04,
            },
        },
        "conditions": {},
        "statistical_tests": {},
    }

    for cond in COND_ORDER:
        rows = by_cond[cond]
        c_dict = {"n_trials": len(rows)}
        for m in metrics_list:
            arr = np.array([r[m] for r in rows], dtype=np.float64)
            c_dict[m] = summarize_array(arr)
        cov_arr = np.array([r["coverage_pct"] for r in rows], dtype=np.float64)
        c_dict["full_coverage_100_count"] = int(np.sum(cov_arr >= 99.999))
        # Per-cell mean idleness (16 cells, normalized and physical)
        cell_means_norm = []
        cell_sds_norm = []
        cell_means_phys = []
        for cell_idx in range(1, 17):
            vals = np.array([r[f"cell_mean_norm_{cell_idx}"] for r in rows], dtype=np.float64)
            cell_means_norm.append(float(np.mean(vals)))
            cell_sds_norm.append(float(np.std(vals, ddof=1)))
            cell_means_phys.append(float(np.mean(vals) * 2.5))
        c_dict["cell_mean_idleness_norm"] = cell_means_norm
        c_dict["cell_sd_idleness_norm"] = cell_sds_norm
        c_dict["cell_mean_idleness_phys"] = cell_means_phys
        summary["conditions"][cond] = c_dict

    # Statistical tests (two-sided Welch's t-test & Mann-Whitney U-test with Holm correction)
    test_pairs = [
        ("Sync_vs_Async", "UnityKanayamaSync", "UnityKanayamaAsync"),
        ("Sync_vs_OpenLoop", "UnityKanayamaSync", "UnityOpenLoop"),
        ("Sync_vs_Collision", "UnityKanayamaSync", "UnityKanayamaCollision"),
        ("Sync_vs_Theoretical", "UnityKanayamaSync", "TheoreticalRef"),
    ]
    test_metrics = ["mu_I_norm", "var_I_norm", "tau_max_norm", "overlap_pct"]

    # Primary & auxiliary pairs: both unpaired (Welch t, Mann-Whitney U) AND paired (Paired t, Wilcoxon)
    for pair_name, c1, c2 in test_pairs:
        raw_t_p = []
        raw_u_p = []
        raw_pt_p = []
        raw_w_p = []
        entries = []
        for m in test_metrics:
            x = np.array([r[m] for r in by_cond[c1]], dtype=np.float64)
            y = np.array([r[m] for r in by_cond[c2]], dtype=np.float64)
            t_stat, df, p_t = welch_ttest(x, y)
            u_stat, z_u, p_u = mann_whitney_u(x, y)
            pt_stat, pt_df, p_pt, mean_d, sd_d = paired_ttest(x, y)
            w_stat, z_w, p_w = wilcoxon_signed_rank(x, y)
            raw_t_p.append(p_t)
            raw_u_p.append(p_u)
            raw_pt_p.append(p_pt)
            raw_w_p.append(p_w)
            entries.append({
                "metric": m,
                "cond1_mean": float(np.mean(x)),
                "cond2_mean": float(np.mean(y)),
                "diff_c1_minus_c2": mean_d,
                "paired_diff_sd": sd_d,
                "welch_t": t_stat,
                "welch_df": df,
                "p_welch": p_t,
                "mw_U": u_stat,
                "mw_z": z_u,
                "p_U": p_u,
                "paired_t": pt_stat,
                "paired_df": pt_df,
                "p_paired_t": p_pt,
                "wilcoxon_W": w_stat,
                "wilcoxon_z": z_w,
                "p_wilcoxon": p_w,
            })
        holm_t = holm_correction(raw_t_p)
        holm_u = holm_correction(raw_u_p)
        holm_pt = holm_correction(raw_pt_p)
        holm_w = holm_correction(raw_w_p)
        for idx, e in enumerate(entries):
            e["p_Holm_4"] = holm_t[idx]
            e["p_U_Holm_4"] = holm_u[idx]
            e["p_paired_Holm_4"] = holm_pt[idx]
            e["p_wilcoxon_Holm_4"] = holm_w[idx]
        summary["statistical_tests"][pair_name] = {
            "cond1": c1,
            "cond2": c2,
            "results": {e["metric"]: e for e in entries},
        }

    # Global Holm across the 8 primary hypothesis tests (Sync vs Async & Sync vs OpenLoop x 4 metrics)
    prim_keys = []
    prim_pt = []
    prim_pu = []
    prim_ppt = []
    prim_pw = []
    for pair_name in ("Sync_vs_Async", "Sync_vs_OpenLoop"):
        for m in test_metrics:
            e = summary["statistical_tests"][pair_name]["results"][m]
            prim_keys.append((pair_name, m))
            prim_pt.append(e["p_welch"])
            prim_pu.append(e["p_U"])
            prim_ppt.append(e["p_paired_t"])
            prim_pw.append(e["p_wilcoxon"])
    prim_pt_h8 = holm_correction(prim_pt)
    prim_pu_h8 = holm_correction(prim_pu)
    prim_ppt_h8 = holm_correction(prim_ppt)
    prim_pw_h8 = holm_correction(prim_pw)
    for idx, (pair_name, m) in enumerate(prim_keys):
        summary["statistical_tests"][pair_name]["results"][m]["p_Holm_8"] = prim_pt_h8[idx]
        summary["statistical_tests"][pair_name]["results"][m]["p_U_Holm_8"] = prim_pu_h8[idx]
        summary["statistical_tests"][pair_name]["results"][m]["p_paired_Holm_8"] = prim_ppt_h8[idx]
        summary["statistical_tests"][pair_name]["results"][m]["p_wilcoxon_Holm_8"] = prim_pw_h8[idx]

    # Save JSON
    json_path = os.path.join(OUT_DIR, "unity_summary_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Save Summary CSV
    csv_path = os.path.join(OUT_DIR, "unity_summary_metrics.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = [
            "condition", "n_trials",
            "rmse_cell_mean", "rmse_cell_sd", "rmse_mm_mean", "rmse_mm_sd", "max_err_mm_mean", "max_err_mm_sd",
            "motor_sat_pct_mean", "motor_sat_pct_sd",
            "mu_I_norm_mean", "mu_I_norm_sd", "mu_I_norm_ci95_low", "mu_I_norm_ci95_high", "mu_I_norm_median",
            "mu_I_phys_mean", "mu_I_phys_sd", "mu_I_phys_ci95_low", "mu_I_phys_ci95_high", "mu_I_phys_median",
            "var_I_norm_mean", "var_I_norm_sd", "var_I_phys_mean", "var_I_phys_sd",
            "var_cell_norm_mean", "var_cell_norm_sd", "var_cell_phys_mean", "var_cell_phys_sd",
            "tau_max_norm_mean", "tau_max_norm_sd", "tau_max_norm_ci95_low", "tau_max_norm_ci95_high", "tau_max_norm_median",
            "tau_max_phys_mean", "tau_max_phys_sd", "tau_max_phys_ci95_low", "tau_max_phys_ci95_high", "tau_max_phys_median",
            "overlap_pct_mean", "overlap_pct_sd", "overlap_pct_ci95_low", "overlap_pct_ci95_high", "overlap_pct_median",
            "coverage_pct_mean", "coverage_pct_sd", "full_coverage_100_count",
            "oob_pct_mean", "offmat_pct_mean",
            "phys_contacts_eval_mean", "phys_contacts_eval_sd", "phys_contacts_eval_median",
            "min_dist_mm_mean", "min_dist_mm_sd", "min_dist_mm_min",
        ] + [f"cell_{i}_mu_norm" for i in range(1, 17)]
        writer.writerow(header)
        for cond in COND_ORDER:
            cd = summary["conditions"][cond]
            row = [
                cond, cd["n_trials"],
                f"{cd['rmse_cell']['mean']:.6f}", f"{cd['rmse_cell']['sd']:.6f}",
                f"{cd['rmse_mm']['mean']:.4f}", f"{cd['rmse_mm']['sd']:.4f}",
                f"{cd['max_err_mm']['mean']:.4f}", f"{cd['max_err_mm']['sd']:.4f}",
                f"{cd['motor_sat_pct']['mean']:.4f}", f"{cd['motor_sat_pct']['sd']:.4f}",
                f"{cd['mu_I_norm']['mean']:.6f}", f"{cd['mu_I_norm']['sd']:.6f}",
                f"{cd['mu_I_norm']['ci95_low']:.6f}", f"{cd['mu_I_norm']['ci95_high']:.6f}", f"{cd['mu_I_norm']['median']:.6f}",
                f"{cd['mu_I_phys']['mean']:.6f}", f"{cd['mu_I_phys']['sd']:.6f}",
                f"{cd['mu_I_phys']['ci95_low']:.6f}", f"{cd['mu_I_phys']['ci95_high']:.6f}", f"{cd['mu_I_phys']['median']:.6f}",
                f"{cd['var_I_norm']['mean']:.6f}", f"{cd['var_I_norm']['sd']:.6f}",
                f"{cd['var_I_phys']['mean']:.6f}", f"{cd['var_I_phys']['sd']:.6f}",
                f"{cd['var_cell_norm']['mean']:.6f}", f"{cd['var_cell_norm']['sd']:.6f}",
                f"{cd['var_cell_phys']['mean']:.6f}", f"{cd['var_cell_phys']['sd']:.6f}",
                f"{cd['tau_max_norm']['mean']:.6f}", f"{cd['tau_max_norm']['sd']:.6f}",
                f"{cd['tau_max_norm']['ci95_low']:.6f}", f"{cd['tau_max_norm']['ci95_high']:.6f}", f"{cd['tau_max_norm']['median']:.6f}",
                f"{cd['tau_max_phys']['mean']:.6f}", f"{cd['tau_max_phys']['sd']:.6f}",
                f"{cd['tau_max_phys']['ci95_low']:.6f}", f"{cd['tau_max_phys']['ci95_high']:.6f}", f"{cd['tau_max_phys']['median']:.6f}",
                f"{cd['overlap_pct']['mean']:.4f}", f"{cd['overlap_pct']['sd']:.4f}",
                f"{cd['overlap_pct']['ci95_low']:.4f}", f"{cd['overlap_pct']['ci95_high']:.4f}", f"{cd['overlap_pct']['median']:.4f}",
                f"{cd['coverage_pct']['mean']:.4f}", f"{cd['coverage_pct']['sd']:.4f}", cd["full_coverage_100_count"],
                f"{cd['oob_pct']['mean']:.4f}", f"{cd['offmat_pct']['mean']:.4f}",
                f"{cd['phys_contacts_eval']['mean']:.2f}", f"{cd['phys_contacts_eval']['sd']:.2f}", f"{cd['phys_contacts_eval']['median']:.1f}",
                f"{cd['min_dist_mm']['mean']:.3f}", f"{cd['min_dist_mm']['sd']:.3f}", f"{cd['min_dist_mm']['min']:.3f}",
            ] + [f"{v:.6f}" for v in cd["cell_mean_idleness_norm"]]
            writer.writerow(row)

    # ========= Print Console Summary =========
    print("=== UNITY 4-ROBOT HIERARCHICAL CHUA EVALUATION SUMMARY (N=40, seed=100..139) ===")
    for cond in COND_ORDER:
        cd = summary["conditions"][cond]
        print(
            f"{cond:24s} | RMSE={cd['rmse_mm']['mean']:6.2f}±{cd['rmse_mm']['sd']:5.2f}mm ({cd['rmse_cell']['mean']:.3f}cell) "
            f"| Sat={cd['motor_sat_pct']['mean']:4.2f}% "
            f"| muI_n={cd['mu_I_norm']['mean']:5.3f}±{cd['mu_I_norm']['sd']:5.3f}s (p={cd['mu_I_phys']['mean']:6.3f}s) "
            f"| varI_n={cd['var_I_norm']['mean']:6.2f}±{cd['var_I_norm']['sd']:5.2f} "
            f"| tauMax_n={cd['tau_max_norm']['mean']:5.2f}±{cd['tau_max_norm']['sd']:4.2f}s "
            f"| Olap={cd['overlap_pct']['mean']:5.2f}±{cd['overlap_pct']['sd']:4.2f}% "
            f"| Cov={cd['coverage_pct']['mean']:5.2f}% ({cd['full_coverage_100_count']}/40) "
            f"| Cnt={cd['phys_contacts_eval']['mean']:5.1f} | MinD={cd['min_dist_mm']['mean']:4.1f}mm"
        )

    print("\n=== STATISTICAL TESTS (Unpaired Welch/MW-U & Paired t/Wilcoxon, Holm m=4) ===")
    for pair_name in ("Sync_vs_Async", "Sync_vs_OpenLoop", "Sync_vs_Collision", "Sync_vs_Theoretical"):
        print(f"-- {pair_name} --")
        for m in test_metrics:
            e = summary["statistical_tests"][pair_name]["results"][m]
            print(
                f"  {m:13s}: diff={e['diff_c1_minus_c2']:+7.3f}±{e['paired_diff_sd']:6.3f} | "
                f"Welch p_H4={fmt_p(e['p_Holm_4'])} | MW-U p_H4={fmt_p(e['p_U_Holm_4'])} | "
                f"PairT t={e['paired_t']:+7.3f} p={fmt_p(e['p_paired_t'])} p_H4={fmt_p(e['p_paired_Holm_4'])} | "
                f"Wilcox W={e['wilcoxon_W']:5.1f} p={fmt_p(e['p_wilcoxon'])} p_H4={fmt_p(e['p_wilcoxon_Holm_4'])}"
            )

    # ========= Figure 1: unity_nonholonomic_patrol_eval.png =========
    generate_main_eval_figure(by_cond, summary)

    # ========= Figure 2: unity_nonholonomic_idleness_heatmap.png =========
    generate_heatmap_figure(summary)


def generate_main_eval_figure(by_cond, summary):
    ts = np.genfromtxt(TS_CSV, delimiter=",", names=True)
    t_phys = ts["t_phys"]
    t_norm = ts["t_norm"]

    fig = plt.figure(figsize=(16.5, 11.6))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.02, 1.15],
        hspace=0.40, wspace=0.25, left=0.06, right=0.98, top=0.92, bottom=0.07
    )

    robot_colors = ["#1f77b4", "#e64b35", "#00a087", "#8c3fd9"]

    # --- Panel (a): 4-robot Reference vs Unity Actual Trajectories (seed=100, eval window) ---
    ax_a = fig.add_subplot(gs[0, 0])
    # Draw 4x4 grid
    for g in range(5):
        lw = 1.6 if g in (0, 4) else 0.8
        col = "#222222" if g in (0, 4) else "#999999"
        ax_a.plot([g, g], [0, 4], color=col, lw=lw, zorder=1)
        ax_a.plot([0, 4], [g, g], color=col, lw=lw, zorder=1)

    eval_slice = slice(400, 5000, 2)
    for r in range(4):
        rx = ts[f"ref_gx_{r}"][eval_slice]
        ry = ts[f"ref_gy_{r}"][eval_slice]
        kx = ts[f"kan_gx_{r}"][eval_slice]
        ky = ts[f"kan_gy_{r}"][eval_slice]
        ax_a.plot(rx, ry, "--", color=robot_colors[r], lw=1.0, alpha=0.55, zorder=2)
        ax_a.plot(kx, ky, "-", color=robot_colors[r], lw=1.55, alpha=0.88, zorder=3,
                  label=f"R{r+1} 実軌跡")
        ax_a.scatter([kx[-1]], [ky[-1]], s=55, color=robot_colors[r], edgecolor="black", lw=0.8, zorder=5)

    # Add dummy legend handle for dashed target trajectory
    ax_a.plot([], [], "--", color="#444444", lw=1.2, label="理論目標軌道 (破線)")
    ax_a.set_xlim(-0.15, 4.15)
    ax_a.set_ylim(-0.15, 4.15)
    ax_a.set_aspect("equal")
    ax_a.set_xticks([0, 1, 2, 3, 4])
    ax_a.set_yticks([0, 1, 2, 3, 4])
    ax_a.set_xlabel("グリッド座標 $X_{\\mathrm{grid}}$ [cell]（1 cell = 122.6 mm）", fontsize=10.5)
    ax_a.set_ylabel("グリッド座標 $Y_{\\mathrm{grid}}$ [cell]", fontsize=10.5)
    ax_a.set_title("(a) 4台理論目標軌道（破線）と Unity 実走行軌跡（実線，seed=100）", fontsize=11.5, fontweight="bold", pad=8)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.8, frameon=True, handlelength=2.0)

    # --- Panel (b): Stacked Tracking Error & Motor Commands (seed=100) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.30)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)

    errs = np.vstack([ts[f"kan_err_mm_{r}"] for r in range(4)])
    mean_err = np.mean(errs, axis=0)
    ol_errs = np.mean(np.vstack([ts[f"ol_err_mm_{r}"] for r in range(4)]), axis=0)

    for r in range(4):
        ax_b1.plot(t_phys, errs[r], color=robot_colors[r], lw=0.9, alpha=0.55, label=f"R{r+1}")
    ax_b1.plot(t_phys, mean_err, color="black", lw=1.6, label="4台平均 (Kanayama)")
    ax_b1.axvline(8.0, color="#666666", ls=":", lw=1.2)
    ax_b1.text(8.8, 108, "評価区間開始\n(t = 8.0 s)", fontsize=8.5, color="#444444", va="top")
    ax_b1.set_ylim(0, 125)
    ax_b1.set_ylabel("位置追従誤差 [mm]", fontsize=10)
    ax_b1.set_title("(b) 位置追従誤差の収束と左右モータ指令推移（同期＋Kanayama，seed=100）", fontsize=11.5, fontweight="bold", pad=8)
    ax_b1.grid(True, alpha=0.25)
    ax_b1.legend(loc="upper right", ncol=5, fontsize=8.2, frameon=True)

    # Motor commands (show R1 left/right & overall min/max envelope across 4 robots)
    all_uL = np.vstack([ts[f"kan_uL_{r}"] for r in range(4)])
    all_uR = np.vstack([ts[f"kan_uR_{r}"] for r in range(4)])
    u_min = np.minimum(all_uL.min(axis=0), all_uR.min(axis=0))
    u_max = np.maximum(all_uL.max(axis=0), all_uR.max(axis=0))
    ax_b2.fill_between(t_phys, u_min, u_max, color="#4C72B0", alpha=0.20, label="4台全モータ指令範囲")
    ax_b2.plot(t_phys, ts["kan_uL_0"], color="#1f77b4", lw=1.0, alpha=0.9, label="R1 左指令 $u_L$")
    ax_b2.plot(t_phys, ts["kan_uR_0"], color="#e64b35", lw=0.9, alpha=0.85, ls="--", label="R1 右指令 $u_R$")
    ax_b2.axhline(115, color="#cc0000", ls="-.", lw=1.1, label="モータ上限 ±115")
    ax_b2.axhline(-115, color="#cc0000", ls="-.", lw=1.1)
    ax_b2.axvline(8.0, color="#666666", ls=":", lw=1.2)
    ax_b2.set_ylim(-130, 130)
    ax_b2.set_xlim(0, 100)
    ax_b2.set_xlabel("物理シミュレーション時間 $t_{\\mathrm{phys}}$ [s]（正規化時間 0〜40 $\\tau$ に対応）", fontsize=10)
    ax_b2.set_ylabel("モータ指令 $u_L, u_R$", fontsize=10)
    ax_b2.grid(True, alpha=0.25)
    ax_b2.legend(loc="lower right", ncol=4, fontsize=8.0, frameon=True)

    # --- Panel (c): 3 Subplots comparing all 5 conditions (mu_I, tau_max, overlap_pct) ---
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.26)
    panel_specs = [
        ("mu_I_norm", "平均未訪問時間 $\\mu_I$ [$\\tau$]（正規化時間）", "平均未訪問時間 $\\mu_I$"),
        ("tau_max_norm", "最大未訪問時間 $\\tau_{\\max}$ [$\\tau$]（正規化時間）", "最大未訪問時間 $\\tau_{\\max}$"),
        ("overlap_pct", "ロボット重複率 $O_{\\mathrm{lap}}$ [%]", "重複率 $O_{\\mathrm{lap}}$"),
    ]
    short_labels = [COND_SHORT_JP[c] for c in COND_ORDER]
    colors = [COND_COLORS[c] for c in COND_ORDER]

    for idx, (m_key, ylabel, sub_title) in enumerate(panel_specs):
        ax_c = fig.add_subplot(gs_c[0, idx])
        data = [np.array([r[m_key] for r in by_cond[c]], dtype=np.float64) for c in COND_ORDER]

        bp = ax_c.boxplot(
            data,
            positions=np.arange(len(COND_ORDER)),
            widths=0.52,
            patch_artist=True,
            showfliers=True,
            flierprops=dict(marker="o", markersize=3.5, alpha=0.45, markeredgecolor="#555555"),
            medianprops=dict(color="black", linewidth=1.6),
            whiskerprops=dict(color="#444444", linewidth=1.1),
            capprops=dict(color="#444444", linewidth=1.1),
        )
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
            patch.set_edgecolor("#222222")

        # Overlay means as diamonds with concise text annotations
        means = [float(np.mean(d)) for d in data]
        ax_c.scatter(np.arange(len(COND_ORDER)), means, marker="D", s=34, color="white", edgecolor="black", lw=1.1, zorder=5, label="平均値")

        y_top = max(float(np.max(d)) for d in data)
        ax_c.set_ylim(0, y_top * 1.24)

        for xi, (d, mu) in enumerate(zip(data, means)):
            y_pos = float(np.percentile(d, 75)) + y_top * 0.035
            if xi == 3 and m_key == "mu_I_norm":
                y_pos = float(np.max(d)) + y_top * 0.025
            else:
                y_pos = float(np.max(d)) + y_top * 0.02
            txt = f"{mu:.2f}" if m_key != "overlap_pct" else f"{mu:.1f}%"
            ax_c.text(xi, min(y_pos, y_top * 1.13), txt, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222")

        # Significance bracket: Condition 2 (idx=1) vs Condition 3 (idx=2) using Welch t-test (Holm)
        p_sync_async = summary["statistical_tests"]["Sync_vs_Async"]["results"][m_key]["p_Holm_4"]
        stars = sig_stars(p_sync_async)
        br_y = y_top * 1.15
        if m_key == "tau_max_norm":
            br_y = y_top * 1.14
        ax_c.plot([1, 1, 2, 2], [br_y - y_top * 0.02, br_y, br_y, br_y - y_top * 0.02], color="#111111", lw=1.1)
        ax_c.text(1.5, br_y + y_top * 0.008, f"{stars} (p_Holm={fmt_p(p_sync_async)})", ha="center", va="bottom", fontsize=7.8, color="#111111")

        ax_c.set_xticks(np.arange(len(COND_ORDER)))
        ax_c.set_xticklabels(short_labels, fontsize=8.4)
        ax_c.set_ylabel(ylabel, fontsize=9.8)
        ax_c.set_title(f"(c-{idx+1}) {sub_title}（n=40試行）", fontsize=10.8, fontweight="bold", pad=6)
        ax_c.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Unity 非ホロノミック4台ロボットによる階層的90°回転Chua巡回の定量評価（4×4マス，40試行統計）",
        fontsize=13.5, fontweight="bold", y=0.975
    )

    out_png = os.path.join(OUT_DIR, "unity_nonholonomic_patrol_eval.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def generate_heatmap_figure(summary):
    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.4), gridspec_kw={"wspace": 0.22, "left": 0.03, "right": 0.92, "top": 0.80, "bottom": 0.10})

    # Common color scale up to 12.0 s covering all 5 conditions (including Open Loop 8.0-11.4 s) without saturation
    grids_norm = {}
    for cond in COND_ORDER:
        arr = np.array(summary["conditions"][cond]["cell_mean_idleness_norm"], dtype=np.float64).reshape(4, 4)
        grids_norm[cond] = arr

    vmax_cap = 12.0

    im_ref = None
    for idx, cond in enumerate(COND_ORDER):
        ax = axes[idx]
        mat = grids_norm[cond]
        # row 0 = bottom (Y_grid in [0,1]), so origin='lower' puts Y_grid upward matching Figure (a)!
        im = ax.imshow(mat, origin="lower", cmap="YlOrRd", vmin=0.0, vmax=vmax_cap, aspect="equal")
        if idx == 0:
            im_ref = im

        for r in range(4):
            for c in range(4):
                val_n = mat[r, c]
                val_p = val_n * 2.5
                txt_col = "white" if val_n > vmax_cap * 0.58 else "#111111"
                ax.text(
                    c, r, f"{val_n:.2f}$\\tau$\n({val_p:.1f}s)",
                    ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col
                )

        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["1", "2", "3", "4"], fontsize=9)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["1", "2", "3", "4"], fontsize=9)
        ax.set_xlabel("列 (col)", fontsize=9.2)
        if idx == 0:
            ax.set_ylabel("行 (row)", fontsize=9.2)
        mu_n = summary["conditions"][cond]["mu_I_norm"]["mean"]
        var_c = summary["conditions"][cond]["var_cell_norm"]["mean"]
        ax.set_title(
            f"{COND_LABELS_JP[cond]}\n$\\mu_I={mu_n:.2f}\\tau$，$\\sigma_{{\\mathrm{{cell}}}}^2={var_c:.2f}\\tau^2$",
            fontsize=9.3, fontweight="bold", pad=8
        )

    cbar_ax = fig.add_axes([0.935, 0.14, 0.014, 0.63])
    cbar = fig.colorbar(im_ref, cax=cbar_ax)
    cbar.set_label("正規化平均未訪問時間 [$\\tau$]（全条件共通スケール 0〜12 $\\tau$）", fontsize=9.2)

    fig.suptitle(
        "条件別 4×4 マス平均未訪問時間ヒートマップ（40試行平均，上段：正規化時間 [$\\tau$]，下段括弧：物理時間 [s]）",
        fontsize=12.5, fontweight="bold", y=0.96
    )

    out_png = os.path.join(OUT_DIR, "unity_nonholonomic_idleness_heatmap.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


if __name__ == "__main__":
    main()
