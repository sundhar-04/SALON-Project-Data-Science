"""
End-to-End Statistical & Causal Analysis Pipeline
Coimbatore Salon & Spa Chain — A/B Test & Difference-in-Differences Analysis
"""

import json
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook", palette="deep")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "deliverables", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SERVICE_CANONICAL_MAP = {
    "Haircut & Styling": "Haircut & Styling",
    "Hair Cut - Classic": "Haircut & Styling",
    "Signature Haircut": "Haircut & Styling",
    "Style Cut & Blowdry": "Haircut & Styling",
    "Keratin Smoothening": "Keratin Smoothening",
    "Keratin Treatment": "Keratin Smoothening",
    "Smoothening (Keratin)": "Keratin Smoothening",
    "Keratin Hair Spa+": "Keratin Smoothening",
    "Global Hair Color": "Global Hair Color",
    "Full Hair Colouring": "Global Hair Color",
    "Hair Color - Global": "Global Hair Color",
    "Loreal Global Color": "Global Hair Color",
    "Ayurvedic Head Massage": "Ayurvedic Head Massage",
    "Herbal Oil Massage": "Ayurvedic Head Massage",
    "Champi Head Spa": "Ayurvedic Head Massage",
    "Head & Shoulder Spa": "Ayurvedic Head Massage",
    "Aromatherapy Body Spa": "Aromatherapy Body Spa",
    "Aroma Full Body Spa": "Aromatherapy Body Spa",
    "Relaxation Body Massage": "Aromatherapy Body Spa",
    "Aroma Therapy 75m": "Aromatherapy Body Spa",
    "Deep Cleansing Facial": "Deep Cleansing Facial",
    "Hydra Cleanse Facial": "Deep Cleansing Facial",
    "Skin Detox Facial": "Deep Cleansing Facial",
    "Classic Cleanup & Facial": "Deep Cleansing Facial",
    "Bridal Glow Package": "Bridal Glow Package",
    "Bridal Radiance Ritual": "Bridal Glow Package",
    "Pre-Bridal Glow": "Bridal Glow Package",
    "Wedding Glow Spa": "Bridal Glow Package",
    "Beard Trim & Grooming": "Beard Trim & Grooming",
    "Beard Styling": "Beard Trim & Grooming",
    "Grooming Beard & Wash": "Beard Trim & Grooming",
    "Express Beard Trim": "Beard Trim & Grooming",
}


def clean_salon_data(df):
    """Apply data hygiene fixes: canonicalize services, reclassify disguised no-shows, flag walk-ins."""
    df = df.copy()
    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    df["is_walkin"] = df["client_id"].isna() | (df["booking_channel"] == "Walk-In")
    df["service_name_canonical"] = df["service_name_raw"].map(SERVICE_CANONICAL_MAP)

    # Disguised no-shows: logged as 'Cancelled' within <= 15 mins of start (or negative = after start)
    disguised_ns = (df["status"] == "Cancelled") & (df["cancel_lead_mins"] <= 15)
    df["disguised_noshow"] = disguised_ns
    df["true_status"] = np.where(disguised_ns, "No-Show", df["status"])
    df["is_noshow_true"] = (df["true_status"] == "No-Show").astype(int)
    df["is_completed"] = (df["true_status"] == "Completed").astype(int)
    df["has_product"] = (df["product_revenue_inr"] > 0).astype(int)
    df["is_post"] = (df["appointment_date"] >= pd.Timestamp("2026-07-01")).astype(int)
    return df


def bootstrap_diff_ci(x_treat, x_ctrl, n_boot=2000, seed=42):
    """Non-parametric bootstrap 95% CI for difference in means (treat - ctrl)."""
    rng = np.random.default_rng(seed)
    n_t, n_c = len(x_treat), len(x_ctrl)
    # Vectorized bootstrap in chunks to keep memory small
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        s_t = x_treat[rng.integers(0, n_t, size=n_t)]
        s_c = x_ctrl[rng.integers(0, n_c, size=n_c)]
        diffs[b] = s_t.mean() - s_c.mean()
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), diffs


def welch_diff_ci(x_treat, x_ctrl):
    """Welch's t-test difference in means, 95% CI, and p-value."""
    m_t, m_c = x_treat.mean(), x_ctrl.mean()
    diff = m_t - m_c
    se = np.sqrt(x_treat.var(ddof=1) / len(x_treat) + x_ctrl.var(ddof=1) / len(x_ctrl))
    t_stat, p_val = stats.ttest_ind(x_treat, x_ctrl, equal_var=False)
    ci_low, ci_high = diff - 1.96 * se, diff + 1.96 * se
    return {
        "treat_mean": float(m_t),
        "ctrl_mean": float(m_c),
        "diff": float(diff),
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def main():
    results = {}

    # =========================================================================
    # 1. LOAD & CLEAN HISTORICAL DATA (~300k Coimbatore + 135k Control)
    # =========================================================================
    print("Loading and cleaning historical salon datasets...")
    df_cbe_raw = pd.read_csv(os.path.join(DATA_DIR, "salon_appointments_sales.csv"))
    df_ctl_raw = pd.read_csv(os.path.join(DATA_DIR, "control_region_appointments_sales.csv"))

    df_cbe = clean_salon_data(df_cbe_raw)
    df_ctl = clean_salon_data(df_ctl_raw)

    booked_cbe = df_cbe[~df_cbe["is_walkin"]]
    hygiene = {
        "cbe_total_rows": int(len(df_cbe)),
        "cbe_outlets": int(df_cbe["outlet_id"].nunique()),
        "ctl_total_rows": int(len(df_ctl)),
        "ctl_outlets": int(df_ctl["outlet_id"].nunique()),
        "cbe_walkin_rows": int(df_cbe["is_walkin"].sum()),
        "cbe_walkin_pct": float(df_cbe["is_walkin"].mean() * 100),
        "cbe_raw_service_variants": int(df_cbe["service_name_raw"].nunique()),
        "cbe_canonical_services": int(df_cbe["service_name_canonical"].nunique()),
        "cbe_unmapped_services": int(df_cbe["service_name_canonical"].isna().sum()),
        "cbe_booked_rows": int(len(booked_cbe)),
        "cbe_logged_noshow_rate_booked": float((booked_cbe["status"] == "No-Show").mean()),
        "cbe_disguised_noshows_count": int(booked_cbe["disguised_noshow"].sum()),
        "cbe_true_noshow_rate_booked": float(booked_cbe["is_noshow_true"].mean()),
        "cbe_daily_booked_avg": float(len(booked_cbe) / 365.0),
    }
    results["data_hygiene"] = hygiene
    print("Data hygiene summary:", json.dumps(hygiene, indent=2))

    # =========================================================================
    # 2. POWER ANALYSIS FOR NEW A/B TEST
    # =========================================================================
    p0 = hygiene["cbe_true_noshow_rate_booked"]
    daily_booked = hygiene["cbe_daily_booked_avg"]
    power_tool = NormalIndPower()
    mdes = [-0.010, -0.015, -0.020, -0.025, -0.030]
    power_table = []
    for mde in mdes:
        eff_size = proportion_effectsize(p0, p0 + mde)
        n_per_arm = int(np.ceil(power_tool.solve_power(effect_size=eff_size, power=0.80, alpha=0.05, ratio=1.0)))
        n_total = n_per_arm * 2
        days_needed = n_total / daily_booked
        power_table.append({
            "mde_pp": round(mde * 100, 2),
            "target_rate": round((p0 + mde) * 100, 2),
            "n_per_arm": n_per_arm,
            "n_total": n_total,
            "days_needed": round(days_needed, 1),
        })
    results["power_analysis"] = {
        "baseline_noshow_rate": round(p0, 4),
        "daily_booked_volume": round(daily_booked, 1),
        "alpha": 0.05,
        "power": 0.80,
        "scenarios": power_table,
    }

    # Plot Power Curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mde_grid = np.linspace(0.008, 0.035, 50)
    n_totals = [
        2 * np.ceil(power_tool.solve_power(effect_size=proportion_effectsize(p0, p0 - m), power=0.80, alpha=0.05))
        for m in mde_grid
    ]
    days_grid = [n / daily_booked for n in n_totals]
    ax.plot(mde_grid * 100, days_grid, lw=2.5, color="#1f77b4", label="Required Test Duration (Days)")
    ax.axhline(28, color="#d62728", ls="--", lw=1.5, label="4-Week Test Window (28 Days)")
    ax.axvline(1.5, color="#2ca02c", ls=":", lw=1.5, label="Primary MDE (-1.5 pp)")
    ax.set_xlabel("Minimum Detectable Effect (percentage point reduction in No-Show Rate)")
    ax.set_ylabel("Required Duration (Days across 22 Outlets)")
    ax.set_title("A/B Test Power Analysis: Duration vs. Minimum Detectable Effect (80% Power, α=0.05)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_power_curve.png"), dpi=150)
    plt.close()

    # =========================================================================
    # 3. A/B EXPERIMENT ANALYSIS (SRM, Balance, Effects, Bootstrap, CUPED)
    # =========================================================================
    print("\nAnalysing A/B Experiment Dataset...")
    df_ab = pd.read_csv(os.path.join(DATA_DIR, "ab_experiment_dataset.csv"))
    n_t = int((df_ab["treatment"] == 1).sum())
    n_c = int((df_ab["treatment"] == 0).sum())
    chi2_srm, p_srm = stats.chisquare([n_c, n_t], f_exp=[len(df_ab) / 2, len(df_ab) / 2])
    results["srm_check"] = {
        "n_control": n_c,
        "n_treatment": n_t,
        "control_pct": round(n_c / len(df_ab) * 100, 3),
        "treatment_pct": round(n_t / len(df_ab) * 100, 3),
        "chi2_stat": round(float(chi2_srm), 4),
        "p_value": round(float(p_srm), 4),
        "srm_detected": bool(p_srm < 0.01),
    }

    # Covariate balance (SMD)
    balance_vars = ["client_tenure_months", "pre_visits_6m", "pre_noshow_rate", "pre_avg_spend_inr", "is_weekend"]
    # Also add dummy indicators for outlet_tier and booking_channel
    df_bal = pd.get_dummies(df_ab[balance_vars + ["outlet_tier", "booking_channel", "treatment"]], drop_first=False)
    bal_cols = [c for c in df_bal.columns if c != "treatment"]
    balance_rows = []
    for col in bal_cols:
        xt = df_bal.loc[df_bal["treatment"] == 1, col].astype(float)
        xc = df_bal.loc[df_bal["treatment"] == 0, col].astype(float)
        pooled_sd = np.sqrt((xt.var(ddof=1) + xc.var(ddof=1)) / 2.0)
        smd = (xt.mean() - xc.mean()) / pooled_sd if pooled_sd > 0 else 0.0
        _, p_bal = stats.ttest_ind(xt, xc, equal_var=False)
        balance_rows.append({
            "covariate": col,
            "ctrl_mean": round(float(xc.mean()), 4),
            "treat_mean": round(float(xt.mean()), 4),
            "smd": round(float(smd), 4),
            "p_value": round(float(p_bal), 4),
        })
    results["balance_check"] = balance_rows

    # Plot Balance SMD
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bal_df = pd.DataFrame(balance_rows).sort_values("smd")
    ax.barh(bal_df["covariate"], bal_df["smd"], color="#4c72b0")
    ax.axvline(0, color="black", lw=1)
    ax.axvline(0.1, color="red", ls="--", lw=1, label="|SMD| = 0.10 threshold")
    ax.axvline(-0.1, color="red", ls="--", lw=1)
    ax.set_xlim(-0.15, 0.15)
    ax.set_xlabel("Standardized Mean Difference (Treatment - Control)")
    ax.set_title("Randomization Balance Check Across Pre-Treatment Covariates")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_balance_smd.png"), dpi=150)
    plt.close()

    # Treatment Effects + Bootstrap on Primary & Guardrails
    metrics_spec = [
        ("is_noshow", "Primary: No-Show Rate", df_ab),
        ("is_adv_cancel", "Guardrail: Advance Cancellation Rate", df_ab),
        ("realized_revenue_inr", "Guardrail: Revenue per Booked Appt (INR)", df_ab),
        ("realized_revenue_inr", "Guardrail: Revenue per Completed Visit (INR)", df_ab[df_ab["is_completed"] == 1]),
        ("retained_60d", "Guardrail: 60-Day Client Retention", df_ab),
    ]
    ab_effects = {}
    boot_primary_diffs = None
    for col, label, sub_df in metrics_spec:
        xt = sub_df.loc[sub_df["treatment"] == 1, col].values
        xc = sub_df.loc[sub_df["treatment"] == 0, col].values
        res = welch_diff_ci(xt, xc)
        b_low, b_high, b_diffs = bootstrap_diff_ci(xt, xc, n_boot=2000, seed=42)
        res["boot_ci_low"] = b_low
        res["boot_ci_high"] = b_high
        ab_effects[label] = res
        if label == "Primary: No-Show Rate":
            boot_primary_diffs = b_diffs
    results["ab_effects"] = ab_effects

    # Stretch: CUPED & Regression Adjustment (Lin Estimator) on Primary Metric (is_noshow)
    y = df_ab["is_noshow"].values.astype(float)
    t = df_ab["treatment"].values.astype(float)
    x_cov = df_ab["pre_noshow_rate"].values.astype(float)
    x_centered = x_cov - x_cov.mean()
    theta = np.cov(y, x_centered, ddof=1)[0, 1] / np.var(x_centered, ddof=1)
    y_cuped = y - theta * x_centered

    cuped_res = welch_diff_ci(y_cuped[t == 1], y_cuped[t == 0])
    var_raw = np.var(y[t == 0], ddof=1) / n_c + np.var(y[t == 1], ddof=1) / n_t
    var_cuped = cuped_res["se"] ** 2
    var_reduction_pct = (1.0 - var_cuped / var_raw) * 100.0

    # Multi-covariate Regression Adjustment (OLS with pre_noshow_rate, pre_visits_6m, pre_avg_spend_inr, is_weekend, outlet_tier, booking_channel)
    ols_model = smf.ols(
        "is_noshow ~ treatment + pre_noshow_rate + pre_visits_6m + pre_avg_spend_inr + is_weekend + C(outlet_tier) + C(booking_channel)",
        data=df_ab,
    ).fit(cov_type="HC1")
    ols_est = float(ols_model.params["treatment"])
    ols_se = float(ols_model.bse["treatment"])
    ols_ci = ols_model.conf_int().loc["treatment"].tolist()
    ols_var_red_pct = (1.0 - (ols_se ** 2) / var_raw) * 100.0

    results["cuped"] = {
        "theta": round(float(theta), 4),
        "raw_diff": ab_effects["Primary: No-Show Rate"]["diff"],
        "raw_se": ab_effects["Primary: No-Show Rate"]["se"],
        "raw_ci": [ab_effects["Primary: No-Show Rate"]["ci_low"], ab_effects["Primary: No-Show Rate"]["ci_high"]],
        "cuped_diff": cuped_res["diff"],
        "cuped_se": cuped_res["se"],
        "cuped_ci": [cuped_res["ci_low"], cuped_res["ci_high"]],
        "cuped_variance_reduction_pct": round(float(var_reduction_pct), 2),
        "cuped_days_saved_on_28d": round(float(28.0 * var_reduction_pct / 100.0), 1),
        "ols_adj_diff": ols_est,
        "ols_adj_se": ols_se,
        "ols_adj_ci": [float(ols_ci[0]), float(ols_ci[1])],
        "ols_variance_reduction_pct": round(float(ols_var_red_pct), 2),
    }

    # Plot Fig 3: Bootstrap distribution + Raw vs CUPED CI comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(boot_primary_diffs * 100, bins=40, kde=True, ax=axes[0], color="#2ca02c")
    axes[0].axvline(ab_effects["Primary: No-Show Rate"]["diff"] * 100, color="black", lw=2, label="Point Estimate")
    axes[0].axvline(ab_effects["Primary: No-Show Rate"]["boot_ci_low"] * 100, color="red", ls="--", label="95% Bootstrap CI")
    axes[0].axvline(ab_effects["Primary: No-Show Rate"]["boot_ci_high"] * 100, color="red", ls="--")
    axes[0].set_xlabel("No-Show Rate Change (percentage points)")
    axes[0].set_title("Bootstrap Distribution of Primary Effect (2,000 Resamples)")
    axes[0].legend()

    methods = ["Unadjusted (Welch)", "CUPED (pre_noshow_rate)", "OLS Covariate Adjusted"]
    ests = [ab_effects["Primary: No-Show Rate"]["diff"] * 100, cuped_res["diff"] * 100, ols_est * 100]
    errs = [
        1.96 * ab_effects["Primary: No-Show Rate"]["se"] * 100,
        1.96 * cuped_res["se"] * 100,
        1.96 * ols_se * 100,
    ]
    y_pos = np.arange(len(methods))
    axes[1].errorbar(ests, y_pos, xerr=errs, fmt="o", capsize=6, color="#1f77b4", markersize=8, lw=2)
    axes[1].axvline(0, color="gray", ls=":")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(methods)
    axes[1].set_xlabel("Treatment Effect on No-Show Rate (pp, 95% CI)")
    axes[1].set_title(f"Variance Reduction: CUPED ({var_reduction_pct:.1f}% smaller variance)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_ab_effects_and_cuped.png"), dpi=150)
    plt.close()

    # =========================================================================
    # 4. A/B SEGMENTATION (Outlet Tier, Booking Channel, Service Category)
    # =========================================================================
    ab_segments = []
    for seg_col in ["outlet_tier", "booking_channel", "service_category"]:
        for val, grp in df_ab.groupby(seg_col):
            xt = grp.loc[grp["treatment"] == 1, "is_noshow"].values
            xc = grp.loc[grp["treatment"] == 0, "is_noshow"].values
            r = welch_diff_ci(xt, xc)
            ab_segments.append({
                "dimension": seg_col,
                "segment": val,
                "n": int(len(grp)),
                "ctrl_rate_pct": round(r["ctrl_mean"] * 100, 2),
                "treat_rate_pct": round(r["treat_mean"] * 100, 2),
                "diff_pp": round(r["diff"] * 100, 2),
                "ci_low_pp": round(r["ci_low"] * 100, 2),
                "ci_high_pp": round(r["ci_high"] * 100, 2),
                "p_value": round(r["p_value"], 4),
            })
    results["ab_segments"] = ab_segments

    # =========================================================================
    # 5. DIFFERENCE-IN-DIFFERENCES (DiD) FOR LAST QUARTER'S CHANGE
    # =========================================================================
    print("\nRunning Difference-in-Differences (DiD) Analysis...")
    df_all = pd.concat([df_cbe, df_ctl], ignore_index=True)
    df_comp = df_all[df_all["is_completed"] == 1].copy()
    df_comp["is_treat_region"] = (df_comp["region"] == "Coimbatore").astype(int)
    df_comp["treat_post"] = df_comp["is_treat_region"] * df_comp["is_post"]

    # Naive Before-After in Coimbatore
    cbe_pre = df_comp.loc[(df_comp["is_treat_region"] == 1) & (df_comp["is_post"] == 0), "total_revenue_inr"]
    cbe_post = df_comp.loc[(df_comp["is_treat_region"] == 1) & (df_comp["is_post"] == 1), "total_revenue_inr"]
    naive_res = welch_diff_ci(cbe_post.values, cbe_pre.values)
    naive_pct = (naive_res["diff"] / naive_res["ctrl_mean"]) * 100

    # Control region Before-After
    ctl_pre = df_comp.loc[(df_comp["is_treat_region"] == 0) & (df_comp["is_post"] == 0), "total_revenue_inr"]
    ctl_post = df_comp.loc[(df_comp["is_treat_region"] == 0) & (df_comp["is_post"] == 1), "total_revenue_inr"]
    ctl_res = welch_diff_ci(ctl_post.values, ctl_pre.values)
    ctl_pct = (ctl_res["diff"] / ctl_res["ctrl_mean"]) * 100

    # Aggregate to Outlet-Week panel for clean cluster-robust DiD & Event Study
    panel = (
        df_comp.groupby(["outlet_id", "outlet_tier", "region", "is_treat_region", "week_index", "is_post", "treat_post"])
        .agg(
            mean_rev=("total_revenue_inr", "mean"),
            product_attach=("has_product", "mean"),
            n_visits=("total_revenue_inr", "count"),
        )
        .reset_index()
    )
    # 2x2 DiD with Outlet FE and Week FE, clustered by outlet_id
    did_rev = smf.ols("mean_rev ~ treat_post + C(outlet_id) + C(week_index)", data=panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel["outlet_id"]}
    )
    did_attach = smf.ols("product_attach ~ treat_post + C(outlet_id) + C(week_index)", data=panel).fit(
        cov_type="cluster", cov_kwds={"groups": panel["outlet_id"]}
    )

    rev_est = float(did_rev.params["treat_post"])
    rev_ci = did_rev.conf_int().loc["treat_post"].tolist()
    rev_p = float(did_rev.pvalues["treat_post"])

    att_est = float(did_attach.params["treat_post"])
    att_ci = did_attach.conf_int().loc["treat_post"].tolist()
    att_p = float(did_attach.pvalues["treat_post"])

    # Parallel Trends Event-Study (4-week bins relative to Q3 start week 39)
    panel["rel_period"] = ((panel["week_index"] - 39) // 4)
    # Reference period = -1 (weeks 35-38, just before Q3)
    rel_periods = sorted(panel["rel_period"].unique())
    es_terms = []
    for rp in rel_periods:
        if rp == -1:
            continue
        col_name = f"tp_{'m' if rp < 0 else 'p'}{abs(rp)}"
        panel[col_name] = ((panel["rel_period"] == rp) & (panel["is_treat_region"] == 1)).astype(int)
        es_terms.append((rp, col_name))

    es_formula = "mean_rev ~ " + " + ".join([c for _, c in es_terms]) + " + C(outlet_id) + C(week_index)"
    es_model = smf.ols(es_formula, data=panel).fit(cov_type="cluster", cov_kwds={"groups": panel["outlet_id"]})

    # Joint F-test on pre-treatment leads (rel_period < -1)
    pre_cols = [c for rp, c in es_terms if rp < -1]
    r_matrix = np.zeros((len(pre_cols), len(es_model.params)))
    for i, c in enumerate(pre_cols):
        r_matrix[i, es_model.params.index.get_loc(c)] = 1.0
    f_test_pre = es_model.f_test(r_matrix)

    # Placebo DiD in pre-period only (weeks 20-38 as fake post vs weeks 0-19 as fake pre)
    pre_panel = panel[panel["week_index"] < 39].copy()
    pre_panel["fake_post"] = (pre_panel["week_index"] >= 20).astype(int)
    pre_panel["fake_tp"] = pre_panel["is_treat_region"] * pre_panel["fake_post"]
    placebo_did = smf.ols("mean_rev ~ fake_tp + C(outlet_id) + C(week_index)", data=pre_panel).fit(
        cov_type="cluster", cov_kwds={"groups": pre_panel["outlet_id"]}
    )

    results["did_analysis"] = {
        "naive_cbe_pre_mean": round(naive_res["ctrl_mean"], 2),
        "naive_cbe_post_mean": round(naive_res["treat_mean"], 2),
        "naive_cbe_diff_inr": round(naive_res["diff"], 2),
        "naive_cbe_pct": round(naive_pct, 2),
        "ctl_pre_mean": round(ctl_res["ctrl_mean"], 2),
        "ctl_post_mean": round(ctl_res["treat_mean"], 2),
        "ctl_diff_inr": round(ctl_res["diff"], 2),
        "ctl_pct": round(ctl_pct, 2),
        "did_rev_est_inr": round(rev_est, 2),
        "did_rev_ci": [round(float(rev_ci[0]), 2), round(float(rev_ci[1]), 2)],
        "did_rev_p": round(rev_p, 4),
        "did_rev_pct_of_pre": round(rev_est / naive_res["ctrl_mean"] * 100, 2),
        "did_attach_est_pp": round(att_est * 100, 2),
        "did_attach_ci_pp": [round(float(att_ci[0] * 100), 2), round(float(att_ci[1] * 100), 2)],
        "did_attach_p": round(att_p, 4),
        "pre_trends_joint_f_stat": round(float(f_test_pre.fvalue), 4),
        "pre_trends_joint_p": round(float(f_test_pre.pvalue), 4),
        "placebo_did_est_inr": round(float(placebo_did.params["fake_tp"]), 2),
        "placebo_did_p": round(float(placebo_did.pvalues["fake_tp"]), 4),
    }

    # DiD Segmentation by Outlet Tier
    did_segments = []
    for tier in ["Flagship Mall", "High-Street", "Neighborhood"]:
        sub_p = panel[panel["outlet_tier"] == tier]
        m = smf.ols("mean_rev ~ treat_post + C(outlet_id) + C(week_index)", data=sub_p).fit(
            cov_type="cluster", cov_kwds={"groups": sub_p["outlet_id"]}
        )
        ci = m.conf_int().loc["treat_post"].tolist()
        did_segments.append({
            "outlet_tier": tier,
            "did_rev_inr": round(float(m.params["treat_post"]), 2),
            "ci_low": round(float(ci[0]), 2),
            "ci_high": round(float(ci[1]), 2),
            "p_value": round(float(m.pvalues["treat_post"]), 4),
        })
    results["did_segments"] = did_segments

    # Plot Fig 4: Weekly Parallel Trends + Event-Study Coefficients
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    weekly = panel.groupby(["week_index", "region"])["mean_rev"].mean().reset_index()
    sns.lineplot(data=weekly, x="week_index", y="mean_rev", hue="region", ax=axes[0], lw=2)
    axes[0].axvline(39, color="red", ls="--", lw=1.5, label="Q3 Change Launch (Week 39)")
    axes[0].set_xlabel("Week Index (0 = Oct 2025, 39 = Jul 2026)")
    axes[0].set_ylabel("Mean Revenue per Completed Visit (INR)")
    axes[0].set_title("Parallel Trends Check: Coimbatore vs. Control Region")
    axes[0].legend()

    es_plot_rows = [{"rel_period": -1, "est": 0.0, "low": 0.0, "high": 0.0}]
    for rp, c in es_terms:
        est = float(es_model.params[c])
        ci = es_model.conf_int().loc[c].tolist()
        es_plot_rows.append({"rel_period": rp, "est": est, "low": ci[0], "high": ci[1]})
    es_df = pd.DataFrame(es_plot_rows).sort_values("rel_period")
    axes[1].errorbar(
        es_df["rel_period"], es_df["est"],
        yerr=[es_df["est"] - es_df["low"], es_df["high"] - es_df["est"]],
        fmt="o-", capsize=4, color="#1f77b4", lw=2,
    )
    axes[1].axhline(0, color="black", ls=":")
    axes[1].axvline(-0.5, color="red", ls="--", label="Q3 Launch")
    axes[1].set_xlabel("4-Week Period Relative to Q3 Launch (-1 = Reference)")
    axes[1].set_ylabel("Event-Study Coefficient (INR, 95% CI)")
    axes[1].set_title(f"Event Study (Pre-Trends Joint F-test p = {f_test_pre.pvalue:.3f})")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_did_parallel_trends_event_study.png"), dpi=150)
    plt.close()

    # Plot Fig 5: Segment Heterogeneity (A/B & DiD)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ab_seg_df = pd.DataFrame(ab_segments)
    ab_seg_df["label"] = ab_seg_df["dimension"] + ": " + ab_seg_df["segment"]
    ab_seg_df = ab_seg_df.sort_values("diff_pp")
    axes[0].errorbar(
        ab_seg_df["diff_pp"], np.arange(len(ab_seg_df)),
        xerr=[ab_seg_df["diff_pp"] - ab_seg_df["ci_low_pp"], ab_seg_df["ci_high_pp"] - ab_seg_df["diff_pp"]],
        fmt="o", capsize=4, color="#2ca02c",
    )
    axes[0].axvline(0, color="red", ls="--")
    axes[0].set_yticks(np.arange(len(ab_seg_df)))
    axes[0].set_yticklabels(ab_seg_df["label"], fontsize=8)
    axes[0].set_xlabel("No-Show Rate Effect (pp, 95% CI)")
    axes[0].set_title("A/B Experiment: Segment Heterogeneity")

    did_seg_df = pd.DataFrame(did_segments)
    axes[1].errorbar(
        did_seg_df["did_rev_inr"], np.arange(len(did_seg_df)),
        xerr=[did_seg_df["did_rev_inr"] - did_seg_df["ci_low"], did_seg_df["ci_high"] - did_seg_df["did_rev_inr"]],
        fmt="s", capsize=5, color="#ff7f0e", markersize=8,
    )
    axes[1].axvline(0, color="red", ls="--")
    axes[1].set_yticks(np.arange(len(did_seg_df)))
    axes[1].set_yticklabels(did_seg_df["outlet_tier"])
    axes[1].set_xlabel("DiD Causal Revenue Lift per Visit (INR, 95% CI)")
    axes[1].set_title("Last Quarter DiD Impact by Outlet Tier")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_segment_heterogeneity.png"), dpi=150)
    plt.close()

    # Save results JSON
    out_json = os.path.join(DATA_DIR, "results_summary.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll analysis complete! Summary saved to {out_json}")


if __name__ == "__main__":
    main()
