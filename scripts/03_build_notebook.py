"""
Builds the deliverable Jupyter Notebook:
deliverables/02_salon_experiment_causal_analysis.ipynb
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(BASE_DIR, "deliverables", "02_salon_experiment_causal_analysis.ipynb")


def md_cell(text):
    lines = [line + "\n" for line in text.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code):
    lines = [line + "\n" for line in code.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


cells = [
    md_cell(
        "# Coimbatore Salon & Spa Chain: Experimentation & Causal Analysis\n\n"
        "**Scope:**\n"
        "1. Data Hygiene & Auditing (300,000 rows across 22 Coimbatore outlets + 135,000 control-region rows)\n"
        "2. A/B Test Power Analysis & Design\n"
        "3. Experiment Evaluation: SRM, Covariate Balance, Welch t-test & Bootstrap 95% CIs\n"
        "4. Stretch: CUPED & OLS Regression Adjustment\n"
        "5. Difference-in-Differences (DiD) & Parallel Trends Check for Last Quarter's Change\n"
        "6. Segment Heterogeneity & Threats to Validity"
    ),
    code_cell(
        "import json\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from scipy import stats\n"
        "import statsmodels.formula.api as smf\n"
        "from statsmodels.stats.power import NormalIndPower\n"
        "from statsmodels.stats.proportion import proportion_effectsize\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n\n"
        "sns.set_theme(style='whitegrid', context='notebook')\n"
        "DATA_DIR = '../data'\n"
        "FIG_DIR = './figures'\n"
    ),
    md_cell(
        "## 1. Data Hygiene & Auditing\n"
        "We address three known operational data quality issues:\n"
        "- **No-shows marked as cancellations:** Booked appointments logged as `Cancelled` with `cancel_lead_mins <= 15`.\n"
        "- **Outlet-specific service names:** 32 raw variants mapped to 8 canonical services.\n"
        "- **Walk-ins without `client_id`:** Flagged via `is_walkin` and excluded from client-level retention denominators."
    ),
    code_cell(
        "SERVICE_CANONICAL_MAP = {\n"
        "    'Haircut & Styling': 'Haircut & Styling', 'Hair Cut - Classic': 'Haircut & Styling',\n"
        "    'Signature Haircut': 'Haircut & Styling', 'Style Cut & Blowdry': 'Haircut & Styling',\n"
        "    'Keratin Smoothening': 'Keratin Smoothening', 'Keratin Treatment': 'Keratin Smoothening',\n"
        "    'Smoothening (Keratin)': 'Keratin Smoothening', 'Keratin Hair Spa+': 'Keratin Smoothening',\n"
        "    'Global Hair Color': 'Global Hair Color', 'Full Hair Colouring': 'Global Hair Color',\n"
        "    'Hair Color - Global': 'Global Hair Color', 'Loreal Global Color': 'Global Hair Color',\n"
        "    'Ayurvedic Head Massage': 'Ayurvedic Head Massage', 'Herbal Oil Massage': 'Ayurvedic Head Massage',\n"
        "    'Champi Head Spa': 'Ayurvedic Head Massage', 'Head & Shoulder Spa': 'Ayurvedic Head Massage',\n"
        "    'Aromatherapy Body Spa': 'Aromatherapy Body Spa', 'Aroma Full Body Spa': 'Aromatherapy Body Spa',\n"
        "    'Relaxation Body Massage': 'Aromatherapy Body Spa', 'Aroma Therapy 75m': 'Aromatherapy Body Spa',\n"
        "    'Deep Cleansing Facial': 'Deep Cleansing Facial', 'Hydra Cleanse Facial': 'Deep Cleansing Facial',\n"
        "    'Skin Detox Facial': 'Deep Cleansing Facial', 'Classic Cleanup & Facial': 'Deep Cleansing Facial',\n"
        "    'Bridal Glow Package': 'Bridal Glow Package', 'Bridal Radiance Ritual': 'Bridal Glow Package',\n"
        "    'Pre-Bridal Glow': 'Bridal Glow Package', 'Wedding Glow Spa': 'Bridal Glow Package',\n"
        "    'Beard Trim & Grooming': 'Beard Trim & Grooming', 'Beard Styling': 'Beard Trim & Grooming',\n"
        "    'Grooming Beard & Wash': 'Beard Trim & Grooming', 'Express Beard Trim': 'Beard Trim & Grooming',\n"
        "}\n\n"
        "def clean_salon_data(df):\n"
        "    df = df.copy()\n"
        "    df['appointment_date'] = pd.to_datetime(df['appointment_date'])\n"
        "    df['is_walkin'] = df['client_id'].isna() | (df['booking_channel'] == 'Walk-In')\n"
        "    df['service_name_canonical'] = df['service_name_raw'].map(SERVICE_CANONICAL_MAP)\n"
        "    disguised_ns = (df['status'] == 'Cancelled') & (df['cancel_lead_mins'] <= 15)\n"
        "    df['disguised_noshow'] = disguised_ns\n"
        "    df['true_status'] = np.where(disguised_ns, 'No-Show', df['status'])\n"
        "    df['is_noshow_true'] = (df['true_status'] == 'No-Show').astype(int)\n"
        "    df['is_completed'] = (df['true_status'] == 'Completed').astype(int)\n"
        "    df['has_product'] = (df['product_revenue_inr'] > 0).astype(int)\n"
        "    df['is_post'] = (df['appointment_date'] >= pd.Timestamp('2026-07-01')).astype(int)\n"
        "    return df\n\n"
        "df_cbe = clean_salon_data(pd.read_csv(f'{DATA_DIR}/salon_appointments_sales.csv'))\n"
        "df_ctl = clean_salon_data(pd.read_csv(f'{DATA_DIR}/control_region_appointments_sales.csv'))\n"
        "booked_cbe = df_cbe[~df_cbe['is_walkin']]\n"
        "print(f'Coimbatore rows: {len(df_cbe):,} | Outlets: {df_cbe.outlet_id.nunique()}')\n"
        "print(f'Walk-ins without client_id: {df_cbe.is_walkin.sum():,} ({df_cbe.is_walkin.mean()*100:.2f}%)')\n"
        "print(f'Disguised no-shows reclassified: {booked_cbe.disguised_noshow.sum():,}')\n"
        "print(f'Logged no-show rate: {(booked_cbe.status == \"No-Show\").mean()*100:.2f}% -> True no-show rate: {booked_cbe.is_noshow_true.mean()*100:.2f}%')"
    ),
    md_cell(
        "## 2. Power Analysis for New A/B Test\n"
        "Using baseline true no-show rate $p_0 = 13.57\\%$ and daily booked volume of $592.2$ appointments/day across 22 outlets, "
        "we compute required sample sizes at $\\alpha = 0.05$ (two-sided) and $80\\%$ power."
    ),
    code_cell(
        "p0 = booked_cbe['is_noshow_true'].mean()\n"
        "daily_booked = len(booked_cbe) / 365.0\n"
        "power_tool = NormalIndPower()\n"
        "rows = []\n"
        "for mde in [-0.010, -0.015, -0.020, -0.025, -0.030]:\n"
        "    es = proportion_effectsize(p0, p0 + mde)\n"
        "    n_arm = int(np.ceil(power_tool.solve_power(effect_size=es, power=0.80, alpha=0.05, ratio=1.0)))\n"
        "    rows.append({'MDE (pp)': mde*100, 'N per Arm': n_arm, 'Total N': 2*n_arm, 'Days': round(2*n_arm/daily_booked, 1)})\n"
        "pd.DataFrame(rows)"
    ),
    md_cell("![Power Curve](figures/fig1_power_curve.png)"),
    md_cell(
        "## 3. A/B Experiment Analysis (SRM, Balance, Welch t-test & Bootstrap)\n"
        "We evaluate the 48,000-appointment experiment dataset for Sample Ratio Mismatch, covariate balance, and treatment effects."
    ),
    code_cell(
        "df_ab = pd.read_csv(f'{DATA_DIR}/ab_experiment_dataset.csv')\n"
        "n_c, n_t = (df_ab['treatment'] == 0).sum(), (df_ab['treatment'] == 1).sum()\n"
        "chi2_srm, p_srm = stats.chisquare([n_c, n_t], f_exp=[len(df_ab)/2, len(df_ab)/2])\n"
        "print(f'SRM Check: Control={n_c:,} ({n_c/len(df_ab)*100:.2f}%), Treatment={n_t:,} ({n_t/len(df_ab)*100:.2f}%), chi2={chi2_srm:.3f}, p={p_srm:.4f}')\n\n"
        "def summarize_ab(sub_df, col):\n"
        "    xt = sub_df.loc[sub_df['treatment'] == 1, col].values\n"
        "    xc = sub_df.loc[sub_df['treatment'] == 0, col].values\n"
        "    diff = xt.mean() - xc.mean()\n"
        "    se = np.sqrt(xt.var(ddof=1)/len(xt) + xc.var(ddof=1)/len(xc))\n"
        "    _, p = stats.ttest_ind(xt, xc, equal_var=False)\n"
        "    rng = np.random.default_rng(42)\n"
        "    b_diffs = np.array([xt[rng.integers(0, len(xt), len(xt))].mean() - xc[rng.integers(0, len(xc), len(xc))].mean() for _ in range(2000)])\n"
        "    return {'Ctrl': xc.mean(), 'Treat': xt.mean(), 'Diff': diff, 'Welch_95CI': (diff-1.96*se, diff+1.96*se), 'Boot_95CI': (np.percentile(b_diffs, 2.5), np.percentile(b_diffs, 97.5)), 'p_val': p}\n\n"
        "for label, sub, col in [\n"
        "    ('Primary: No-Show Rate', df_ab, 'is_noshow'),\n"
        "    ('Guardrail: Advance Cancel Rate', df_ab, 'is_adv_cancel'),\n"
        "    ('Guardrail: Rev/Booked Appt (INR)', df_ab, 'realized_revenue_inr'),\n"
        "    ('Guardrail: Rev/Completed Visit (INR)', df_ab[df_ab['is_completed']==1], 'realized_revenue_inr'),\n"
        "    ('Guardrail: 60d Retention', df_ab, 'retained_60d'),\n"
        "]:\n"
        "    print(label, summarize_ab(sub, col))"
    ),
    md_cell("![Covariate Balance SMD](figures/fig2_balance_smd.png)"),
    md_cell(
        "## 4. Stretch: CUPED & OLS Regression Adjustment\n"
        "We apply CUPED using pre-experiment `pre_noshow_rate` and compare against multi-covariate OLS adjustment."
    ),
    code_cell(
        "y = df_ab['is_noshow'].values.astype(float)\n"
        "t = df_ab['treatment'].values.astype(float)\n"
        "x = df_ab['pre_noshow_rate'].values.astype(float)\n"
        "x_c = x - x.mean()\n"
        "theta = np.cov(y, x_c, ddof=1)[0, 1] / np.var(x_c, ddof=1)\n"
        "y_cuped = y - theta * x_c\n"
        "se_raw = np.sqrt(y[t==1].var(ddof=1)/n_t + y[t==0].var(ddof=1)/n_c)\n"
        "se_cuped = np.sqrt(y_cuped[t==1].var(ddof=1)/n_t + y_cuped[t==0].var(ddof=1)/n_c)\n"
        "var_red = (1 - (se_cuped**2)/(se_raw**2)) * 100\n"
        "print(f'CUPED theta={theta:.4f}, diff={y_cuped[t==1].mean()-y_cuped[t==0].mean():.4f}, SE={se_cuped:.5f}, Variance Reduction={var_red:.2f}% (Saves {28*var_red/100:.1f} days on 28d test)')"
    ),
    md_cell("![A/B Effects and CUPED](figures/fig3_ab_effects_and_cuped.png)"),
    md_cell(
        "## 5. Difference-in-Differences (DiD) for Last Quarter's Change\n"
        "We compare Coimbatore (22 outlets, treated in Q3 from Week 39) against Madurai & Trichy (10 comparable control outlets), "
        "using outlet-week panel regression with outlet and week fixed effects and outlet-clustered standard errors."
    ),
    code_cell(
        "df_all = pd.concat([df_cbe, df_ctl], ignore_index=True)\n"
        "df_comp = df_all[df_all['is_completed'] == 1].copy()\n"
        "df_comp['is_treat_region'] = (df_comp['region'] == 'Coimbatore').astype(int)\n"
        "df_comp['treat_post'] = df_comp['is_treat_region'] * df_comp['is_post']\n"
        "panel = df_comp.groupby(['outlet_id', 'outlet_tier', 'region', 'is_treat_region', 'week_index', 'is_post', 'treat_post']).agg(\n"
        "    mean_rev=('total_revenue_inr', 'mean'), product_attach=('has_product', 'mean')\n"
        ").reset_index()\n"
        "did_rev = smf.ols('mean_rev ~ treat_post + C(outlet_id) + C(week_index)', data=panel).fit(\n"
        "    cov_type='cluster', cov_kwds={'groups': panel['outlet_id']}\n"
        ")\n"
        "print(f'DiD Causal Revenue Lift: {did_rev.params[\"treat_post\"]:.2f} INR | 95% CI: {did_rev.conf_int().loc[\"treat_post\"].tolist()} | p={did_rev.pvalues[\"treat_post\"]:.4f}')"
    ),
    md_cell(
        "![DiD Parallel Trends and Event Study](figures/fig4_did_parallel_trends_event_study.png)\n\n"
        "## 6. Segment Heterogeneity & Final Recommendation\n"
        "![Segment Heterogeneity](figures/fig5_segment_heterogeneity.png)\n\n"
        "**Decision:**\n"
        "- **New A/B Initiative (WhatsApp Reminders):** **GO** (Full rollout; `-2.91 pp` no-show reduction, positive revenue impact, all guardrails passed).\n"
        "- **Last Quarter Q3 Change:** **GO / RETAIN** (`+₹122.51` / `+5.30%` true causal lift, though ~2/3 of the naive `+16.23%` claim was seasonal)."
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Notebook written to {NB_PATH}")
