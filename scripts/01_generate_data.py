"""
Generate realistic synthetic datasets for the Coimbatore Salon & Spa Chain
Experiment & Causal Analysis project.

Outputs (saved to ./data/):
1. salon_appointments_sales.csv (~300,000 rows across 22 Coimbatore outlets, 12 months)
   - Includes realistic data quality issues:
     * No-shows recorded as 'Cancelled' with late/post-start cancellation timestamps
     * Service names that vary by outlet (requiring canonical mapping)
     * Walk-ins recorded without client_id (NaN)
2. control_region_appointments_sales.csv (~135,000 rows across 10 comparable Madurai/Trichy outlets)
   - Used as the counterfactual control region for Difference-in-Differences (DiD)
3. ab_experiment_dataset.csv (~48,000 booked appointments over a 4-week A/B test)
   - Automated WhatsApp 24h/2h Reminder + 1-Click Reschedule experiment
   - Includes pre-experiment covariates for balance checks and CUPED
"""

import os
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Master Reference Tables: Outlets, Services (with messy outlet variants), Stylists
# ---------------------------------------------------------------------------
COIMBATORE_OUTLETS = [
    ("CBE-01", "RS Puram Flagship", "Flagship Mall"),
    ("CBE-02", "Race Course Road", "High-Street"),
    ("CBE-03", "Brookefields Mall", "Flagship Mall"),
    ("CBE-04", "Prozone Mall", "Flagship Mall"),
    ("CBE-05", "Peelamedu Avinashi Rd", "High-Street"),
    ("CBE-06", "Gandhipuram 100ft Rd", "High-Street"),
    ("CBE-07", "Saibaba Colony", "Neighborhood"),
    ("CBE-08", "Singanallur", "Neighborhood"),
    ("CBE-09", "Vadavalli", "Neighborhood"),
    ("CBE-10", "Saravanampatti IT Park", "High-Street"),
    ("CBE-11", "Tidel Park Peelamedu", "High-Street"),
    ("CBE-12", "Ramanathapuram", "Neighborhood"),
    ("CBE-13", "Tatabad", "Neighborhood"),
    ("CBE-14", "Kovaipudur", "Neighborhood"),
    ("CBE-15", "Ukkadam", "Neighborhood"),
    ("CBE-16", "Podanur", "Neighborhood"),
    ("CBE-17", "Thudiyalur", "Neighborhood"),
    ("CBE-18", "Kuniyamuthur", "Neighborhood"),
    ("CBE-19", "Lakshmi Mills", "High-Street"),
    ("CBE-20", "Fun Republic Mall", "Flagship Mall"),
    ("CBE-21", "Kalapatti", "Neighborhood"),
    ("CBE-22", "Sulur", "Neighborhood"),
]

CONTROL_OUTLETS = [
    ("MDU-01", "Madurai KK Nagar", "High-Street"),
    ("MDU-02", "Madurai Vishal Mall", "Flagship Mall"),
    ("MDU-03", "Madurai Anna Nagar", "Neighborhood"),
    ("MDU-04", "Madurai Simmakkal", "Neighborhood"),
    ("MDU-05", "Madurai Bypass Rd", "High-Street"),
    ("TRY-01", "Trichy Thillai Nagar", "High-Street"),
    ("TRY-02", "Trichy Cantonment", "High-Street"),
    ("TRY-03", "Trichy Srirangam", "Neighborhood"),
    ("TRY-04", "Trichy KK Nagar", "Neighborhood"),
    ("TRY-05", "Trichy Chathiram", "Neighborhood"),
]

# Canonical services: (canonical_name, category, base_price_inr, duration_min, variants)
CANONICAL_SERVICES = [
    ("Haircut & Styling", "Hair", 650, 45, ["Haircut & Styling", "Hair Cut - Classic", "Signature Haircut", "Style Cut & Blowdry"]),
    ("Keratin Smoothening", "Hair", 4500, 150, ["Keratin Smoothening", "Keratin Treatment", "Smoothening (Keratin)", "Keratin Hair Spa+"]),
    ("Global Hair Color", "Hair", 3200, 120, ["Global Hair Color", "Full Hair Colouring", "Hair Color - Global", "Loreal Global Color"]),
    ("Ayurvedic Head Massage", "Spa", 900, 45, ["Ayurvedic Head Massage", "Herbal Oil Massage", "Champi Head Spa", "Head & Shoulder Spa"]),
    ("Aromatherapy Body Spa", "Spa", 2400, 75, ["Aromatherapy Body Spa", "Aroma Full Body Spa", "Relaxation Body Massage", "Aroma Therapy 75m"]),
    ("Deep Cleansing Facial", "Skin", 1800, 60, ["Deep Cleansing Facial", "Hydra Cleanse Facial", "Skin Detox Facial", "Classic Cleanup & Facial"]),
    ("Bridal Glow Package", "Bridal", 8500, 180, ["Bridal Glow Package", "Bridal Radiance Ritual", "Pre-Bridal Glow", "Wedding Glow Spa"]),
    ("Beard Trim & Grooming", "Hair", 400, 30, ["Beard Trim & Grooming", "Beard Styling", "Grooming Beard & Wash", "Express Beard Trim"]),
]


def generate_outlet_records(outlets, region_name, n_rows, is_treatment_region):
    """Generate ~n_rows appointment & product sale records over 52 weeks (2025-10-01 to 2026-09-30)."""
    start_date = pd.Timestamp("2025-10-01")
    # 365 days -> 52+ weeks. Last quarter (Q3-2026 / Jul-Sep 2026) starts at day 273 (2026-07-01).
    day_offsets = rng.integers(0, 365, size=n_rows)
    dates = start_date + pd.to_timedelta(day_offsets, unit="D")
    weeks = day_offsets // 7
    is_post = day_offsets >= 273  # Last quarter: Jul 1, 2026 - Sep 30, 2026

    # Outlet assignment (Flagship Malls get slightly higher volume)
    outlet_weights = np.array([1.5 if t == "Flagship Mall" else (1.15 if t == "High-Street" else 0.8) for _, _, t in outlets])
    outlet_weights /= outlet_weights.sum()
    outlet_idx = rng.choice(len(outlets), size=n_rows, p=outlet_weights)
    outlet_ids = np.array([o[0] for o in outlets])[outlet_idx]
    outlet_names = np.array([o[1] for o in outlets])[outlet_idx]
    outlet_tiers = np.array([o[2] for o in outlets])[outlet_idx]

    # Stylist IDs (8 stylists per outlet, tiered Junior/Senior/Master)
    stylist_num = rng.integers(1, 9, size=n_rows)
    stylist_ids = np.array([f"{oid}-ST{sn:02d}" for oid, sn in zip(outlet_ids, stylist_num)])
    stylist_tier = np.where(stylist_num <= 3, "Junior", np.where(stylist_num <= 6, "Senior", "Master"))

    # Booking channel & Walk-in status (~28% walk-ins without client_id)
    is_walkin = rng.random(n_rows) < 0.28
    booking_channel = np.where(
        is_walkin,
        "Walk-In",
        rng.choice(["App", "Phone", "WhatsApp", "Website"], size=n_rows, p=[0.35, 0.30, 0.25, 0.10]),
    )

    # Client IDs: pool of 45,000 registered clients in Coimbatore, 20,000 in Control; NaN for walk-ins
    max_client = 45000 if is_treatment_region else 20000
    prefix = "CL-CBE-" if is_treatment_region else "CL-CTL-"
    raw_cid = rng.integers(1, max_client + 1, size=n_rows)
    client_ids = np.where(is_walkin, None, [f"{prefix}{c:05d}" for c in raw_cid])

    # Service selection
    svc_probs = np.array([0.28, 0.10, 0.12, 0.14, 0.11, 0.13, 0.03, 0.09])
    svc_idx = rng.choice(len(CANONICAL_SERVICES), size=n_rows, p=svc_probs)
    svc_cats = np.array([s[1] for s in CANONICAL_SERVICES])[svc_idx]
    base_prices = np.array([s[2] for s in CANONICAL_SERVICES], dtype=float)[svc_idx]
    durations = np.array([s[3] for s in CANONICAL_SERVICES])[svc_idx]

    # Messy outlet-specific service names (each outlet tends to use a specific variant)
    messy_names = np.empty(n_rows, dtype=object)
    for s_i, (_, _, _, _, variants) in enumerate(CANONICAL_SERVICES):
        mask = svc_idx == s_i
        # Outlet-dependent preference + occasional typo/legacy label
        variant_choice = (outlet_idx[mask] + rng.integers(0, 2, size=mask.sum())) % len(variants)
        messy_names[mask] = np.array(variants)[variant_choice]

    # Appointment status:
    # Walk-ins are always Completed.
    # Booked appointments have ~13.5% true no-shows, ~8.5% advance cancellations, ~78% completed.
    # DATA QUIRK: 85% of true no-shows are logged as status='Cancelled' with minutes_before_cancel <= 15 (or negative, i.e. after start)!
    rand_status = rng.random(n_rows)
    true_noshow = (~is_walkin) & (rand_status < 0.135)
    true_adv_cancel = (~is_walkin) & (rand_status >= 0.135) & (rand_status < 0.22)
    completed = ~(true_noshow | true_adv_cancel)

    # Logged status: advance cancellations -> 'Cancelled'; 85% of no-shows ALSO logged as 'Cancelled', 15% as 'No-Show'
    logged_as_cancelled_noshow = true_noshow & (rng.random(n_rows) < 0.85)
    status = np.where(
        completed,
        "Completed",
        np.where(true_adv_cancel | logged_as_cancelled_noshow, "Cancelled", "No-Show"),
    )

    # Cancellation lead time (minutes before appointment start; negative = cancelled after start / marked by desk)
    cancel_lead_mins = np.full(n_rows, np.nan)
    n_adv = true_adv_cancel.sum()
    cancel_lead_mins[true_adv_cancel] = rng.integers(120, 2880, size=n_adv)  # 2h to 48h before
    n_ns_logged = logged_as_cancelled_noshow.sum()
    cancel_lead_mins[logged_as_cancelled_noshow] = rng.integers(-45, 15, size=n_ns_logged)  # -45m to +15m before start

    # Seasonality + Last Quarter (Q3) Campaign Dynamics:
    # Strong seasonal ramp in Q3 (Festive / Wedding prep season in Jul-Sep): +14% spend / retail attach in BOTH regions
    # True causal lift of Coimbatore's Q3 "Express Spa & Loyalty Push" = +4.2% revenue per completed visit (modest real effect,
    # whereas naive before-after in Coimbatore looks like +18.8% because of the +14% seasonal wave!).
    seasonal_wave = 1.0 + 0.04 * np.sin(2 * np.pi * day_offsets / 365.0) + np.where(is_post, 0.14, 0.0)
    tier_mult = np.where(outlet_tiers == "Flagship Mall", 1.15, np.where(outlet_tiers == "High-Street", 1.05, 0.95))
    stylist_mult = np.where(stylist_tier == "Master", 1.12, np.where(stylist_tier == "Senior", 1.04, 1.0))

    # True causal effect in Coimbatore post-period (stronger in Flagship & High-Street, weaker in Neighborhood)
    causal_lift = np.where(
        is_treatment_region & is_post,
        np.where(outlet_tiers == "Flagship Mall", 1.06, np.where(outlet_tiers == "High-Street", 1.045, 1.015)),
        1.0,
    )

    noise = rng.normal(1.0, 0.12, size=n_rows).clip(0.65, 1.6)
    service_revenue = np.where(completed, np.round(base_prices * tier_mult * stylist_mult * seasonal_wave * causal_lift * noise, 0), 0.0)

    # Product retail sales (attached to ~32% of completed visits, higher in post-period)
    attach_prob = np.where(is_post, 0.36, 0.30) + np.where(is_treatment_region & is_post, 0.03, 0.0)
    has_product = completed & (rng.random(n_rows) < attach_prob)
    product_revenue = np.where(has_product, np.round(rng.gamma(shape=2.2, scale=320.0, size=n_rows), 0), 0.0)
    total_revenue = service_revenue + product_revenue

    # Rebooking within 60 days (for completed registered visits)
    rebook_prob = 0.42 + np.where(is_post, 0.03, 0.0) + np.where(is_treatment_region & is_post, 0.025, 0.0)
    rebooked_60d = np.where(completed & (~is_walkin), (rng.random(n_rows) < rebook_prob).astype(int), np.nan)

    df = pd.DataFrame({
        "appointment_id": [f"{'CBE' if is_treatment_region else 'CTL'}-{i:06d}" for i in range(1, n_rows + 1)],
        "appointment_date": dates.strftime("%Y-%m-%d"),
        "week_index": weeks,
        "region": region_name,
        "outlet_id": outlet_ids,
        "outlet_name": outlet_names,
        "outlet_tier": outlet_tiers,
        "stylist_id": stylist_ids,
        "stylist_tier": stylist_tier,
        "client_id": client_ids,
        "booking_channel": booking_channel,
        "service_name_raw": messy_names,
        "service_category": svc_cats,
        "duration_mins": durations,
        "status": status,
        "cancel_lead_mins": cancel_lead_mins,
        "service_revenue_inr": service_revenue,
        "product_revenue_inr": product_revenue,
        "total_revenue_inr": total_revenue,
        "rebooked_60d": rebooked_60d,
    })
    return df


def generate_ab_experiment(n_exp=48000):
    """
    Generate a 4-week A/B test dataset across the 22 Coimbatore outlets
    for the 'Automated WhatsApp 24h/2h Reminder + 1-Click Reschedule' initiative.
    Unit of randomization: booked appointment (registered clients, stratified by outlet).
    Includes pre-experiment client metrics for balance & CUPED variance reduction.
    """
    outlet_weights = np.array([1.5 if t == "Flagship Mall" else (1.15 if t == "High-Street" else 0.8) for _, _, t in COIMBATORE_OUTLETS])
    outlet_weights /= outlet_weights.sum()
    outlet_idx = rng.choice(len(COIMBATORE_OUTLETS), size=n_exp, p=outlet_weights)
    outlet_ids = np.array([o[0] for o in COIMBATORE_OUTLETS])[outlet_idx]
    outlet_tiers = np.array([o[2] for o in COIMBATORE_OUTLETS])[outlet_idx]

    # 28-day experiment window: Oct 5, 2026 - Nov 1, 2026
    day_offsets = rng.integers(0, 28, size=n_exp)
    dates = pd.Timestamp("2026-10-05") + pd.to_timedelta(day_offsets, unit="D")
    is_weekend = dates.dayofweek >= 5

    booking_channel = rng.choice(["App", "Phone", "WhatsApp", "Website"], size=n_exp, p=[0.35, 0.30, 0.25, 0.10])
    svc_idx = rng.choice(len(CANONICAL_SERVICES), size=n_exp, p=[0.28, 0.10, 0.12, 0.14, 0.11, 0.13, 0.03, 0.09])
    svc_names = np.array([s[0] for s in CANONICAL_SERVICES])[svc_idx]
    svc_cats = np.array([s[1] for s in CANONICAL_SERVICES])[svc_idx]
    base_prices = np.array([s[2] for s in CANONICAL_SERVICES], dtype=float)[svc_idx]

    # Pre-experiment client covariates (from prior 6 months)
    client_tenure_months = rng.exponential(scale=14.0, size=n_exp).round(1)
    pre_visits_6m = rng.poisson(lam=3.2, size=n_exp)
    # Latent client reliability strongly predicts both pre-period no-show rate and current no-show!
    latent_noshow_propensity = rng.beta(a=1.6, b=10.5, size=n_exp)  # mean ~0.132
    pre_noshow_rate = np.clip(latent_noshow_propensity + rng.normal(0, 0.04, size=n_exp), 0.0, 1.0).round(4)
    pre_avg_spend_inr = np.round(base_prices * rng.normal(1.05, 0.22, size=n_exp).clip(0.5, 2.0), 0)

    # Randomization: 50/50 split (clean randomization, no SRM)
    treatment = rng.binomial(1, 0.50, size=n_exp)
    group = np.where(treatment == 1, "Treatment", "Control")

    # Baseline no-show probability driven by latent propensity + channel + weekend
    p_noshow_base = (
        0.78 * latent_noshow_propensity
        + np.where(booking_channel == "Phone", 0.03, 0.0)
        + np.where(is_weekend, 0.015, -0.005)
        + np.where(outlet_tiers == "Neighborhood", 0.015, 0.0)
    )

    # Heterogeneous treatment effect:
    # Overall ~ -3.4 percentage points reduction in no-show rate (e.g. ~13.8% -> ~10.4%)
    # Stronger for WhatsApp/App users & High-Street/Flagship, smaller for Phone-booked
    te_noshow = np.where(
        treatment == 1,
        np.where(booking_channel == "Phone", -0.020, -0.039)
        + np.where(outlet_tiers == "Flagship Mall", -0.008, 0.0),
        0.0,
    )
    p_noshow = np.clip(p_noshow_base + te_noshow, 0.01, 0.85)
    is_noshow = rng.binomial(1, p_noshow)

    # Advance cancellations (~8.5% baseline; treatment shifts ~0.9pp from no-show to advance reschedule/cancel)
    p_adv_cancel = np.where(is_noshow == 1, 0.0, 0.085 + np.where(treatment == 1, 0.009, 0.0))
    is_adv_cancel = np.where(is_noshow == 1, 0, rng.binomial(1, p_adv_cancel))
    is_completed = ((is_noshow == 0) & (is_adv_cancel == 0)).astype(int)

    # Revenue per booked appointment & per completed visit (guardrail)
    tier_mult = np.where(outlet_tiers == "Flagship Mall", 1.15, np.where(outlet_tiers == "High-Street", 1.05, 0.95))
    visit_spend = np.round(base_prices * tier_mult * rng.normal(1.08, 0.18, size=n_exp).clip(0.6, 1.8) + rng.binomial(1, 0.33, size=n_exp) * rng.gamma(2.0, 310.0, size=n_exp), 0)
    realized_revenue_inr = np.where(is_completed == 1, visit_spend, 0.0)

    # 60-day client retention (guardrail)
    p_ret = np.where(is_completed == 1, 0.45 + np.where(treatment == 1, 0.008, 0.0), 0.18)
    retained_60d = rng.binomial(1, np.clip(p_ret, 0.05, 0.95))

    df_ab = pd.DataFrame({
        "exp_appointment_id": [f"EXP-{i:06d}" for i in range(1, n_exp + 1)],
        "appointment_date": dates.strftime("%Y-%m-%d"),
        "outlet_id": outlet_ids,
        "outlet_tier": outlet_tiers,
        "booking_channel": booking_channel,
        "service_name": svc_names,
        "service_category": svc_cats,
        "is_weekend": is_weekend.astype(int),
        "client_tenure_months": client_tenure_months,
        "pre_visits_6m": pre_visits_6m,
        "pre_noshow_rate": pre_noshow_rate,
        "pre_avg_spend_inr": pre_avg_spend_inr,
        "treatment": treatment,
        "group": group,
        "is_noshow": is_noshow,
        "is_adv_cancel": is_adv_cancel,
        "is_completed": is_completed,
        "realized_revenue_inr": realized_revenue_inr,
        "retained_60d": retained_60d,
    })
    return df_ab


if __name__ == "__main__":
    print("Generating 300,000 Coimbatore salon records (22 outlets)...")
    df_cbe = generate_outlet_records(COIMBATORE_OUTLETS, "Coimbatore", n_rows=300000, is_treatment_region=True)
    cbe_path = os.path.join(DATA_DIR, "salon_appointments_sales.csv")
    df_cbe.to_csv(cbe_path, index=False)
    print(f"Saved {len(df_cbe):,} rows to {cbe_path}")

    print("Generating 135,000 Control Region records (Madurai & Trichy, 10 outlets)...")
    df_ctl = generate_outlet_records(CONTROL_OUTLETS, "Madurai_Trichy", n_rows=135000, is_treatment_region=False)
    ctl_path = os.path.join(DATA_DIR, "control_region_appointments_sales.csv")
    df_ctl.to_csv(ctl_path, index=False)
    print(f"Saved {len(df_ctl):,} rows to {ctl_path}")

    print("Generating 48,000 A/B experiment records...")
    df_ab = generate_ab_experiment(n_exp=48000)
    ab_path = os.path.join(DATA_DIR, "ab_experiment_dataset.csv")
    df_ab.to_csv(ab_path, index=False)
    print(f"Saved {len(df_ab):,} rows to {ab_path}")
    print("Data generation complete.")
