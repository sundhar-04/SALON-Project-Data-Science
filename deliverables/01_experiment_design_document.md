# Experiment Design Document: Automated WhatsApp 24h/2h Reminder & 1-Click Reschedule

**Organization:** Coimbatore Salon & Spa Chain (22 Outlets)  
**Author:** Analytics & Experimentation Team  
**Date:** December 2, 2026  
**Status:** Pre-Registered Design & Power Specification

---

## 1. Business Context & Problem Statement
Across our 22 Coimbatore outlets (300,000 historical appointment and retail records over 12 months), raw operational reports initially showed only a **2.03%** no-show rate among booked appointments. However, data hygiene auditing revealed **24,948 disguised no-shows**—appointments logged as `"Cancelled"` within 15 minutes of (or after) the scheduled start time (`cancel_lead_mins <= 15`). After reclassifying these records, the **true booked no-show rate is 13.57%** (~80 missed appointments per day across the chain), causing idle stylist chair time and lost service/product revenue.

We propose testing an **Automated WhatsApp + SMS 24h & 2h Appointment Reminder with 1-Click Confirm/Reschedule** for all booked appointments.

---

## 2. Hypothesis
* **Null Hypothesis ($H_0$):** Sending automated 24h/2h WhatsApp reminders with a 1-click confirm/reschedule link has **no effect** on the true booked appointment no-show rate ($\Delta p = 0$).
* **Alternative Hypothesis ($H_1$):** Automated 24h/2h WhatsApp reminders with 1-click reschedule **change** (expected: reduce) the true booked appointment no-show rate ($\Delta p \neq 0$), by prompting forgetful clients to either attend or reschedule in advance so stylists can backfill the slot.
* **Minimum Detectable Effect (MDE):** **-1.50 percentage points** (absolute reduction from 13.57% to 12.07%, or ~11.1% relative reduction).

---

## 3. Metric Hierarchy

| Role | Metric | Definition & Denominator | Success / Guardrail Threshold |
| :--- | :--- | :--- | :--- |
| **Primary Metric** | **True No-Show Rate** | `(No-Show + Late Cancel <= 15m before start) / Total Booked Appointments` (excludes walk-ins without `client_id`) | Statistically significant reduction ($p < 0.05$, 95% CI strictly $< 0$) and $\le -1.5\text{ pp}$ practical lift |
| **Guardrail 1** | **Revenue per Booked Appointment (INR)** | `Total Service + Product Revenue / Total Booked Appointments` | Must not decrease (95% CI lower bound $> -\text{₹}20$) |
| **Guardrail 2** | **Revenue per Completed Visit (INR)** | `Total Service + Product Revenue / Completed Visits` | Must not dilute ticket size (no downward shift $> 2\%$) |
| **Guardrail 3** | **60-Day Client Retention** | Share of registered clients booking/completing a return visit within 60 days | Must not degrade (95% CI lower bound $> -1.0\text{ pp}$) |
| **Diagnostic** | **Advance Cancellation Rate** | Cancellations $> 15\text{ mins}$ before start / Total Booked Appointments | Expected to rise slightly as disguised no-shows convert to timely reschedules |

---

## 4. Randomization Unit, Scope & Eligibility
* **Randomization Unit:** Booked appointment (stratified by `outlet_id`), 50% Control (standard booking confirmation only) vs. 50% Treatment (24h + 2h WhatsApp reminder with 1-click confirm/reschedule).
* **Exclusions:** Walk-in visits (`27.95%` of total outlet volume, recorded without `client_id`) are excluded because they occur on-site without a prior booking window.
* **Data Hygiene Rule:** All cancellations logged with `cancel_lead_mins <= 15` are classified as `No-Show` in both arms to prevent reporting bias. Service names are canonicalized from 32 outlet-specific variants into 8 canonical services.

---

## 5. Power Analysis & Test Duration
Using historical Coimbatore booked volume (**592.2 booked appointments/day** across 22 outlets) and baseline true no-show rate ($p_0 = 13.57\%$):
* **Significance level ($\alpha$):** $0.05$ (two-sided)
* **Statistical power ($1 - \beta$):** $0.80$
* **Allocation:** 50% Control / 50% Treatment

| MDE (Absolute) | Target Rate | Required $N$ per Arm | Total Required $N$ | Required Duration (Days) |
| :---: | :---: | :---: | :---: | :---: |
| **-1.0 pp** | 12.57% | 17,827 | 35,654 | 60.2 days |
| **-1.5 pp (Primary)** | **12.07%** | **7,791** | **15,582** | **26.3 days (~4 weeks)** |
| **-2.0 pp** | 11.57% | 4,306 | 8,612 | 14.5 days (~2 weeks) |
| **-2.5 pp** | 11.07% | 2,707 | 5,414 | 9.1 days |
| **-3.0 pp** | 10.57% | 1,845 | 3690 | 6.2 days |

**Planned Duration:** **28 days (4 full weeks)** to capture full weekly seasonality (weekday vs. weekend traffic) and achieve $>80\%$ power at the `-1.5 pp` MDE.

![Power Curve](figures/fig1_power_curve.png)

---

## 6. Pre-Registered Checks & Analysis Plan
1. **Sample Ratio Mismatch (SRM):** Chi-square goodness-of-fit test against 50/50 split (fail threshold: $p < 0.01$).
2. **Covariate Balance:** Standardized Mean Difference ($|\text{SMD}| < 0.10$) across client tenure, 6-month historical visits, pre-period no-show rate, pre-period average spend, outlet tier, booking channel, and weekend indicator.
3. **Inference:** Welch's two-sample t-test + 2,000-iteration non-parametric bootstrap for 95% confidence intervals.
4. **Variance Reduction (Stretch):** Apply CUPED using `pre_noshow_rate` and multi-covariate OLS regression adjustment to quantify variance reduction and equivalent days saved.
5. **Segmentation:** Evaluate heterogeneous treatment effects by `outlet_tier`, `booking_channel`, and `service_category`.
