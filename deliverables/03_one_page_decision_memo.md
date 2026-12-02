# Executive Decision Memo: Coimbatore Salon & Spa Chain

**To:** Executive Leadership & Operations  
**From:** Data Science & Experimentation  
**Date:** December 2, 2026  
**Subject:** Go/No-Go Recommendation — Automated Reminder A/B Test & Q3 Causal Audit  

---

## 1. Executive Summary & Recommendations

| Initiative | Method | Causal Impact (95% CI) | Decision |
| :--- | :--- | :--- | :---: |
| **New Initiative: Automated 24h/2h WhatsApp Reminder + 1-Click Reschedule** | Randomized A/B Test ($N = 48,000$ booked appts, 28 days) | **-2.91 pp** No-Show Rate (`[-3.46, -2.36] pp`, $p < 10^{-24}$); **+₹51.43** Rev/Booked Appt (`[+₹14.52, +₹88.34]`) | **GO** (Full Rollout) |
| **Last Quarter (Q3) Change: Express Spa & Loyalty Push** | Difference-in-Differences vs. Madurai/Trichy (32 outlets, 435k rows) | **+₹122.51** Rev/Completed Visit (`[+₹78.80, +₹166.21]`, **+5.30%** real lift vs. +16.23% naive claim) | **GO / RETAIN** (Right-size expectations) |

---

## 2. Key Findings

### A. Data Hygiene Fixes (300,000 Coimbatore Records, 22 Outlets)
* **Disguised No-Shows:** Raw logs showed a **2.03%** no-show rate, but **24,948** booked appointments were logged as `"Cancelled"` within $\le 15$ minutes of (or after) start time. True booked no-show rate is **13.57%**.
* **Service Taxonomy & Walk-Ins:** 32 outlet-specific service names were standardized to 8 canonical services (0 unmapped). **27.95%** (83,839 rows) were walk-ins without `client_id` and were excluded from client-level retention denominators.

### B. A/B Test: Automated WhatsApp Reminders — **GO**
* **Integrity Checks Passed:** No Sample Ratio Mismatch (Control 50.36% vs. Treatment 49.64%, $\chi^2 = 2.523, p = 0.112$). All 12 pre-treatment covariates balanced ($|\text{SMD}| \le 0.0173 < 0.10$).
* **Primary & Guardrail Impact:** No-show rate fell from **11.93%** to **9.02%** (**-2.91 pp**, Bootstrap 95% CI: `[-3.46, -2.37] pp`). Advance cancellations rose **+1.39 pp** (`[+0.91, +1.87] pp`) as clients rescheduled instead of no-showing. Revenue per booked appointment rose **+₹51.43** (`[+₹14.52, +₹88.34]`), with no dilution in revenue per completed visit (+₹19.03, $p = 0.357$) or 60-day retention (+0.73 pp, $p = 0.104$).
* **Segmentation:** Strongest in **Flagship Malls** (`-3.51 pp`, `[-4.55, -2.48]`) and **App/WhatsApp** bookings (`-3.53 pp` / `-3.24 pp`); smaller but significant in **Phone** (`-2.14 pp`).
* **CUPED Variance Reduction:** Adjusting for `pre_noshow_rate` ($\theta = 0.700$) yielded **-3.03 pp** (`[-3.56, -2.50] pp`), cutting variance by **5.18%** (**1.5 days saved** on a 28-day test; multi-covariate OLS cut variance by **5.70%**).

### C. Last Quarter's Change (Q3 Causal Audit) — **GO / RETAIN (With Caveat)**
* **Seasonal Confounding Exposed:** Coimbatore's naive before-after revenue per visit jumped **+₹375.37 (+16.23%)**, but comparable Madurai/Trichy control outlets also grew **+₹242.38 (+10.55%)** from Q3 festive/wedding demand.
* **True Causal DiD Effect:** **+₹122.51 per completed visit** (95% CI: `[+₹78.80, +₹166.21]`, $p < 0.0001$, **+5.30%** real lift) and **+2.70 pp** product attach rate (`[+1.77, +3.62] pp`). Roughly **two-thirds of the claimed +16.23% gain was seasonal**.
* **Parallel Trends Validated:** Event-study pre-period leads joint F-test $p = 0.1494$ (no pre-trend divergence); pre-period placebo DiD was null (`-₹13.75`, $p = 0.3605$). Gains concentrated in **Flagship Malls (+₹238.49)** vs. **Neighborhood (+₹90.61)**.

---

## 3. What Could Make Our Causal Estimate Wrong? (Threats to Validity)
1. **DiD — Regional Demand Shocks (Violation of Common Shocks):** If Coimbatore experienced a city-specific economic or wedding-season surge in Q3 that Madurai/Trichy did not, DiD would overstate the true Q3 lift.
2. **A/B Test — Household/Client Spillovers (SUTVA Violation):** Randomizing at the *appointment* level means a repeat client or family member could receive a reminder on one visit (Treatment) and expect it on the next (Control), slightly attenuating the estimated effect.
3. **Selection & Missing Walk-In IDs:** Walk-ins lack `client_id` (~28% of traffic). If the Q3 campaign shifted walk-ins into registered bookings (or vice versa), composition bias could affect visit-level averages.
4. **Measurement Drift in Disguised No-Shows:** Our 15-minute `cancel_lead_mins` threshold is heuristic; if front-desk staff in certain outlets systematically delay logging cancellations, true no-shows could still be misclassified.
5. **Novelty & Hawthorne Effects:** A 4-week reminder lift may partially decay once WhatsApp notifications become routine (recommended: monitor 90-day post-rollout holdout).
