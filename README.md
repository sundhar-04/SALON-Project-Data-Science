# Coimbatore Salon & Spa Chain — Experimentation & Causal Analysis

End-to-end A/B test design, statistical evaluation, CUPED variance reduction, and Difference-in-Differences (DiD) causal analysis for a 22-outlet Coimbatore salon and spa chain (`300,000` appointment & retail records).

## Repository Structure

```text
├── data/
│   ├── salon_appointments_sales.csv            # 300,000 Coimbatore records (22 outlets)
│   ├── control_region_appointments_sales.csv   # 135,000 Madurai/Trichy control records (10 outlets)
│   ├── ab_experiment_dataset.csv               # 48,000 A/B test booked appointments
│   └── results_summary.json                    # Verified statistical outputs
├── deliverables/
│   ├── 01_experiment_design_document.md        # Hypothesis, metrics, power analysis
│   ├── 02_salon_experiment_causal_analysis.ipynb
│   ├── 03_one_page_decision_memo.md            # Executive decision memo (Markdown)
│   ├── 03_one_page_decision_memo.docx          # Executive decision memo (Word)
│   └── figures/                                # Power curve, SMD, Bootstrap/CUPED, DiD, Segments
└── scripts/
    ├── 01_generate_data.py
    ├── 02_run_analysis.py
    ├── 03_build_notebook.py
    └── 04_export_memo_docx.py
```

## Key Findings
- **Data Hygiene:** Reclassified `24,948` disguised no-shows (logged as `Cancelled` within `<= 15` mins of start), revealing a `13.57%` true booked no-show rate (`2.03%` raw). Canonicalized `32` outlet-specific service names into `8` services and flagged `27.95%` walk-ins lacking `client_id`.
- **A/B Test (WhatsApp 24h/2h Reminders + 1-Click Reschedule) — GO:** `-2.91 pp` no-show rate (`95% CI: [-3.46, -2.36] pp`, $p < 10^{-24}$), `+₹51.43` revenue per booked appointment, no SRM ($p = 0.1122$), all covariates balanced ($|\text{SMD}| \le 0.0173$). CUPED reduced variance by `5.18%` (`1.5` days saved on a 28-day test).
- **Q3 Causal Audit (Difference-in-Differences vs. Madurai/Trichy) — GO / RETAIN:** True causal lift is `+₹122.51` per completed visit (`95% CI: [+₹78.80, +₹166.21]`, `+5.30%`), showing ~two-thirds of the naive `+16.23%` before-after claim was seasonal. Parallel trends validated ($p = 0.1494$).
