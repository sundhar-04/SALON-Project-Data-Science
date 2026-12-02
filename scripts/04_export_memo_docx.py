"""
Export deliverables/03_one_page_decision_memo.md as a formatted Word document:
deliverables/03_one_page_decision_memo.docx
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE_DIR, "deliverables", "03_one_page_decision_memo.docx")


def set_cell_shading(cell, color_hex):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color_hex)
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_styled(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    run.bold = True
    if level == 0:
        run.font.size = Pt(15)
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    elif level == 1:
        run.font.size = Pt(11.5)
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    else:
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(2)
    r1 = p.add_run(bold_prefix)
    r1.bold = True
    r1.font.size = Pt(9.5)
    r2 = p.add_run(text)
    r2.font.size = Pt(9.5)
    return p


def main():
    doc = docx.Document()

    # Page margins for a crisp one-page executive memo
    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(9.5)

    # Title
    title = add_heading_styled(doc, "Executive Decision Memo: Coimbatore Salon & Spa Chain", level=0)
    title.paragraph_format.space_before = Pt(0)

    # Memo Header Block
    meta_lines = [
        ("To: ", "Executive Leadership & Operations"),
        ("From: ", "Data Science & Experimentation"),
        ("Date: ", "December 2, 2026"),
        ("Subject: ", "Go/No-Go Recommendation — Automated Reminder A/B Test & Q3 Causal Audit"),
    ]
    for label, val in meta_lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1)
        r1 = p.add_run(label)
        r1.bold = True
        r1.font.size = Pt(9.5)
        r2 = p.add_run(val)
        r2.font.size = Pt(9.5)

    # Section 1
    add_heading_styled(doc, "1. Executive Summary & Recommendations", level=1)

    headers = ["Initiative", "Method", "Causal Impact (95% CI)", "Decision"]
    rows = [
        [
            "New Initiative: Automated 24h/2h WhatsApp Reminder + 1-Click Reschedule",
            "Randomized A/B Test (N = 48,000 booked appts, 28 days)",
            "-2.91 pp No-Show Rate ([-3.46, -2.36] pp, p < 10⁻²⁴); +₹51.43 Rev/Booked Appt ([+₹14.52, +₹88.34])",
            "GO\n(Full Rollout)",
        ],
        [
            "Last Quarter (Q3) Change: Express Spa & Loyalty Push",
            "Difference-in-Differences vs. Madurai/Trichy (32 outlets, 435k rows)",
            "+₹122.51 Rev/Completed Visit ([+₹78.80, +₹166.21], +5.30% real lift vs. +16.23% naive claim)",
            "GO / RETAIN\n(Right-size expectations)",
        ],
    ]

    table = doc.add_table(rows=1 + len(rows), cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        set_cell_shading(cell, "1B365D")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row_data in enumerate(rows):
        for j, val in enumerate(row_data):
            cell = table.rows[i + 1].cells[j]
            if i % 2 == 1:
                set_cell_shading(cell, "F4F6F9")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            if j == 3:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.size = Pt(8.8)
            if j == 3:
                r.bold = True
                r.font.color.rgb = RGBColor(0x1E, 0x7E, 0x34)

    # Section 2
    add_heading_styled(doc, "2. Key Findings", level=1)

    add_heading_styled(doc, "A. Data Hygiene Fixes (300,000 Coimbatore Records, 22 Outlets)", level=2)
    add_bullet(doc, "Disguised No-Shows: ", 'Raw logs showed a 2.03% no-show rate, but 24,948 booked appointments were logged as "Cancelled" within ≤15 minutes of (or after) start time. True booked no-show rate is 13.57%.')
    add_bullet(doc, "Service Taxonomy & Walk-Ins: ", "32 outlet-specific service names were standardized to 8 canonical services (0 unmapped). 27.95% (83,839 rows) were walk-ins without client_id and were excluded from client-level retention denominators.")

    add_heading_styled(doc, "B. A/B Test: Automated WhatsApp Reminders — GO", level=2)
    add_bullet(doc, "Integrity Checks Passed: ", "No Sample Ratio Mismatch (Control 50.36% vs. Treatment 49.64%, χ² = 2.523, p = 0.112). All 12 pre-treatment covariates balanced (|SMD| ≤ 0.0173 < 0.10).")
    add_bullet(doc, "Primary & Guardrail Impact: ", "No-show rate fell from 11.93% to 9.02% (-2.91 pp, Bootstrap 95% CI: [-3.46, -2.37] pp). Advance cancellations rose +1.39 pp ([+0.91, +1.87] pp) as clients rescheduled instead of no-showing. Revenue per booked appointment rose +₹51.43 ([+₹14.52, +₹88.34]), with no dilution in revenue per completed visit (+₹19.03, p = 0.357) or 60-day retention (+0.73 pp, p = 0.104).")
    add_bullet(doc, "Segmentation: ", "Strongest in Flagship Malls (-3.51 pp, [-4.55, -2.48]) and App/WhatsApp bookings (-3.53 pp / -3.24 pp); smaller but significant in Phone (-2.14 pp).")
    add_bullet(doc, "CUPED Variance Reduction: ", "Adjusting for pre_noshow_rate (θ = 0.700) yielded -3.03 pp ([-3.56, -2.50] pp), cutting variance by 5.18% (1.5 days saved on a 28-day test; multi-covariate OLS cut variance by 5.70%).")

    add_heading_styled(doc, "C. Last Quarter's Change (Q3 Causal Audit) — GO / RETAIN (With Caveat)", level=2)
    add_bullet(doc, "Seasonal Confounding Exposed: ", "Coimbatore's naive before-after revenue per visit jumped +₹375.37 (+16.23%), but comparable Madurai/Trichy control outlets also grew +₹242.38 (+10.55%) from Q3 festive/wedding demand.")
    add_bullet(doc, "True Causal DiD Effect: ", "+₹122.51 per completed visit (95% CI: [+₹78.80, +₹166.21], p < 0.0001, +5.30% real lift) and +2.70 pp product attach rate ([+1.77, +3.62] pp). Roughly two-thirds of the claimed +16.23% gain was seasonal.")
    add_bullet(doc, "Parallel Trends Validated: ", "Event-study pre-period leads joint F-test p = 0.1494 (no pre-trend divergence); pre-period placebo DiD was null (-₹13.75, p = 0.3605). Gains concentrated in Flagship Malls (+₹238.49) vs. Neighborhood (+₹90.61).")

    # Section 3
    add_heading_styled(doc, "3. What Could Make Our Causal Estimate Wrong? (Threats to Validity)", level=1)
    threats = [
        ("DiD — Regional Demand Shocks (Violation of Common Shocks): ", "If Coimbatore experienced a city-specific economic or wedding-season surge in Q3 that Madurai/Trichy did not, DiD would overstate the true Q3 lift."),
        ("A/B Test — Household/Client Spillovers (SUTVA Violation): ", "Randomizing at the appointment level means a repeat client or family member could receive a reminder on one visit (Treatment) and expect it on the next (Control), slightly attenuating the estimated effect."),
        ("Selection & Missing Walk-In IDs: ", "Walk-ins lack client_id (~28% of traffic). If the Q3 campaign shifted walk-ins into registered bookings (or vice versa), composition bias could affect visit-level averages."),
        ("Measurement Drift in Disguised No-Shows: ", "Our 15-minute cancel_lead_mins threshold is heuristic; if front-desk staff in certain outlets systematically delay logging cancellations, true no-shows could still be misclassified."),
        ("Novelty & Hawthorne Effects: ", "A 4-week reminder lift may partially decay once WhatsApp notifications become routine (recommended: monitor 90-day post-rollout holdout)."),
    ]
    for i, (prefix, desc) in enumerate(threats, 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.15)
        r0 = p.add_run(f"{i}. {prefix}")
        r0.bold = True
        r0.font.size = Pt(9.2)
        r1 = p.add_run(desc)
        r1.font.size = Pt(9.2)

    doc.save(OUT_PATH)
    print(f"Saved Word document to {OUT_PATH}")


if __name__ == "__main__":
    main()
