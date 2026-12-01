#!/usr/bin/env python3
"""Offline verification demo for mlb-white-sox-scouting deliverables and stored summary tables."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "reports/cws_2027_acquisition_strategy_integrated_report.pdf",
    "reports/executive_scouting_brief_5p.pdf",
    "reports/mlb_pitching_trends_2023_2026.pdf",
    "reports/mlb_hitting_trends.pdf",
    "reports/cws_mound_diagnosis.pdf",
    "reports/cws_step3_target_pitcher_mining.md",
    "reports/cws_pitcher_wilber_dotel_dossier.md",
    "reports/cws_outfielder_tyrone_taylor_scouting.pdf",
    "presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx",
    "presentation_and_magazine/발표대본_15분_큐시트.md",
    "presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md",
    "presentation_and_magazine/KU_SDA_매거진_웹프리뷰_시카고화이트삭스.html",
    "templates/front_office_1p_scouting_form_blank.pdf",
    "outputs/tables/mlb_2023_2026_pitching_trend_master_metrics.csv",
]


def main() -> None:
    print("=== MLB Macro Trends & Chicago White Sox Scouting — Artifact Check ===")
    missing = [rel for rel in REQUIRED_FILES if not (ROOT / rel).exists()]
    if missing:
        raise SystemExit(f"Missing required files: {missing}")
    print(f"[OK] Verified {len(REQUIRED_FILES)} core reports, templates, and summary tables.\n")

    trend_csv = ROOT / "outputs/tables/mlb_2023_2026_pitching_trend_master_metrics.csv"
    with trend_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded {len(rows)} rows from {trend_csv.name}:")
    for row in rows[:8]:
        print(" ", dict(list(row.items())[:5]))


if __name__ == "__main__":
    main()
