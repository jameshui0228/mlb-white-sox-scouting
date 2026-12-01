# MLB Macro Trends & Chicago White Sox Target Scouting

**Connecting 2.77M-pitch league trends, MLB+AAA domain-adapted screening, and front-office scouting dossiers.**

Completed in November–December 2026 ([SDA](https://ku-sda.com) & NON-PRO LOG). Candidate evaluations, contract estimates, and `20–80` grades are public-data analytical assessments, not official club advice.

[Integrated Strategy Report (PDF)](reports/cws_2027_acquisition_strategy_integrated_report.pdf) · [15-Min Presentation (PPTX)](presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx) · [KU-SDA Magazine Feature (KR)](presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md) · [5-Page Executive Brief (PDF)](reports/executive_scouting_brief_5p.pdf) · [Wilber Dotel Dossier](reports/cws_pitcher_wilber_dotel_dossier.md) · [한국어](README.ko.md)

## At a Glance

| Area | Outcome |
|---|---|
| Macro pitching study | ~2.77M Statcast pitches across 2,084 pitcher-seasons (2023–2026); quantified standalone horizontal breaker decay vs. vertical-tunneling arsenals |
| Macro hitting study | Plate-discipline (`Chase%`, `BB%`), contact quality (`xwOBA`, `Barrel%` vs. raw bat speed), and pitch/zone matchup vulnerability diagnostics |
| Team deficit diagnosis | Chicago White Sox ranked 30th in starter workload (`674.2 IP`) with MLB-high bullpen load (`766.0 IP`), plus `4.96%` OF barrel rate and `-7 OAA` LF defense |
| Pitcher funnel | `1,213` MLB+AAA pitchers → `156` role-fit arms → `3` finalists → **1 primary buy-low target (`Wilber Dotel`, PIT RHP)** |
| Hitter evaluation | **OF `Tyrone Taylor`** evaluated as a short-term, low-guarantee LF defense (`+3 OAA`) and contact/barrel (`127 wRC+`, `8.7% Barrel%`) platoon fit |
| Scouting form standard | 1-page Pitcher & Position Player form (`A1–D` 10-point Role Probability distribution + compact `PRES/FUT` `20–80` grades), refined after coffee-chat feedback with an active MLB (Arizona Diamondbacks) scout |

![Wilber Dotel 4-Stage Funnel & 20-80 Card](outputs/charts/cws_final1_chart1_funnel_to_one_and_20_80_card.png)

## Quick Verification Demo

No API keys or third-party packages required. Prints stored MLB pitching trend metrics and verifies all repository deliverables.

```bash
git clone https://github.com/jameshui0228/mlb-white-sox-scouting.git
cd mlb-white-sox-scouting
python3 scripts/portfolio_demo.py
```

## Key Analytical Findings

### 1. MLB Macro Trends (2023–2026)
- **Pitching (~2.77M pitches):** Standalone horizontal movement lost run value (`Slider` `-58.1%`, `Sweeper` `-48.3%` in `RV/100`), while `Sinker` (`+0.359 RV/100`, #1) and `Splitter` (`+0.230`, #2) led MLB. Pairing sweepers with vertical-plane separation shifted `RV/100` from `-0.238` to `+0.429`, and vertical eye-level changes raised `Whiff%` from `20.11%` to `35.98%`.
- **Hitting:** Raw bat speed alone did not sustain offense without discipline and contact angle (`Barrel%` + low `Chase%`), requiring count- and zone-specific diagnostics against `95+ mph` sinker/four-seam usage (`9% → 31%` league share).

### 2. Chicago White Sox Pitcher Target: Wilber Dotel (RHP)
- **Why CWS needs this profile:** With `674.2` rotation innings (30th) and `+12 OAA` infield defense at Rate Field, CWS benefits disproportionately from pre-arbitration groundball/multi-inning bulk arms rather than expensive flyball free agents.
- **Underlying skill vs. surface ERA:** Despite a `4.46` surface ERA (`63.2% LOB%` across `42.1 MLB IP`), Dotel posted `3.22 MLB FIP` (`3.81 xERA`), `98.3 mph` four-seam velocity, `46.3% GB%`, `0.64 HR/9`, and a `111.5 Stuff+` / `.197 xwOBA` slider (`$0.80M`, 6 years of club control, 2 option years).
- **Pitching Lab & video checks:** Reallocate RHB usage toward Sinker (`25%`) + Slider (`30%`), scrap the underperforming changeup, and inspect live video/medicals for splitter arm-angle drop (`-5.4°` tipping risk) and prior June lat tightness.

![Wilber Dotel SSW Arsenal & Pitching Lab Remodel](outputs/charts/cws_final1_chart2_dotel_arsenal_ssw_and_remodel.png)

### 3. Chicago White Sox Outfield Target: Tyrone Taylor (OF)
- **Roster fit:** Addresses CWS's internal outfield barrel shortage (`4.96%` vs. `8.03%` comp group) and `-7 OAA` left-field deficit following a `2026` rebound (`127 wRC+`, `K%` `22.3% → 17.0%`, `Barrel%` `3.8% → 8.7%`, `+3 LF OAA`, `29.2 ft/s` sprint speed).
- **Caution & structure:** Small `2026` sample (`241 PA`) and `5.8% BB%` warrant a 1-year, low-guarantee contract centered on LF rotation, late-inning defense, and platoon matchups (`2027` baseline projection: `88 wRC+`, `0.7 WAR` over `341 PA`).

## Deliverables & Repository Map

| Category | File | Description |
|---|---|---|
| **Integrated Strategy Report** | [`reports/cws_2027_acquisition_strategy_integrated_report.pdf`](reports/cws_2027_acquisition_strategy_integrated_report.pdf) | Unified end-to-end report consolidating MLB macro trends, CWS mound diagnosis, mining funnel, and Wilber Dotel scouting dossier |
| **15-Min Presentation & Script** | [`presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx`](presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx) · [Cue Sheet (MD)](presentation_and_magazine/발표대본_15분_큐시트.md) | 15-minute live presentation deck and timed speaker cue sheet |
| **KU-SDA Magazine Package** | [`presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md`](presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md) · [Web Preview (HTML)](presentation_and_magazine/KU_SDA_매거진_웹프리뷰_시카고화이트삭스.html) · [Card Copy](presentation_and_magazine/KU_SDA_웹업로드_카드요약_및_홍보카피.md) | Publication-ready `ku-sda.com` long-form editorial feature, browser preview, Rate Field hero image, and editorial PNG/SVG charts |
| **Executive Summary** | [`reports/executive_scouting_brief_5p.pdf`](reports/executive_scouting_brief_5p.pdf) | 5-page visual brief prepared for MLB scout coffee chat (SDA → MLB Trends → CWS Targets) |
| **MLB Macro Trends** | [`reports/mlb_pitching_trends_2023_2026.pdf`](reports/mlb_pitching_trends_2023_2026.pdf) · [`.md`](reports/mlb_pitching_trends_2023_2026.md) | 2023–2026 Statcast pitching trend study (`2.77M` pitches) |
| **MLB Hitting Trends** | [`reports/mlb_hitting_trends.pdf`](reports/mlb_hitting_trends.pdf) | MLB offensive trend & roster-construction study |
| **CWS Mound Diagnosis** | [`reports/cws_mound_diagnosis.pdf`](reports/cws_mound_diagnosis.pdf) · [`.md`](reports/cws_mound_360_diagnosis.md) | 360-degree diagnostic of Chicago White Sox pitching bottlenecks |
| **Pitcher Mining (Step 3)** | [`reports/cws_step3_target_pitcher_mining.md`](reports/cws_step3_target_pitcher_mining.md) · [`.pdf`](reports/cws_step3_pitcher_mining_summary.pdf) | MLB+AAA domain-adapted screening (`1,213 → 156 → 3`), SHAP & sensitivity checks |
| **Final 1-Man Pitcher Dossier** | [`reports/cws_pitcher_wilber_dotel_dossier.md`](reports/cws_pitcher_wilber_dotel_dossier.md) | Deep-dive scouting report & Pitching Lab plan for RHP Wilber Dotel |
| **Outfielder Scouting** | [`reports/cws_outfielder_tyrone_taylor_scouting.pdf`](reports/cws_outfielder_tyrone_taylor_scouting.pdf) | CWS outfield fit & `20–80` evaluation for OF Tyrone Taylor |
| **1-Page Scouting Standard** | [`templates/front_office_1p_scouting_form_blank.pdf`](templates/front_office_1p_scouting_form_blank.pdf) | Standardized 2-page A4 blank form (Pitcher & Position Player; `A1–D` 10-pt Role Probability + `PRES/FUT` `20–80`) |
| **Charts & Tables** | [`outputs/charts/`](outputs/charts/) · [`outputs/tables/`](outputs/tables/) | Funnel, SHAP, AAA translation, SSW arsenal charts, and aggregated CSV metrics |
| **Scripts** | [`scripts/`](scripts/) | Savant/MiLB collection, domain-adapted screening, and dossier chart generation |

## Scope & Disclosure

- Publicly derived metrics (`Baseball Savant`, `FanGraphs`, `MiLB Statcast`) represent first-stage quantitative screening.
- `20–80` grades and `A1–D` role probabilities derived from public tracking data are provisional; live eye-test video, medical records, and clubhouse/makeup evaluations are mandatory before any front-office action.
- Large raw pitch-by-pitch Statcast CSVs are excluded from version control (`.gitignore`); summary tables and reproducible pipeline scripts are provided.
