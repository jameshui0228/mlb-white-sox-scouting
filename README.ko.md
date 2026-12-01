# 메이저리그 투·타 트렌드 연구 및 시카고 화이트삭스 영입 스카우팅

**277만 구 거시 트렌드 분석, MLB+AAA 도메인 적응 스크리닝, 그리고 프런트 규격 1페이지 스카우팅 도씨에 설계**

2026년 11–12월 완료 ([고려대학교 SDA](https://ku-sda.com) & 비선출 로그). 본 저장소의 후보 평가·계약 추정·`20–80` 스케일은 공개 데이터 기반 정량 스크리닝 결과이며, 실제 구단 영입 자문이 아닙니다.

[통합 전략 보고서 (PDF)](reports/cws_2027_acquisition_strategy_integrated_report.pdf) · [15분 발표 자료 (PPTX)](presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx) · [KU-SDA 매거진 원고 (MD)](presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md) · [5페이지 요약 브리프 (PDF)](reports/executive_scouting_brief_5p.pdf) · [Wilber Dotel 투수 도씨에](reports/cws_pitcher_wilber_dotel_dossier.md) · [English](README.md)

## 핵심 요약 (At a Glance)

| 구분 | 핵심 결과 |
|---|---|
| **MLB 투수 트렌드** | 2023–2026 Statcast 약 **277만 구 · 2,084 투수-시즌** 분석 — 단독 횡변화구 가치 하락 대비 싱커·스플리터·수직 터널링 조합 우위 규명 |
| **MLB 타자 트렌드** | 단순 배트 스피드를 넘어 선구안(`Chase%`·`BB%`) · 정타/배럴(`xwOBA`·`Barrel%`) · `95mph+` 싱커/포심 구간별 약점 분리 진단 |
| **팀 병목 진단 (CWS)** | 시카고 화이트삭스 선발 이닝 MLB 30위(`674.2 IP`)·불펜 과부하(`766.0 IP`), 외야 내부 배럴률 열세(`4.96%`) 및 좌익수 수비 공백(`-7 OAA`) 도출 |
| **투수 퍼널 마이닝** | MLB+AAA 통합 `1,213명` → 보직 적합 `156명` → 최종 `3인` → **1순위 타겟 우완 `Wilber Dotel` (PIT) 도출** |
| **외야 타겟 평가** | 외야 장타와 좌익수 수비(`+3 OAA`)를 단기 저비용으로 메울 **외야수 `Tyrone Taylor`** (`wRC+ 127`, 배럴 `8.7%`) 평가 |
| **스카우팅 양식 표준화** | MLB 현직 스카우트(애리조나 다이아몬드백스) 커피챗·피드백을 반영해 **`A1~D` Role 10점 확률 배분 + `PRES/FUT` `20–80` 수치 근거** 1페이지 표준 양식 구축 |

![Wilber Dotel 4단계 퍼널 및 20-80 스카우팅 카드](outputs/charts/cws_final1_chart1_funnel_to_one_and_20_80_card.png)

## 빠른 결과 확인 데모

별도 API 키나 외부 패키지 없이 저장된 트렌드 지표 요약표와 리포트 산출물 무결성을 즉시 점검할 수 있습니다.

```bash
git clone https://github.com/jameshui0228/mlb-white-sox-scouting.git
cd mlb-white-sox-scouting
python3 scripts/portfolio_demo.py
```

## 주요 산출물 안내

| 분류 | 파일 경로 | 설명 |
|---|---|---|
| **통합 전략 보고서** | [`reports/cws_2027_acquisition_strategy_integrated_report.pdf`](reports/cws_2027_acquisition_strategy_integrated_report.pdf) | MLB 트렌드 → 화이트삭스 진단 → 4단계 마이닝 → Wilber Dotel 도씨에까지 한 권으로 묶은 최종 통합 보고서 |
| **15분 발표 PPTX & 대본** | [`presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx`](presentation_and_magazine/시카고_화이트삭스_2027_스카우팅_15분발표.pptx) · [발표대본 큐시트](presentation_and_magazine/발표대본_15분_큐시트.md) | 15분 분량 발표 슬라이드 덱과 타임라인별 발표 대본 |
| **KU-SDA 매거진 패키지** | [`presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md`](presentation_and_magazine/KU_SDA_매거진_원고_시카고화이트삭스_스카우팅.md) · [웹 프리뷰 (HTML)](presentation_and_magazine/KU_SDA_매거진_웹프리뷰_시카고화이트삭스.html) · [카드요약/홍보카피](presentation_and_magazine/KU_SDA_웹업로드_카드요약_및_홍보카피.md) | `ku-sda.com` 발행용 매거진 롱폼 원고, 웹 프리뷰, Rate Field 대표 사진 및 에디토리얼 차트(PNG/SVG) |
| **통합 요약 브리프** | [`reports/executive_scouting_brief_5p.pdf`](reports/executive_scouting_brief_5p.pdf) | MLB 현직 스카우터 커피챗용 5페이지 요약본 (`SDA 소개 → 타자/투수 트렌드 → 화이트삭스 타자/투수 스카우팅`) |
| **MLB 투수 트렌드** | [`reports/mlb_pitching_trends_2023_2026.pdf`](reports/mlb_pitching_trends_2023_2026.pdf) · [`.md`](reports/mlb_pitching_trends_2023_2026.md) | 2023–2026 MLB 277만 구 구종 가치(`RV/100`)·터널링·이닝 설계 분석 |
| **MLB 타자 트렌드** | [`reports/mlb_hitting_trends.pdf`](reports/mlb_hitting_trends.pdf) | 현대 MLB 타자 득점 생산 구조 및 팀 맞춤형 로스터 보강 기준 |
| **화이트삭스 마운드 진단** | [`reports/cws_mound_diagnosis.pdf`](reports/cws_mound_diagnosis.pdf) · [`.md`](reports/cws_mound_360_diagnosis.md) | 시카고 화이트삭스 마운드 360도 정밀 진단 및 외부 수혈 블루프린트 |
| **투수 타겟 마이닝 (Step 3)** | [`reports/cws_step3_target_pitcher_mining.md`](reports/cws_step3_target_pitcher_mining.md) · [`.pdf`](reports/cws_step3_pitcher_mining_summary.pdf) | MLB+AAA 도메인 적응 4단계 퍼널(`1,213 → 156 → 3`), SHAP 중요도 및 민감도 검증 |
| **최종 1인 투수 도씨에** | [`reports/cws_pitcher_wilber_dotel_dossier.md`](reports/cws_pitcher_wilber_dotel_dossier.md) | 우완 `Wilber Dotel` 정밀 스카우팅 도씨에 및 피칭랩 볼배합 재편 처방 |
| **외야수 스카우팅 리포트** | [`reports/cws_outfielder_tyrone_taylor_scouting.pdf`](reports/cws_outfielder_tyrone_taylor_scouting.pdf) | 외야수 `Tyrone Taylor` 공·수·주 스카우팅 리포트 및 단기 계약 제안 |
| **1p 스카우팅 빈 양식** | [`templates/front_office_1p_scouting_form_blank.pdf`](templates/front_office_1p_scouting_form_blank.pdf) | 투수·야수 A4 1페이지 프런트 표준 빈 양식 (`Role SUM=10` 확률 배분 + `PRES/FUT` `20–80`) |

## 공개 범위 및 해석 유의사항

- 모든 정량 지표(`Baseball Savant`, `FanGraphs`, `MiLB Statcast`)는 공개 데이터 기반 **1차 스크리닝 잠정치**입니다.
- 실제 영입 의사결정 전에는 구종 노출(`Tipping`), 팔 각도/메디컬 이력, 워크에식(`Makeup`)에 대한 현장·영상 검증이 반드시 병행되어야 합니다.
