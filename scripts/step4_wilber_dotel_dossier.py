# -*- coding: utf-8 -*-
"""
Step 4 Final 1-Man Target Conclusion & 20-80 Scouting Scale Pipeline
Target: Wilber Dotel (PIT, RHP, MLBAM #696062) — Narrowed from Step 3 v3.0 Final 3
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Configure Korean font cleanly for macOS
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

BASE = "./data/mlb_raw"
D01 = f"{BASE}/01_league_scan"
D04 = f"{BASE}/04_market_and_papers"
ART = "./outputs"

# 1. Load Verified Datasets
pool = pd.read_csv(f"{D01}/step3_cws_2027_hidden_gem_scored_pool.csv")
fg = pd.read_csv(f"{D01}/fangraphs_mlb_pitchers_stuff_plus_advanced_2023_2026.csv", low_memory=False)
pm = pd.read_csv(f"{D01}/savant_pitch_movement_min10_2026.csv", low_memory=False)
rv = pd.read_csv(f"{D01}/savant_pitch_arsenal_run_values_2026.csv", low_memory=False)
ssw = pd.read_csv(f"{D01}/savant_ssw_active_spin_min10_2026.csv", low_memory=False)
st = pd.read_csv(f"{D01}/savant_swing_take_min10_2026.csv", low_memory=False)
rg = pd.read_csv(f"{D01}/savant_pitcher_running_game_2026.csv", low_memory=False)
splits = pd.read_csv(f"{D01}/mlb_2026_platoon_and_risp_splits_pitching.csv", low_memory=False)
aaa_ars = pd.read_csv(f"{D01}/milb_triple_a_statcast_pitch_arsenals_2026.csv", low_memory=False)
m360 = pd.read_csv(f"{D01}/mlb_2023_2026_master_pitcher_360_panel.csv", low_memory=False)

# 2. Build Empirical 20-80 Scouting Table for Wilber Dotel (#696062)
fg26 = fg[(fg["Season"] == 2026) & (fg["IP"] >= 20)].copy()
dot_fg = fg26[fg26["xMLBAMID"] == 696062].iloc[0]
yr_col = [c for c in m360.columns if c.lower() in ["year", "season"]][0]
m26 = m360[(m360[yr_col] == 2026) & (m360["ip"] >= 20)].copy()

def emp_pct(series, val, higher_better=True):
    s = pd.to_numeric(series, errors="coerce").dropna()
    pct = (s < val).mean() * 100.0 if higher_better else (s > val).mean() * 100.0
    z = (val - s.mean()) / s.std()
    if not higher_better:
        z = -z
    return float(z), float(pct)

# Compute sub-component z-scores & percentiles
z_ff_v, p_ff_v = emp_pct(pm[(pm["pitch_type"] == "FF") & (pm["pitches_thrown"] >= 50)]["avg_speed"], 98.3, True)
z_ff_stf, p_ff_stf = emp_pct(fg26["sp_s_FF"], dot_fg["sp_s_FF"], True)
z_ff_xw, p_ff_xw = emp_pct(rv[(rv["pitch_type"] == "FF") & (rv["pitches"] >= 50)]["est_woba"], 0.295, False)
z_ext, p_ext = emp_pct(m26["release_extension"], 6.68, True)
z_ff_comp = 0.35 * z_ff_v + 0.20 * z_ext + 0.25 * z_ff_stf + 0.20 * z_ff_xw

z_sl_v, p_sl_v = emp_pct(pm[(pm["pitch_type"] == "SL") & (pm["pitches_thrown"] >= 50)]["avg_speed"], 88.0, True)
z_sl_stf, p_sl_stf = emp_pct(fg26["sp_s_SL"], dot_fg["sp_s_SL"], True)
z_sl_pit, p_sl_pit = emp_pct(fg26["sp_p_SL"], dot_fg["sp_p_SL"], True)
z_sl_xw, p_sl_xw = emp_pct(rv[(rv["pitch_type"] == "SL") & (rv["pitches"] >= 50)]["est_woba"], 0.197, False)
z_sl_ssw, p_sl_ssw = emp_pct(ssw[(ssw["api_pitch_type"] == "SL") & (ssw["n_pitches"] >= 50)]["diff2"], 43.12, True)
z_sl_comp = 0.20 * z_sl_v + 0.25 * z_sl_stf + 0.20 * z_sl_pit + 0.20 * z_sl_xw + 0.15 * z_sl_ssw

z_fc_v, p_fc_v = emp_pct(pm[(pm["pitch_type"] == "FC") & (pm["pitches_thrown"] >= 50)]["avg_speed"], 92.5, True)
z_fc_pit, p_fc_pit = emp_pct(fg26["sp_p_FC"], dot_fg["sp_p_FC"], True)
z_fc_whf, p_fc_whf = emp_pct(rv[(rv["pitch_type"] == "FC") & (rv["pitches"] >= 50)]["whiff_percent"], 31.2, True)
z_fc_rv, p_fc_rv = emp_pct(rv[(rv["pitch_type"] == "FC") & (rv["pitches"] >= 50)]["run_value_per_100"], 1.7, True)
z_fc_stf, p_fc_stf = emp_pct(fg26["sp_s_FC"], dot_fg["sp_s_FC"], True)
z_fc_comp = 0.25 * z_fc_v + 0.25 * z_fc_pit + 0.20 * z_fc_whf + 0.15 * z_fc_rv + 0.15 * z_fc_stf

z_si_v, p_si_v = emp_pct(pm[(pm["pitch_type"] == "SI") & (pm["pitches_thrown"] >= 50)]["avg_speed"], 97.1, True)
z_si_stf, p_si_stf = emp_pct(fg26["sp_s_SI"], dot_fg["sp_s_SI"], True)

z_fs_v, p_fs_v = emp_pct(pm[(pm["pitch_type"] == "FS") & (pm["pitches_thrown"] >= 30)]["avg_speed"], 87.4, True)
z_fs_x, p_fs_x = emp_pct(pm[(pm["pitch_type"] == "FS") & (pm["pitches_thrown"] >= 30)]["pitcher_break_x"], 13.6, True)

z_bb, p_bb = emp_pct(fg26["BB%"], dot_fg["BB%"], False)
z_loc, p_loc = emp_pct(fg26["sp_location"], dot_fg["sp_location"], True)
z_shd, p_shd = emp_pct(st[st["pitches"] >= 300]["runs_shadow"], 8.573, True)
z_rg, p_rg = emp_pct(rg[rg["n_init"] >= 100]["runs_prevented_on_running_attr"], 0.295, True)
z_fip, p_fip = emp_pct(fg26["FIP"], dot_fg["FIP"], False)
z_gb, p_gb = emp_pct(fg26["GB%"], dot_fg["GB%"], True)
z_hr, p_hr = emp_pct(fg26["HR/9"], dot_fg["HR/9"], False)

scouting_card = pd.DataFrame([
    {
        "tool_ko": "포심 패스트볼 (FF)",
        "tool_short": "포심 (FF)",
        "usage_2026": "45.3% (MLB) / 50.4% (AAA)",
        "velo_mph": "98.3 (최고 100+)",
        "present_grade": 60,
        "future_grade": 65,
        "raw_velo_grade": 70,
        "key_mlb_pct": round(p_ff_v, 1),
        "evidence": f"MLB 구속 98.3mph(상위 5.7%), 익스텐션 6.68~6.74ft(73%ile), iVB 16.1\", Stuff+ 104.4(76%ile), xwOBA .295(77%ile)"
    },
    {
        "tool_ko": "SSW 슬라이더 (SL)",
        "tool_short": "슬라이더 (SL)",
        "usage_2026": "21.4% (MLB) / 22.3% (AAA)",
        "velo_mph": "88.0",
        "present_grade": 60,
        "future_grade": 65,
        "raw_velo_grade": 60,
        "key_mlb_pct": round(p_sl_xw, 1),
        "evidence": f"Stuff+ 111.5 · Pitching+ 110.1(76%ile), SSW -43.1°(+1시간15분, 84%ile), MLB xwOBA .197(93.5%ile), K% 31.0%"
    },
    {
        "tool_ko": "브릿지 커터 (FC)",
        "tool_short": "커터 (FC)",
        "usage_2026": "24.5% (MLB) / 17.1% (AAA)",
        "velo_mph": "92.5",
        "present_grade": 55,
        "future_grade": 60,
        "raw_velo_grade": 60,
        "key_mlb_pct": round(p_fc_pit, 1),
        "evidence": f"구속 92.5mph(86%ile), Location+ 108.9 · Pitching+ 110.8(89%ile), MLB Whiff% 31.2%(AAA 39.1%), +1.7 RV/100"
    },
    {
        "tool_ko": "파워 싱커 (SI)",
        "tool_short": "싱커 (SI)",
        "usage_2026": "1.8% (MLB 미개봉 무기)",
        "velo_mph": "97.1",
        "present_grade": 45,
        "future_grade": 55,
        "raw_velo_grade": 60,
        "key_mlb_pct": round(p_si_v, 1),
        "evidence": f"구속 97.1mph(90%ile), 암사이드 런 13.6\" · 총 무브 20.1\"(-30분 SSW), 원석 Stuff+ 102.6 — 우타자 땅볼 유도 핵심 개조축"
    },
    {
        "tool_ko": "스플리터 (FS)",
        "tool_short": "스플리터 (FS)",
        "usage_2026": "5.4% (MLB) / 8.8% (AAA)",
        "velo_mph": "87.4",
        "present_grade": 45,
        "future_grade": 55,
        "raw_velo_grade": 55,
        "key_mlb_pct": round(p_fs_x, 1),
        "evidence": f"포심 대비 -10.9mph 감속, 저회전 1,250rpm, 횡변화 13.6\"(80%ile), AAA Whiff% 34.8% / xwOBA .246 (팔각도 -5.4° 노출 교정 시 55)"
    },
    {
        "tool_ko": "제구 · 커맨드 (CMD)",
        "tool_short": "제구·커맨드",
        "usage_2026": "BB% 8.8% / Loc+ 99.9",
        "velo_mph": "-",
        "present_grade": 45,
        "future_grade": 50,
        "raw_velo_grade": 50,
        "key_mlb_pct": round(p_loc, 1),
        "evidence": f"MLB BB% 8.79%(51%ile), Location+ 99.9(51%ile), 섀도우 존 +8.57점(58%ile); 우타자 상대 포심 복판 실투 교정 시 평균(50) 안착"
    },
    {
        "tool_ko": "수비 · 주자억제 · 디테일",
        "tool_short": "주자억제·수비",
        "usage_2026": "도루시도율 0.79% / 보크 0",
        "velo_mph": "템포 20.9초",
        "present_grade": 55,
        "future_grade": 55,
        "raw_velo_grade": 55,
        "key_mlb_pct": round(p_rg, 1),
        "evidence": f"주자 견제 기여 +0.30점(78%ile), 253회 견제 상황 도루시도 단 2회(1실패), 보크 0·사구 0·폭투 2개 — CWS 포수 블로킹(-23) 완벽 보완"
    },
    {
        "tool_ko": "종합 기대 가치 (OFP)",
        "tool_short": "종합 (OFP)",
        "usage_2026": "78.1 IP (MLB 42.1 + AAA 36.0)",
        "velo_mph": "FIP 3.22 / xERA 3.81",
        "present_grade": 45,
        "future_grade": 50,
        "raw_velo_grade": 55,
        "key_mlb_pct": round(p_fip, 1),
        "evidence": f"현재 MLB 검증 멀티이닝 벌크·스윙맨(45, 42.1이닝 0.66 fWAR) → 2027 우타자 싱커·슬라이더 개조 시 4~5선발/핵심 벌크(50, 천장 55)"
    },
])
scouting_card.to_csv(f"{D01}/step4_wilber_dotel_20_80_scouting_card.csv", index=False)
print("=== SAVED step4_wilber_dotel_20_80_scouting_card.csv ===")
print(scouting_card[["tool_ko", "present_grade", "future_grade", "key_mlb_pct"]].to_string(index=False))

# 3. Quantitative Pitch-Mix Remodel Simulation (2026 Current vs 2027 CWS Lab Remodel)
# Observed MLB xwOBA / AAA-anchored xwOBA per pitch:
# FF: .295 MLB xwOBA (vs LHB ~.225, vs RHB ~.380 due to plane alignment)
# SI: 97.1 mph, 102.6 Stuff+, MLB RHP 97+ mph SI vs RHB benchmark xwOBA ~.285 & GB% ~58%
# FC: 92.5 mph, +1.7 RV/100, 31.2% Whiff%, .329 AAA xwOBA / .350 MLB wOBA (bridge)
# SL: 88.0 mph, 111.5 Stuff+, .197 MLB xwOBA (.262 AAA xwOBA), elite vs RHB
# FS: 87.4 mph, .246 AAA xwOBA, 34.8% AAA Whiff%, elite vs LHB
# CH: 92.3 mph, 84.2 Stuff+ -> SCRAP (0%)
cur_mix = {"FF": 0.453, "FC": 0.245, "SL": 0.214, "FS": 0.054, "SI": 0.018, "CH": 0.016}
new_lhb = {"FF": 0.400, "FC": 0.260, "FS": 0.200, "SL": 0.120, "SI": 0.020, "CH": 0.000}
new_rhb = {"SI": 0.250, "SL": 0.300, "FC": 0.230, "FF": 0.200, "FS": 0.020, "CH": 0.000}
# Weighted overall 2027 mix (assuming 52% LHB / 48% RHB faced):
new_all = {k: round(0.52 * new_lhb.get(k, 0) + 0.48 * new_rhb.get(k, 0), 3) for k in ["FF", "FC", "SL", "SI", "FS", "CH"]}
print("\n=== 2027 PRESCRIBED PITCH MIX ===")
print("2026 MLB Current :", cur_mix)
print("2027 vs LHB Plan :", new_lhb)
print("2027 vs RHB Plan :", new_rhb)
print("2027 Overall Plan:", new_all)

# ==============================================================================
# CHART 1: [3 -> 1 Final Target Selection Matrix] + [Wilber Dotel 20-80 Card]
# ==============================================================================
fig = plt.figure(figsize=(17.2, 8.6), dpi=220)
fig.patch.set_facecolor("#FAFAFC")
gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.18], wspace=0.28, left=0.145, right=0.972, top=0.83, bottom=0.105)

# Suptitle Banner
fig.text(0.035, 0.945, "[최종 1인 타겟 확정 & 20–80 스카우팅 카드] Wilber Dotel (PIT · RHP · 만 24세 · #696062)",
         fontsize=16.5, fontweight="bold", color="#111827")
fig.text(0.035, 0.905, "Step 3 압축 3인(White · Cruz · Dotel) 중 CWS 마운드 구조 적합성·빅리그 실전 검증·로스터 옵션 안정성 종합 1위 최종 결론",
         fontsize=10.8, color="#4B5563")

# --- Left Panel: 3 -> 1 Elimination & CWS Fit Scorecard ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor("#FFFFFF")
for sp in ax1.spines.values():
    sp.set_edgecolor("#E5E7EB")

axes_labels = [
    "MLB 실전 검증 바닥\n(빅리그 IP · FIP · xERA)",
    "CWS 선발·벌크 이닝 해갈\n(멀티이닝 소화력)",
    "Rate Field · 내야(+12 OAA)\n땅볼 · 피홈런 억제 시너지",
    "포수 블로킹(-23 BAA) 보호\n(제구 · 주자억제 · 폭투억제)",
    "26인 로스터 안전장치\n(잔여 마이너 옵션 · 6년 보류)",
    "순수 물리 구위 · 개조 천장\n(구속 · Stuff+ · SSW)"
]
scores_dotel = np.array([88, 84, 91, 85, 95, 84])
scores_white = np.array([30, 92, 38, 74, 42, 79])
scores_cruz  = np.array([56, 35, 50, 40, 95, 95])

y_pos = np.arange(len(axes_labels))[::-1]
bar_h = 0.24

ax1.barh(y_pos + bar_h, scores_dotel, height=bar_h, color="#991B1B", label=f"Wilber Dotel (평균 {scores_dotel.mean():.1f}점 · 최종 1인)", zorder=3)
ax1.barh(y_pos,         scores_white, height=bar_h, color="#9CA3AF", label=f"Brandon White (평균 {scores_white.mean():.1f}점 · 룰5/피홈런 리스크)", zorder=3)
ax1.barh(y_pos - bar_h, scores_cruz,  height=bar_h, color="#D1D5DB", label=f"Yovanny Cruz (평균 {scores_cruz.mean():.1f}점 · 단일이닝/볼넷 한계)", zorder=3)

for i, (sd, sw, sc) in enumerate(zip(scores_dotel, scores_white, scores_cruz)):
    yi = y_pos[i]
    ax1.text(sd + 1.3, yi + bar_h, f"{sd}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#991B1B")
    ax1.text(sw + 1.3, yi,         f"{sw}", va="center", ha="left", fontsize=8.0, color="#4B5563")
    ax1.text(sc + 1.3, yi - bar_h, f"{sc}", va="center", ha="left", fontsize=8.0, color="#6B7280")

ax1.axvline(50, color="#9CA3AF", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
ax1.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(axes_labels, fontsize=9.0, fontweight="bold", color="#1F2937")
ax1.set_xlim(0, 108)
ax1.set_ylim(-1.25, 5.60)
ax1.set_xlabel("구단 의사결정 적합도 지수 (0–100 스케일)", fontsize=9.5, fontweight="bold", color="#374151")
ax1.set_title("① Step 3 최종 3인 → 단일 영입 타겟(1인) 압축 평가", fontsize=12.0, fontweight="bold", color="#111827", pad=12, loc="left")
ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", fontsize=8.1, ncol=1)

# --- Right Panel: Official 20-80 Scouting Scale Dumbbell / Bar Card ---
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor("#FFFFFF")
for sp in ax2.spines.values():
    sp.set_edgecolor("#E5E7EB")

tools = scouting_card["tool_ko"].tolist()[::-1]
pres = scouting_card["present_grade"].values[::-1]
fut  = scouting_card["future_grade"].values[::-1]
pcts = scouting_card["key_mlb_pct"].values[::-1]
y2 = np.arange(len(tools))

band_defs = [
    (20, 40, "#F3F4F6"),
    (40, 50, "#F9FAFB"),
    (50, 60, "#FEF2F2"),
    (60, 70, "#FEE2E2"),
    (70, 80, "#FECACA"),
]
for x0, x1, col in band_defs:
    ax2.axvspan(x0, x1, color=col, alpha=0.55, zorder=0)

ax2.axvline(50, color="#374151", linestyle="--", linewidth=1.2, zorder=2)
ax2.text(50.4, 7.42, "MLB 평균 (50)", fontsize=8.4, fontweight="bold", color="#374151", va="center")

for i in range(len(tools)):
    is_ofp = ("OFP" in tools[i])
    lw = 4.2 if is_ofp else 3.2
    c_line = "#111827" if is_ofp else "#DC2626"
    if fut[i] > pres[i]:
        ax2.plot([pres[i], fut[i]], [y2[i], y2[i]], color=c_line, linewidth=lw, alpha=0.85, zorder=3)
    ax2.scatter(pres[i], y2[i], s=135 if is_ofp else 115, color="#FFFFFF", edgecolor="#1F2937", linewidth=2.2, zorder=4)
    ax2.scatter(fut[i], y2[i], s=155 if is_ofp else 135, color="#991B1B" if not is_ofp else "#111827", edgecolor="#FFFFFF", linewidth=1.2, zorder=5)

    if fut[i] > pres[i]:
        ax2.text(pres[i] - 1.2, y2[i], f"{pres[i]}", va="center", ha="right", fontsize=9.3, fontweight="bold", color="#374151")
        extra = " (천장 55)" if is_ofp else (" [구속 70]" if "포심" in tools[i] else "")
        ax2.text(fut[i] + 1.2, y2[i], f"{fut[i]}{extra}  ({pcts[i]:.0f}%ile)", va="center", ha="left", fontsize=9.1, fontweight="bold", color="#991B1B" if not is_ofp else "#111827")
    else:
        ax2.text(fut[i] + 1.2, y2[i], f"{pres[i]} / {fut[i]}  ({pcts[i]:.0f}%ile)", va="center", ha="left", fontsize=9.1, fontweight="bold", color="#374151")

# Clean legend proxies in top-left open space of ax2 (x=21..46, y=5.8..7.5 is completely empty!)
leg_handles = [
    plt.Line2D([0], [0], marker="o", color="w", label="현재 등급 (Present · 2026 실측)", markerfacecolor="#FFFFFF", markeredgecolor="#1F2937", markeredgewidth=2.2, markersize=9.5),
    plt.Line2D([0], [0], marker="o", color="w", label="2027 기대 등급 (Future · 개조 후)", markerfacecolor="#991B1B", markeredgecolor="#FFFFFF", markeredgewidth=1.0, markersize=10.5),
]
ax2.legend(handles=leg_handles, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", fontsize=8.5)

ax2.text(21.2, -0.78, "※ 체인지업(CH, 1.6% 구사 · Stuff+ 84.2) = 30등급 판정 → 스플리터(FS)와 역할 중복으로 2027 즉시 폐기(Scrap)",
         fontsize=8.1, color="#7F1D1D", style="italic")

ax2.set_yticks(y2)
ax2.set_yticklabels(tools, fontsize=9.5, fontweight="bold", color="#111827")
ax2.set_xlim(20, 82)
ax2.set_ylim(-1.08, 7.75)
ax2.set_xticks([20, 30, 40, 45, 50, 55, 60, 65, 70, 80])
ax2.grid(axis="x", linestyle=":", alpha=0.45, zorder=1)
ax2.set_xlabel("MLB 20–80 스카우팅 스케일 (50 = 빅리그 평균, ±10 = ±1 표준편차)", fontsize=9.5, fontweight="bold", color="#374151")
ax2.set_title("② Wilber Dotel 20–80 스카우팅 스케일 (Present vs Future)", fontsize=12.0, fontweight="bold", color="#111827", pad=12, loc="left")

fig.text(0.035, 0.022, "출처: Baseball Savant · FanGraphs Stuff+/Pitching+ · MiLB Statcast (2026 실측 백분위 기반 산출, 공개 데이터 잠정치 — 현장 영상·메디컬 검증 필수)",
         fontsize=8.5, color="#6B7280")

p1_art = f"{ART}/cws_final1_chart1_funnel_to_one_and_20_80_card.png"
p1_d01 = f"{D01}/cws_final1_chart1_funnel_to_one_and_20_80_card.png"
fig.savefig(p1_art, dpi=220)
fig.savefig(p1_d01, dpi=220)
plt.close(fig)
print("Saved Chart 1:", p1_art)

# ==============================================================================
# CHART 2: [6-Pitch Movement & SSW Map] + [Reverse-Platoon & 2027 Pitch-Mix Remodel]
# ==============================================================================
fig = plt.figure(figsize=(17.2, 8.6), dpi=220)
fig.patch.set_facecolor("#FAFAFC")
gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.14], wspace=0.30, left=0.055, right=0.955, top=0.83, bottom=0.135)

fig.text(0.045, 0.945, "[구종 물리학 해부 & 피칭랩 개조 처방] 솔기 이동 각성(SSW) 터널링과 우타자 역스플릿 솔루션",
         fontsize=16.5, fontweight="bold", color="#111827")
fig.text(0.045, 0.905, "좌타자 상대 .501 OPS 극강 우완이 우타자에게 .875 OPS를 허용한 원인을 ‘97.1mph 미개봉 싱커 + 111.5 Stuff+ 슬라이더’로 해결",
         fontsize=10.8, color="#4B5563")

ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor("#FFFFFF")
for sp in ax1.spines.values():
    sp.set_edgecolor("#E5E7EB")

pitches_plot = [
    # code, name_ko, hb_pitcher_pov_in, ivb_in, usage_pct, velo, color, annotation, text_xy
    ("FF", "포심 (FF)",    +8.9, 16.1, 45.3, 98.3, "#DC2626", "포심 (FF) 98.3mph · 45.3%\niVB 16.1\" · Stuff+ 104.4\nxwOBA .295 (+0.7 RV/100)", (-5.5, 17.6)),
    ("SI", "싱커 (SI)",   +13.6, 14.7,  4.5, 97.1, "#EA580C", "미개봉 싱커 (SI) 97.1mph · 1.8%\n런 13.6\" · SSW -30분 · Stuff+ 102.6\n[2027 우타자 주력 땅볼 승격!]", (0.8, 11.4)),
    ("FC", "커터 (FC)",    -1.7,  8.3, 24.5, 92.5, "#2563EB", "브릿지 커터 (FC) 92.5mph · 24.5%\nSSW +45분(-21.4°) · Loc+ 108.9\nWhiff% 31.2% · +1.7 RV/100", (-17.5, 11.2)),
    ("SL", "슬라이더 (SL)", -5.4,  1.0, 21.4, 88.0, "#7C3AED", "SSW 슬라이더 (SL) 88.0mph · 21.4%\nSSW +1시간15분(-43.1°) · Stuff+ 111.5\nxwOBA .197 · K% 31.0%", (-17.5, -5.2)),
    ("FS", "스플리터 (FS)",+13.6,  4.6,  6.5, 87.4, "#059669", "스플리터 (FS) 87.4mph · 5.4%\n1,250rpm · 페이드 13.6\" (SSW -30분)\nAAA Whiff% 34.8% · xwOBA .246", (0.8, -5.2)),
    ("CH", "체인지업 (CH)",+14.8,  7.0,  3.5, 92.3, "#9CA3AF", "체인지업 (CH) 92.3mph · 1.6%\nStuff+ 84.2 → [2027 즉시 폐기]", (1.2, 6.2)),
]

ax1.axhline(0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)
ax1.axvline(0, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)
ax1.grid(True, linestyle=":", alpha=0.45, zorder=0)

for code, nko, hb, ivb, u, v, col, ann, (tx, ty) in pitches_plot:
    sz = max(u * 26, 120)
    edge = "#111827" if code != "CH" else "#6B7280"
    ls = "-" if code != "CH" else "--"
    ax1.scatter(hb, ivb, s=sz, color=col, alpha=0.82 if code != "CH" else 0.45, edgecolors=edge, linewidths=1.8, zorder=4)
    ax1.annotate(
        ann, xy=(hb, ivb), xytext=(tx, ty),
        fontsize=8.0, fontweight="bold" if code in ["FF", "SL", "SI", "FC"] else "normal",
        color="#111827" if code != "CH" else "#6B7280",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor=col, alpha=0.95, linestyle=ls),
        arrowprops=dict(arrowstyle="->", color=col, lw=1.2, connectionstyle="arc3,rad=0.06"),
        zorder=5
    )

ax1.text(-17.8, 21.6, "← 글러브 사이드 (커터·슬라이더 횡변화)", fontsize=8.6, fontweight="bold", color="#4B5563")
ax1.text(18.2, 21.6, "암 사이드 (포심·싱커·스플리터 런) →", fontsize=8.6, fontweight="bold", color="#4B5563", ha="right")
ax1.set_xlim(-18.5, 19.0)
ax1.set_ylim(-6.8, 23.2)
ax1.set_xlabel("수평 무브먼트 (Horizontal Break, 인치 · 투수 시점 RHP)", fontsize=9.5, fontweight="bold", color="#374151")
ax1.set_ylabel("유도 수직 무브먼트 (Induced Vertical Break, 인치)", fontsize=9.5, fontweight="bold", color="#374151")
ax1.set_title("① 2026 MLB 6구종 무브먼트 프로파일 & SSW 각성 효과", fontsize=12.0, fontweight="bold", color="#111827", pad=12, loc="left")

# --- Right Panel: Top Sub-box = Reverse Platoon Split, Bottom = 2026 vs 2027 Pitch Mix Stacked Bars ---
gs_right = gs[0, 1].subgridspec(2, 1, height_ratios=[0.95, 1.05], hspace=0.36)

ax2a = fig.add_subplot(gs_right[0, 0])
ax2a.set_facecolor("#FFFFFF")
for sp in ax2a.spines.values():
    sp.set_edgecolor("#E5E7EB")

cats = ["vs 좌타자 (LHB · 24.1 IP)\n[이미 빅리그 엘리트 수준]", "vs 우타자 (RHB · 17.2 IP)\n[포심 편중으로 인한 병목]", "득점권 (RISP · 11.2 IP)\n[위기 관리 땅볼 유도력]"]
ops_vals = [0.501, 0.875, 0.742]
k_vals   = [29.6, 14.3, 23.1]
hr9_vals = [0.00, 1.53, 0.77]

x_c = np.arange(len(cats))
w = 0.34
b1 = ax2a.bar(x_c - w/2, ops_vals, width=w, color=["#059669", "#DC2626", "#2563EB"], alpha=0.88)
ax2a_t = ax2a.twinx()
b2 = ax2a_t.bar(x_c + w/2, k_vals, width=w, color=["#10B981", "#FCA5A5", "#93C5FD"], alpha=0.75, edgecolor="#374151", linewidth=0.8)

for i, (ov, kv, hv) in enumerate(zip(ops_vals, k_vals, hr9_vals)):
    ax2a.text(x_c[i] - w/2, ov + 0.03, f".{int(round(ov*1000)):03d} OPS\n(HR/9 {hv:.2f})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111827")
    ax2a_t.text(x_c[i] + w/2, kv + 1.2, f"K% {kv:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1F2937")

ax2a.axhline(0.715, color="#6B7280", linestyle="--", linewidth=1.0)
ax2a.text(-0.44, 0.735, "MLB 평균 OPS (.715)", fontsize=7.9, fontweight="bold", color="#4B5563", ha="left")
ax2a.set_ylim(0, 1.14)
ax2a_t.set_ylim(0, 41)
ax2a.set_xticks(x_c)
ax2a.set_xticklabels(cats, fontsize=8.7, fontweight="bold", color="#1F2937")
ax2a.set_ylabel("피OPS", fontsize=9.0, fontweight="bold", color="#374151")
ax2a_t.set_ylabel("탈삼진율 K% (%)", fontsize=9.0, fontweight="bold", color="#374151")
ax2a.set_title("②-A 2026 MLB 플래툰 역스플릿 진단: 좌타 킬러(.501 OPS) vs 우타 포심 노출(.875 OPS)", fontsize=10.8, fontweight="bold", color="#111827", pad=8, loc="left")

# Bottom Sub-box: Stacked Horizontal Bar of Pitch Mix Remodel
ax2b = fig.add_subplot(gs_right[1, 0])
ax2b.set_facecolor("#FFFFFF")
for sp in ax2b.spines.values():
    sp.set_edgecolor("#E5E7EB")

mix_rows = [
    ("2027 CWS 처방\n(vs 우타자 RHB)", {"FF": 20.0, "SI": 25.0, "FC": 23.0, "SL": 30.0, "FS": 2.0,  "CH": 0.0}),
    ("2027 CWS 처방\n(vs 좌타자 LHB)", {"FF": 40.0, "SI": 2.0,  "FC": 26.0, "SL": 12.0, "FS": 20.0, "CH": 0.0}),
    ("2026 PIT 실측\n(전체 MLB 706구)", {"FF": 45.3, "SI": 1.8,  "FC": 24.5, "SL": 21.4, "FS": 5.4,  "CH": 1.6}),
]
p_order = [
    ("FF", "포심(FF)", "#DC2626"),
    ("SI", "싱커(SI)", "#EA580C"),
    ("FC", "커터(FC)", "#2563EB"),
    ("SL", "슬라이더(SL)", "#7C3AED"),
    ("FS", "스플리터(FS)", "#059669"),
    ("CH", "체인지업(폐기)", "#9CA3AF"),
]

ym = np.arange(len(mix_rows))
lefts = np.zeros(len(mix_rows))
for code, lbl, col in p_order:
    vals = np.array([r[1][code] for r in mix_rows])
    ax2b.barh(ym, vals, left=lefts, height=0.56, color=col, edgecolor="#FFFFFF", linewidth=1.2, label=lbl)
    for idx, v in enumerate(vals):
        if v >= 7.0:
            ax2b.text(lefts[idx] + v/2.0, ym[idx], f"{code}\n{v:.0f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF")
    lefts += vals

ax2b.set_yticks(ym)
ax2b.set_yticklabels([r[0] for r in mix_rows], fontsize=8.8, fontweight="bold", color="#1F2937")
ax2b.set_xlim(0, 100)
ax2b.set_xlabel("구종 구사 비중 (%)", fontsize=9.2, fontweight="bold", color="#374151")
ax2b.set_title("②-B 2027 CWS 피칭랩(Brian Bannister) 맞춤형 볼배합 재설계안", fontsize=10.8, fontweight="bold", color="#111827", pad=8, loc="left")
ax2b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=6, frameon=False, fontsize=8.3)

fig.text(0.045, 0.016, "핵심 처방: ① 체인지업(CH) 완전 폐기  ② 우타자 상대 포심(FF) 45%→20% 축소 후 97.1mph 싱커(25%)+SSW 슬라이더(30%) 전면 배치 → CWS +12 OAA 내야 땅볼 극대화  ③ 좌타자 상대 하이 포심+스플리터(20%) 팔각도 터널링 고정",
         fontsize=8.2, color="#7F1D1D", fontweight="bold")

p2_art = f"{ART}/cws_final1_chart2_dotel_arsenal_ssw_and_remodel.png"
p2_d01 = f"{D01}/cws_final1_chart2_dotel_arsenal_ssw_and_remodel.png"
fig.savefig(p2_art, dpi=220)
fig.savefig(p2_d01, dpi=220)
plt.close(fig)
print("Saved Chart 2:", p2_art)
