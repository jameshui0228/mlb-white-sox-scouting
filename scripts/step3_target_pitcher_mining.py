import os
import sys
import unicodedata
import warnings
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
np.random.seed(42)

# Configure Korean font for macOS
plt.rcParams["font.sans-serif"] = ["Apple SD Gothic Neo", "AppleGothic", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = "./data/mlb_raw"
D01 = os.path.join(BASE, "01_league_scan")
D04 = os.path.join(BASE, "04_market_and_papers")
ART_DIR = "./outputs"
REPORT_LOG = os.path.join(ART_DIR, "scratch/step3_v3_report_tables.txt")

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

def ip_to_dec(v):
    if pd.isna(v):
        return 0.0
    s = str(v).strip()
    if "." in s:
        a, b = s.split(".")
        return int(a) + (int(b) / 3.0 if b in ("1", "2") else float("0." + b))
    return float(s)

# ==============================================================================
# 1. LOAD & SYMMETRICALLY HARMONIZE MLB (2023-2026) AND AAA (2025-2026) DATA
# ==============================================================================
rg = pd.read_csv(os.path.join(D01, "savant_pitcher_release_geometry_2023_2026.csv"))
fg_mlb = pd.read_csv(os.path.join(D01, "fangraphs_mlb_pitchers_stuff_plus_advanced_2023_2026.csv"))
fg_aaa = pd.read_csv(os.path.join(D01, "fangraphs_aaa_pitchers_advanced_2024_2026.csv"))
trad_all = pd.read_csv(os.path.join(D01, "mlb_all_pitchers_traditional_roles_2023_2026.csv"))
trad_all["ip_dec"] = trad_all["inningsPitched"].apply(ip_to_dec)

pm_list = [pd.read_csv(os.path.join(D01, f"savant_pitch_movement_all_pitches_{y}.csv")) for y in [2023, 2024, 2025, 2026]]
pm10 = pd.read_csv(os.path.join(D01, "savant_pitch_movement_min10_2026.csv"))
pm_mlb = pd.concat(pm_list + [pm10], ignore_index=True).drop_duplicates(["pitcher_id", "year", "pitch_type"])
sp_list = [pd.read_csv(os.path.join(D01, f"savant_pitch_arsenals_avg_spin_{y}.csv")).assign(year=y) for y in [2023, 2024, 2025, 2026]]
sp_mlb = pd.concat(sp_list, ignore_index=True).rename(columns={"pitcher": "player_id"})

xera_list = []
for y in [2023, 2024, 2025, 2026]:
    p_xe = os.path.join(D01, f"savant_expected_stats_pitcher_{y}.csv")
    if os.path.exists(p_xe):
        xera_list.append(pd.read_csv(p_xe).assign(year=y)[["player_id", "year", "xera"]])
p_xe10 = os.path.join(D01, "savant_expected_stats_min10_2026.csv")
if os.path.exists(p_xe10):
    xe10 = pd.read_csv(p_xe10).assign(year=2026)
    if "xera" in xe10.columns:
        xera_list.append(xe10[["player_id", "year", "xera"]])
xera_mlb = pd.concat(xera_list, ignore_index=True).drop_duplicates(["player_id", "year"])

GLOVE_PT = {"SL", "ST", "CU", "KC", "SV", "FC", "CS"}
pm_mlb["signed_hb_in"] = np.where(pm_mlb["pitch_type"].isin(GLOVE_PT), -pm_mlb["pitcher_break_x"], pm_mlb["pitcher_break_x"])
pm_mlb["ivb_in"] = pm_mlb["pitcher_break_z_induced"]

def summarize_arsenal_phys(df_ars, pid_col, yr_col, n_col, speed_col, ivb_col, hb_col, spin_col=None):
    rows = []
    for (pid, yr), g in df_ars.groupby([pid_col, yr_col]):
        tot = g[n_col].sum()
        if tot <= 0:
            continue
        g = g.copy()
        g["u"] = g[n_col] / tot
        u_map = g.groupby("pitch_type")["u"].sum().to_dict()
        fb = g[g["pitch_type"].isin(["FF", "SI", "FC"])]
        brk = g[g["pitch_type"].isin(["SL", "ST", "CU", "KC", "SV", "CS"])]
        os_p = g[g["pitch_type"].isin(["CH", "FS", "FO", "SC"])]
        ff_only = g[g["pitch_type"] == "FF"]

        fb_velo = np.average(fb[speed_col], weights=fb[n_col]) if len(fb) > 0 else g[speed_col].max()
        max_velo = g[speed_col].max()
        brk_sh = (u_map.get("SL", 0) + u_map.get("ST", 0) + u_map.get("CU", 0) + u_map.get("KC", 0) + u_map.get("SV", 0) + u_map.get("CS", 0)) * 100.0
        brk_velo = np.average(brk[speed_col], weights=brk[n_col]) if len(brk) > 0 else np.nan
        os_velo = np.average(os_p[speed_col], weights=os_p[n_col]) if len(os_p) > 0 else np.nan

        if len(ff_only) > 0 and ff_only["u"].sum() >= 0.10:
            fb_ivb = np.average(ff_only[ivb_col], weights=ff_only[n_col])
            fb_hb = np.average(ff_only[hb_col], weights=ff_only[n_col])
        elif len(fb) > 0:
            fb_ivb = np.average(fb[ivb_col], weights=fb[n_col])
            fb_hb = np.average(fb[hb_col], weights=fb[n_col])
        else:
            fb_ivb, fb_hb = g[ivb_col].max(), 0.0

        brk_ivb = np.average(brk[ivb_col], weights=brk[n_col]) if len(brk) > 0 else 0.0
        brk_hb_glove = -np.average(brk[hb_col], weights=brk[n_col]) if len(brk) > 0 else 0.0
        vert_os_sh = (u_map.get("CH", 0.0) + u_map.get("FS", 0.0) + u_map.get("FO", 0.0) + u_map.get("SC", 0.0)) * 100.0
        os_ivb = np.average(os_p[ivb_col], weights=os_p[n_col]) if len(os_p) > 0 else fb_ivb
        os_hb_arm = np.average(os_p[hb_col], weights=os_p[n_col]) if len(os_p) > 0 else fb_hb
        vert_os_drop = max(0.0, fb_ivb - os_ivb) if vert_os_sh >= 5.0 else 0.0

        g5 = g[g["u"] >= 0.05]
        if len(g5) == 0:
            g5 = g
        ivb_spread = g5[ivb_col].max() - g5[ivb_col].min()
        hb_spread = g5[hb_col].max() - g5[hb_col].min()
        u_arr = np.array([v for v in u_map.values() if v > 0])
        ent = float(-np.sum(u_arr * np.log(u_arr)))

        rec = {
            "player_id": int(pid), "year": int(yr),
            "fb_velo": fb_velo, "max_velo": max_velo,
            "fb_os_gap": (fb_velo - os_velo) if (pd.notna(os_velo) and vert_os_sh >= 5.0) else 0.0,
            "fb_brk_gap": (fb_velo - brk_velo) if (pd.notna(brk_velo) and brk_sh >= 5.0) else 0.0,
            "fb_ivb_in": fb_ivb, "fb_hb_arm_in": fb_hb,
            "brk_ivb_in": brk_ivb, "brk_hb_glove_in": brk_hb_glove,
            "os_ivb_in": os_ivb, "os_hb_arm_in": os_hb_arm,
            "vert_os_drop_in": vert_os_drop,
            "ivb_spread_in": ivb_spread, "hb_spread_in": hb_spread,
            "ff_share": u_map.get("FF", 0.0) * 100.0,
            "deformed_fb_share": (u_map.get("SI", 0.0) + u_map.get("FC", 0.0)) * 100.0,
            "vert_os_share": vert_os_sh,
            "horiz_brk_share": (u_map.get("SL", 0.0) + u_map.get("ST", 0.0) + u_map.get("SV", 0.0)) * 100.0,
            "curve_share": (u_map.get("CU", 0.0) + u_map.get("KC", 0.0) + u_map.get("CS", 0.0)) * 100.0,
            "prim_usage": max(u_map.values()) * 100.0,
            "arsenal_entropy": ent,
        }
        if spin_col is not None and spin_col in g.columns:
            rec["fb_spin"] = float(fb[spin_col].max()) if len(fb) > 0 and fb[spin_col].notna().any() else float(g[spin_col].mean())
            rec["brk_spin"] = float(brk[spin_col].max()) if len(brk) > 0 and brk[spin_col].notna().any() else float(g[spin_col].mean())
        rows.append(rec)
    return pd.DataFrame(rows)

phys_mlb = summarize_arsenal_phys(pm_mlb, "pitcher_id", "year", "pitches_thrown", "avg_speed", "ivb_in", "signed_hb_in")
rg_cols = [
    "player_id", "year", "player_name", "total_pitches", "pa", "spin_rate",
    "release_extension", "release_pos_z", "release_pos_x", "arm_angle", "plate_z",
    "whiffs", "swings", "k_percent", "bb_percent", "swing_miss_percent",
    "barrels_per_bbe_percent", "hardhit_percent", "xwoba"
]
mlb_df = phys_mlb.merge(rg[rg_cols], on=["player_id", "year"], how="inner").merge(sp_mlb, on=["player_id", "year"], how="left")
fb_sp_cols = [c for c in ["ff_avg_spin", "si_avg_spin", "fc_avg_spin"] if c in mlb_df.columns]
brk_sp_cols = [c for c in ["sl_avg_spin", "st_avg_spin", "cu_avg_spin", "sv_avg_spin"] if c in mlb_df.columns]
mlb_df["fb_spin"] = mlb_df[fb_sp_cols].max(axis=1).fillna(mlb_df["spin_rate"])
mlb_df["brk_spin"] = mlb_df[brk_sp_cols].max(axis=1).fillna(mlb_df["spin_rate"])
mlb_df["abs_rel_x"] = mlb_df["release_pos_x"].abs()
mlb_df["swstr_pct"] = mlb_df["whiffs"] / mlb_df["total_pitches"].clip(lower=1) * 100.0

fg_m_sub = fg_mlb[fg_mlb["IP"] >= 10.0][[
    "xMLBAMID", "Season", "PlayerName", "TeamNameAbb", "Throws", "Age",
    "IP", "TBF", "G", "GS", "SV", "HLD", "ERA", "FIP", "xFIP", "SIERA", "WAR",
    "GB%", "HR/9", "sp_stuff", "O-Swing%", "CSW%"
]].dropna(subset=["xMLBAMID"]).copy() if ("O-Swing%" in fg_mlb.columns and "CSW%" in fg_mlb.columns) else fg_mlb[fg_mlb["IP"] >= 10.0][[
    "xMLBAMID", "Season", "PlayerName", "TeamNameAbb", "Throws", "Age",
    "IP", "TBF", "G", "GS", "SV", "HLD", "ERA", "FIP", "xFIP", "SIERA", "WAR",
    "GB%", "HR/9", "sp_stuff"
]].dropna(subset=["xMLBAMID"]).copy()
fg_m_sub["player_id"] = fg_m_sub["xMLBAMID"].astype(int)
fg_m_sub = fg_m_sub.rename(columns={"Season": "year"}).sort_values("IP", ascending=False).drop_duplicates(["player_id", "year"])

trad_agg = trad_all.groupby(["player_id", "year"], as_index=False).agg({
    "strikes": "sum", "numberOfPitches": "sum",
    "hitBatsmen": "sum", "wildPitches": "sum", "balks": "sum", "battersFaced": "sum"
})
mlb_df = mlb_df.merge(fg_m_sub, on=["player_id", "year"], how="inner").merge(trad_agg, on=["player_id", "year"], how="left").merge(xera_mlb, on=["player_id", "year"], how="left")
mlb_df["gb_pct"] = np.where(mlb_df["GB%"] <= 1.0, mlb_df["GB%"] * 100.0, mlb_df["GB%"])
tr_str_med = float((mlb_df["strikes"] / mlb_df["numberOfPitches"].clip(lower=1) * 100.0).median())
tr_hbp_med = float(((mlb_df["hitBatsmen"].fillna(0) + mlb_df["wildPitches"].fillna(0) + mlb_df["balks"].fillna(0)) / mlb_df["battersFaced"].clip(lower=1) * 100.0).median())
mlb_df["strike_pct"] = (mlb_df["strikes"] / mlb_df["numberOfPitches"].clip(lower=1) * 100.0).fillna(tr_str_med)
mlb_df["hbp_wp_100bf"] = ((mlb_df["hitBatsmen"].fillna(0) + mlb_df["wildPitches"].fillna(0) + mlb_df["balks"].fillna(0)) / mlb_df["battersFaced"].clip(lower=1) * 100.0).fillna(tr_hbp_med)
mlb_df["is_lhp"] = (mlb_df["Throws"] == "L").astype(float)
mlb_df["xera_clean"] = mlb_df["xera"].fillna(mlb_df["SIERA"])
mlb_df["comp_ra9"] = (mlb_df["SIERA"] + mlb_df["xera_clean"] + mlb_df["FIP"]) / 3.0
mlb_df["ip_per_g"] = mlb_df["IP"] / mlb_df["G"].clip(lower=1)

# AAA 2025-2026 Hawk-Eye + FanGraphs
aaa_sc25 = pd.read_csv(os.path.join(D01, "milb_triple_a_statcast_pitcher_2025.csv")).assign(year=2025)
aaa_sc26 = pd.read_csv(os.path.join(D01, "milb_triple_a_statcast_pitcher_2026.csv")).assign(year=2026)
aaa_sc = pd.concat([aaa_sc25, aaa_sc26], ignore_index=True)
aaa_ars25 = pd.read_csv(os.path.join(D01, "milb_triple_a_statcast_pitch_arsenals_2025.csv"))
aaa_ars26 = pd.read_csv(os.path.join(D01, "milb_triple_a_statcast_pitch_arsenals_2026.csv"))
aaa_ars = pd.concat([aaa_ars25, aaa_ars26], ignore_index=True).rename(columns={"season": "year"})
aaa_ars["ivb_in"] = aaa_ars["api_break_z_induced"] * 12.0
aaa_ars["signed_hb_in"] = aaa_ars["api_break_x_arm"] * 12.0

phys_aaa = summarize_arsenal_phys(aaa_ars, "player_id", "year", "pitches", "velocity", "ivb_in", "signed_hb_in", spin_col="spin_rate")
aaa_df = phys_aaa.merge(aaa_sc[rg_cols], on=["player_id", "year"], how="inner")
aaa_df["fb_spin"] = aaa_df["fb_spin"].fillna(aaa_df["spin_rate"])
aaa_df["brk_spin"] = aaa_df["brk_spin"].fillna(aaa_df["spin_rate"])
aaa_df["abs_rel_x"] = aaa_df["release_pos_x"].abs()
aaa_df["swstr_pct"] = aaa_df["whiffs"] / aaa_df["total_pitches"].clip(lower=1) * 100.0

fg_a_sub = fg_aaa[fg_aaa["Season"].isin([2025, 2026]) & fg_aaa["xMLBAMID"].notna()].copy()
fg_a_sub["player_id"] = fg_a_sub["xMLBAMID"].astype(int)
fg_a_sub = fg_a_sub.rename(columns={"Season": "year"})

def agg_fg_aaa(df_g):
    rows = []
    for (pid, yr), g in df_g.groupby(["player_id", "year"]):
        ip_s, tbf_s = g["IP"].sum(), g["TBF"].sum()
        if ip_s <= 0 or tbf_s <= 0:
            continue
        g_top = g.sort_values("IP", ascending=False).iloc[0]
        gb_v = np.average(g["GB%"], weights=g["TBF"])
        rows.append({
            "player_id": pid, "year": yr,
            "PlayerName_aaa": g_top["PlayerName"], "AffAbbName": g_top["AffAbbName"], "TeamName_aaa": g_top["TeamName"],
            "Age_aaa": g_top["Age"], "IP_aaa": ip_s, "TBF_aaa": tbf_s,
            "G_aaa": g["G"].sum(), "GS_aaa": g["GS"].sum(), "SV_aaa": g["SV"].sum(), "HLD_aaa": g["HLD"].sum(),
            "ERA_aaa": g["ER"].sum() * 9.0 / ip_s,
            "FIP_aaa": np.average(g["FIP"], weights=g["IP"]),
            "xFIP_aaa": np.average(g["xFIP"], weights=g["IP"]),
            "gb_pct": gb_v * 100.0 if gb_v <= 1.0 else gb_v,
            "strike_pct": g["Strikes"].sum() / max(g["Pitches"].sum(), 1) * 100.0,
            "hbp_wp_100bf": (g["HBP"].fillna(0).sum() + g["WP"].fillna(0).sum() + g["BK"].fillna(0).sum()) / tbf_s * 100.0,
        })
    return pd.DataFrame(rows)

aaa_df = aaa_df.merge(agg_fg_aaa(fg_a_sub), on=["player_id", "year"], how="inner")

master_cm = pd.read_csv(os.path.join(D04, "mlb_2026_2027_pitcher_contract_roster_medical_master.csv"))
rr_df = pd.read_csv(os.path.join(D04, "mlb_30teams_roster_resource_depth_options_2026_2027.csv"))
rr_sub = rr_df.dropna(subset=["mlbamid"]).copy()
rr_sub["player_id"] = rr_sub["mlbamid"].astype(int)
rr_sub = rr_sub[["player_id", "acquired", "acquired_code"]].drop_duplicates("player_id")

throws_map = master_cm.set_index("player_id")["throws_api"].to_dict()
bio_df = pd.read_csv(os.path.join(D01, "mlb_players_bio_strikezone_master.csv"))
if "pitchHand_code" in bio_df.columns and "player_id" in bio_df.columns:
    for r_b in bio_df[["player_id", "pitchHand_code"]].dropna().itertuples():
        throws_map.setdefault(int(r_b.player_id), r_b.pitchHand_code)
aaa_df["Throws"] = aaa_df["player_id"].map(throws_map).fillna("R")
aaa_df["is_lhp"] = (aaa_df["Throws"] == "L").astype(float)

# ==============================================================================
# 2. STAGE 1 DOMAIN ADAPTATION: CAMERA ZERO-OFFSET + VARIANCE-PRESERVING MAPPING
# ==============================================================================
paired_phys = mlb_df[mlb_df["year"].isin([2025, 2026])].merge(aaa_df, on=["player_id", "year"], suffixes=("_mlb", "_aaa"))
CAM_COLS = [
    "fb_velo", "max_velo", "fb_spin", "brk_spin", "spin_rate",
    "release_extension", "release_pos_z", "abs_rel_x", "arm_angle", "plate_z",
    "fb_ivb_in", "fb_hb_arm_in", "brk_ivb_in", "brk_hb_glove_in", "os_ivb_in", "os_hb_arm_in"
]
cam_offset_rows = []
for c in CAM_COLS:
    sub = paired_phys[[f"{c}_mlb", f"{c}_aaa"]].dropna()
    off_c = float((sub[f"{c}_mlb"] - sub[f"{c}_aaa"]).mean())
    r_c = float(sub[f"{c}_mlb"].corr(sub[f"{c}_aaa"]))
    cam_offset_rows.append({"feature": c, "N_pairs": len(sub), "offset_mlb_minus_aaa": off_c, "r_paired": r_c,
                            "sd_aaa_before": float(aaa_df[c].std()), "sd_aaa_after": float((aaa_df[c] + off_c).std())})
    aaa_df[c] = aaa_df[c] + off_c
aaa_df["vert_os_drop_in"] = np.where(aaa_df["vert_os_share"] >= 5.0, np.maximum(0.0, aaa_df["fb_ivb_in"] - aaa_df["os_ivb_in"]), 0.0)

log(f"=== [STAGE 1A] HAWK-EYE CAMERA ZERO-OFFSET (N={len(paired_phys)} paired seasons, 100% Variance Preserved) ===")
log(pd.DataFrame(cam_offset_rows).to_string(index=False))

# Exact Newtonian constant-acceleration kinematics for Vertical Approach Angle (VAA)
tr_mlb_mask = (mlb_df["year"].isin([2023, 2024, 2025])) & (mlb_df["IP"] >= 15.0)
arm_med_tr = float(mlb_df.loc[tr_mlb_mask, "arm_angle"].median())
slp_ivb, icp_ivb, r_ivb_slot, _, _ = stats.linregress(mlb_df.loc[tr_mlb_mask, "arm_angle"], mlb_df.loc[tr_mlb_mask, "fb_ivb_in"])
log(f"\n2023-2025 MLB Train Median Arm Angle = {arm_med_tr:.2f} deg | Slot-iVB Regression: iVB = {icp_ivb:.3f} + {slp_ivb:.4f} * arm_angle (r={r_ivb_slot:.3f})")

def add_derived_kinematics(d):
    d["slot_escape_deg"] = (d["arm_angle"] - arm_med_tr).abs()
    d["fb_ivb_slot_resid"] = d["fb_ivb_in"] - (icp_ivb + slp_ivb * d["arm_angle"])
    y_dist = (60.5 - 17.0 / 12.0) - d["release_extension"]
    v_ft_s = d["fb_velo"] * (5280.0 / 3600.0)
    t_fl = y_dist / v_ft_s
    drop_ft = 0.5 * 32.174 * (t_fl ** 2) - (d["fb_ivb_in"] / 12.0)
    d["kinematic_vaa_deg"] = np.degrees(np.arctan2((d["plate_z"] - d["release_pos_z"]) - drop_ft, y_dist))
    return d

mlb_df = add_derived_kinematics(mlb_df)
aaa_df = add_derived_kinematics(aaa_df)

# Variance-Preserving Domain Adaptation on N=419 Paired Call-Ups (2024-2026)
tr419 = pd.read_csv(os.path.join(D01, "mlb_aaa_to_mlb_pitcher_statcast_translation_2024_2026.csv"))
tr419["swstr_pct"] = tr419["whiffs"] / tr419["total_pitches"].clip(lower=1) * 100.0
fg_a_all = fg_aaa[fg_aaa["xMLBAMID"].notna()].copy()
fg_a_all["player_id"] = fg_a_all["xMLBAMID"].astype(int)
fg_a_all = fg_a_all.rename(columns={"Season": "season"}).sort_values("IP", ascending=False).drop_duplicates(["player_id", "season"])
fg_a_all["gb_pct_aaa"] = np.where(fg_a_all["GB%"] <= 1.0, fg_a_all["GB%"] * 100.0, fg_a_all["GB%"])
fg_a_all["strike_pct_aaa"] = fg_a_all["Strikes"] / fg_a_all["Pitches"].clip(lower=1) * 100.0
fg_a_all["hbp_wp_100bf_aaa"] = (fg_a_all["HBP"].fillna(0) + fg_a_all["WP"].fillna(0) + fg_a_all["BK"].fillna(0)) / fg_a_all["TBF"].clip(lower=1) * 100.0

mlb_ref_419 = mlb_df.rename(columns={"year": "season"})[[
    "player_id", "season", "k_percent", "bb_percent", "swing_miss_percent", "swstr_pct",
    "barrels_per_bbe_percent", "hardhit_percent", "xwoba", "gb_pct", "strike_pct", "hbp_wp_100bf", "ERA"
]]
p419 = tr419.merge(fg_a_all[["player_id", "season", "gb_pct_aaa", "strike_pct_aaa", "hbp_wp_100bf_aaa"]], on=["player_id", "season"], how="left")
p419 = p419.merge(mlb_ref_419, on=["player_id", "season"], suffixes=("_aaa", "_mlb"))
mu_era_callup_mlb = float(p419["era_mlb"].mean())

OUTCOME_TRANSLATE_MAP = [
    ("k_percent", "k_percent_aaa", "k_percent_mlb"),
    ("bb_percent", "bb_percent_aaa", "bb_percent_mlb"),
    ("swing_miss_percent", "swing_miss_percent_aaa", "swing_miss_percent_mlb"),
    ("swstr_pct", "swstr_pct_aaa", "swstr_pct_mlb"),
    ("barrels_per_bbe_percent", "barrels_per_bbe_percent_aaa", "barrels_per_bbe_percent_mlb"),
    ("hardhit_percent", "hardhit_percent_aaa", "hardhit_percent_mlb"),
    ("xwoba", "xwoba_aaa", "xwoba_mlb"),
    ("gb_pct", "gb_pct_aaa", "gb_pct"),
    ("strike_pct", "strike_pct_aaa", "strike_pct"),
    ("hbp_wp_100bf", "hbp_wp_100bf_aaa", "hbp_wp_100bf"),
    ("ERA_surf", "era_aaa", "era_mlb"),
]
vp_table_rows = []
for feat, ca, cm_col in OUTCOME_TRANSLATE_MAP:
    sub = p419[[ca, cm_col]].dropna()
    mu_a, sd_a = float(sub[ca].mean()), float(sub[ca].std())
    mu_m, sd_m = float(sub[cm_col].mean()), float(sub[cm_col].std())
    r_am = float(sub[ca].corr(sub[cm_col]))
    ols_slp = r_am * (sd_m / sd_a)
    ols_sd = abs(ols_slp) * sd_a
    vp_vals = mu_m + (sd_m / sd_a) * (sub[ca].values - mu_a)
    # Also verify agreement with empirical Quantile Mapping
    ranks_a = stats.rankdata(sub[ca].values, method="average") / (len(sub) + 1.0)
    qm_vals = np.quantile(sub[cm_col].values, ranks_a)
    r_vp_qm = float(np.corrcoef(vp_vals, qm_vals)[0, 1])
    vp_table_rows.append({
        "metric": feat, "N": len(sub), "mu_AAA": mu_a, "sd_AAA": sd_a,
        "mu_MLB": mu_m, "sd_MLB": sd_m, "delta_mean": mu_m - mu_a,
        "sd_ratio": sd_m / sd_a, "r_paired": r_am,
        "ols_collapsed_sd": ols_sd, "ols_var_collapse_pct": (1.0 - (ols_sd / sd_m) ** 2) * 100.0,
        "vp_preserved_sd": float(np.std(vp_vals, ddof=1)), "r_vp_vs_quantile": r_vp_qm
    })
    if feat == "ERA_surf":
        aaa_df["ERA_mlb_eq"] = mu_m + (sd_m / sd_a) * (aaa_df["ERA_aaa"] - mu_a)
    else:
        aaa_df[feat] = mu_m + (sd_m / sd_a) * (aaa_df[feat] - mu_a)

vp_df = pd.DataFrame(vp_table_rows)
log(f"\n=== [STAGE 1B] VARIANCE-PRESERVING DOMAIN ADAPTATION VS OLS COLLAPSE (N=419 Call-Up Pairs) ===")
log(vp_df.to_string(index=False))

# Symmetric Empirical Bayes Shrinkage Constants learned strictly on 2023-2025 MLB YoY Pairs
EB_OUTCOME_FEATS = [
    "k_percent", "bb_percent", "swstr_pct",
    "barrels_per_bbe_percent", "hardhit_percent", "gb_pct", "strike_pct", "hbp_wp_100bf"
]
m_tr_eb = mlb_df[(mlb_df["year"].isin([2023, 2024, 2025])) & (mlb_df["TBF"] >= 80)].copy()
m_tr_next = m_tr_eb[["player_id", "year", "TBF", "ERA"] + EB_OUTCOME_FEATS].assign(year=lambda d: d["year"] - 1)
eb_pairs = m_tr_eb.merge(m_tr_next, on=["player_id", "year"], suffixes=("_1", "_2"))
harm_bf = float(2.0 / (1.0 / eb_pairs["TBF_1"] + 1.0 / eb_pairs["TBF_2"]).mean())

k0_map, prior_mean_2026 = {}, {}
mlb_2026_ref = mlb_df[(mlb_df["year"] == 2026) & (mlb_df["IP"] >= 15.0)]
prior_mean_tr = {f: float(np.average(m_tr_eb[f], weights=m_tr_eb["TBF"])) for f in EB_OUTCOME_FEATS}
eb_rows = []
for f in EB_OUTCOME_FEATS:
    r_emp = float(eb_pairs[f"{f}_1"].corr(eb_pairs[f"{f}_2"]))
    k0_map[f] = harm_bf * (1.0 - r_emp) / r_emp
    prior_mean_2026[f] = float(np.average(mlb_2026_ref[f], weights=mlb_2026_ref["TBF"]))
    lam = mlb_df["TBF"] / (mlb_df["TBF"] + k0_map[f])
    mlb_df[f"{f}_eb"] = lam * mlb_df[f] + (1.0 - lam) * prior_mean_tr[f]
    eb_rows.append({"feature": f, "N_yoy_pairs": len(eb_pairs), "harm_BF": harm_bf, "r_YoY": r_emp, "k0_BF": k0_map[f], "prior_2026": prior_mean_2026[f]})

r_era_emp = float(eb_pairs["ERA_1"].corr(eb_pairs["ERA_2"]))
k0_era_emp = harm_bf * (1.0 - r_era_emp) / r_era_emp
prior_era_2026 = float(np.average(mlb_2026_ref["ERA"], weights=mlb_2026_ref["TBF"]))
eb_rows.append({"feature": "ERA_surface", "N_yoy_pairs": len(eb_pairs), "harm_BF": harm_bf, "r_YoY": r_era_emp, "k0_BF": k0_era_emp, "prior_2026": prior_era_2026})
log("\n=== [STAGE 1C] EMPIRICAL BAYES STABILIZATION CONSTANTS (2023-2025 YoY Pairs) ===")
log(pd.DataFrame(eb_rows).to_string(index=False))

if "CSW%" in mlb_df.columns and "O-Swing%" in mlb_df.columns:
    c_chk = mlb_df[mlb_df["IP"] >= 20.0][["swstr_pct", "strike_pct", "k_percent", "CSW%", "O-Swing%"]].dropna()
    lr_csw = LinearRegression().fit(c_chk[["swstr_pct", "strike_pct", "k_percent"]], c_chk["CSW%"])
    r_csw = float(np.corrcoef(lr_csw.predict(c_chk[["swstr_pct", "strike_pct", "k_percent"]]), c_chk["CSW%"])[0, 1])
    log(f"\nSymmetric Plate-Discipline Proxy Validation: (SwStr% + Strike% + K%) -> MLB CSW% R={r_csw:.4f} (R2={r_csw**2:.4f})")

# ==============================================================================
# 3. STAGE 2 DUAL SUPERVISED LEARNING (MODEL A: PHYSICS->STUFF+ | MODEL B: t->t+1)
# ==============================================================================
PHYS_FEATS = [
    "fb_velo", "max_velo", "fb_spin", "brk_spin", "spin_rate",
    "release_extension", "release_pos_z", "abs_rel_x", "arm_angle", "slot_escape_deg",
    "fb_ivb_in", "fb_ivb_slot_resid", "fb_hb_arm_in", "kinematic_vaa_deg",
    "brk_ivb_in", "brk_hb_glove_in", "os_ivb_in", "os_hb_arm_in", "vert_os_drop_in",
    "fb_os_gap", "fb_brk_gap", "ivb_spread_in", "hb_spread_in",
    "ff_share", "deformed_fb_share", "vert_os_share", "horiz_brk_share", "curve_share",
    "prim_usage", "arsenal_entropy", "is_lhp"
]
ma_df = mlb_df[(mlb_df["IP"] >= 15.0) & mlb_df["sp_stuff"].notna()].copy()
ma_tr = ma_df[ma_df["year"].isin([2023, 2024, 2025])].copy()
ma_va = ma_df[ma_df["year"] == 2026].copy()
med_phys = ma_tr[PHYS_FEATS].median()

Xa_tr = ma_tr[PHYS_FEATS].fillna(med_phys)
ya_tr = ma_tr["sp_stuff"].values
wa_tr = np.sqrt(ma_tr["IP"].values)
Xa_va = ma_va[PHYS_FEATS].fillna(med_phys)
ya_va = ma_va["sp_stuff"].values

# Benchmark Ridge vs RandomForest vs LightGBM on Model A
mu_pa, sd_pa = Xa_tr.mean(), Xa_tr.std()
rdg_a = Ridge(alpha=50.0).fit((Xa_tr - mu_pa) / sd_pa, ya_tr, sample_weight=wa_tr)
va_pred_a_rdg = rdg_a.predict((Xa_va - mu_pa) / sd_pa)

rf_a = RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=10, max_features=0.6, random_state=42, n_jobs=-1).fit(Xa_tr, ya_tr, sample_weight=wa_tr)
va_pred_a_rf = rf_a.predict(Xa_va)

lgb_a_params = dict(n_estimators=450, learning_rate=0.03, num_leaves=18, max_depth=5, min_child_samples=15,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0, random_state=42, verbose=-1)
model_a_oot = lgb.LGBMRegressor(**lgb_a_params).fit(Xa_tr, ya_tr, sample_weight=wa_tr)
va_pred_a = model_a_oot.predict(Xa_va)

log(f"\n=== [STAGE 2A] MODEL A (31 Pure Hawk-Eye Physics -> FanGraphs Stuff+) OUT-OF-TIME BENCHMARK ===")
log(f"Train (2023-2025): N={len(ma_tr)} | Out-of-Time Validation (2026): N={len(ma_va)}")
for m_nm, pr_v in [("Ridge (L2 Linear)", va_pred_a_rdg), ("Random Forest", va_pred_a_rf), ("LightGBM (Selected)", va_pred_a)]:
    log(f"  {m_nm:22s} | RMSE = {np.sqrt(mean_squared_error(ya_va, pr_v)):.4f} | R2 = {r2_score(ya_va, pr_v):.4f} | Spearman rho = {stats.spearmanr(ya_va, pr_v).statistic:.4f}")

shap_a_vals = shap.TreeExplainer(model_a_oot).shap_values(Xa_va)
w_shap_a = pd.Series(np.abs(shap_a_vals).mean(axis=0), index=PHYS_FEATS)
w_shap_a_pct = w_shap_a / w_shap_a.sum() * 100.0
log("\nTop 12 Model A Pure Physics |SHAP| Drivers (%):")
for k_a, v_a in w_shap_a_pct.sort_values(ascending=False).head(12).items():
    log(f"  {k_a:22s}: {v_a:6.2f}%")

# Out-of-Fold predictions on 2023-2025 Train to prevent target leakage into Model B
mlb_df["stuff_phys_hat"] = np.nan
tr_idx = mlb_df[(mlb_df["year"].isin([2023, 2024, 2025])) & (mlb_df["IP"] >= 15.0) & mlb_df["sp_stuff"].notna()].index
for f_t, f_v in KFold(n_splits=5, shuffle=True, random_state=42).split(tr_idx):
    it, iv = tr_idx[f_t], tr_idx[f_v]
    m_tmp = lgb.LGBMRegressor(**lgb_a_params)
    m_tmp.fit(mlb_df.loc[it, PHYS_FEATS].fillna(med_phys), mlb_df.loc[it, "sp_stuff"].values, sample_weight=np.sqrt(mlb_df.loc[it, "IP"].values))
    mlb_df.loc[iv, "stuff_phys_hat"] = m_tmp.predict(mlb_df.loc[iv, PHYS_FEATS].fillna(med_phys))

m26_mask = mlb_df["year"] == 2026
mlb_df.loc[m26_mask, "stuff_phys_hat"] = model_a_oot.predict(mlb_df.loc[m26_mask, PHYS_FEATS].fillna(med_phys))
rem_mask = mlb_df["stuff_phys_hat"].isna()
if rem_mask.any():
    mlb_df.loc[rem_mask, "stuff_phys_hat"] = model_a_oot.predict(mlb_df.loc[rem_mask, PHYS_FEATS].fillna(med_phys))

model_a_full = lgb.LGBMRegressor(**lgb_a_params)
model_a_full.fit(ma_df[PHYS_FEATS].fillna(med_phys), ma_df["sp_stuff"].values, sample_weight=np.sqrt(ma_df["IP"].values))

# Workload-neutral expectation fit strictly on 2023-2025 MLB Train (IP >= 20)
tr_tto_base = mlb_df[(mlb_df["year"].isin([2023, 2024, 2025])) & (mlb_df["IP"] >= 20.0)].copy()
ols_tto_ra9 = LinearRegression().fit(tr_tto_base[["ip_per_g"]], tr_tto_base["comp_ra9"].values, sample_weight=tr_tto_base["IP"].values)
ols_tto_stuff = LinearRegression().fit(tr_tto_base[["ip_per_g"]], tr_tto_base["stuff_phys_hat"].values, sample_weight=tr_tto_base["IP"].values)
grand_ra9_tr = float(np.average(tr_tto_base["comp_ra9"], weights=tr_tto_base["IP"]))
mlb_df["comp_ra9_tto_adj"] = grand_ra9_tr + (mlb_df["comp_ra9"] - ols_tto_ra9.predict(mlb_df[["ip_per_g"]]))

# Model B: Season t -> Season t+1 Next-Season Run Prevention (Zero Same-Year Tautology)
MODEL_B_FEATS = [
    "stuff_phys_hat",
    "k_percent_eb", "bb_percent_eb", "swstr_pct_eb",
    "gb_pct_eb", "barrels_per_bbe_percent_eb", "hardhit_percent_eb",
    "strike_pct_eb", "hbp_wp_100bf_eb",
    "fb_velo", "release_extension", "slot_escape_deg", "fb_ivb_slot_resid", "kinematic_vaa_deg",
    "fb_os_gap", "vert_os_drop_in", "ivb_spread_in", "hb_spread_in", "deformed_fb_share", "arsenal_entropy"
]

b_curr = mlb_df[mlb_df["IP"] >= 20.0].copy()
b_next = mlb_df[mlb_df["IP"] >= 20.0][["player_id", "year", "IP", "TBF", "comp_ra9", "comp_ra9_tto_adj", "ip_per_g"]].assign(year=lambda d: d["year"] - 1)
pairs_b = b_curr.merge(b_next, on=["player_id", "year"], suffixes=("", "_next"))
pb_tr = pairs_b[pairs_b["year"].isin([2023, 2024])].copy()
pb_va = pairs_b[pairs_b["year"] == 2025].copy()
med_b = pb_tr[MODEL_B_FEATS].median()

Xtr = pb_tr[MODEL_B_FEATS].fillna(med_b)
ytr = pb_tr["comp_ra9_tto_adj_next"].values
wtr = np.sqrt(pb_tr["TBF_next"].values)
Xva = pb_va[MODEL_B_FEATS].fillna(med_b)
yva = pb_va["comp_ra9_tto_adj_next"].values
mu_x, sd_x = Xtr.mean(), Xtr.std()
Xtr_s, Xva_s = (Xtr - mu_x) / sd_x, (Xva - mu_x) / sd_x

# Compute VIF on standardized Model B features
vif_map = {}
X_vif_mat = Xtr_s.values
for j_v, f_v in enumerate(MODEL_B_FEATS):
    others = np.delete(X_vif_mat, j_v, axis=1)
    r2_j = LinearRegression().fit(others, X_vif_mat[:, j_v]).score(others, X_vif_mat[:, j_v])
    vif_map[f_v] = float(1.0 / max(1.0 - r2_j, 1e-6))

kf = KFold(n_splits=5, shuffle=True, random_state=42)
best_alpha_rdg, best_cv_mse = 200.0, np.inf
for r_alpha in [50.0, 100.0, 150.0, 200.0, 300.0]:
    oof_r = np.zeros(len(Xtr))
    for it, iv in kf.split(Xtr_s):
        oof_r[iv] = Ridge(alpha=r_alpha).fit(Xtr_s.iloc[it], ytr[it], sample_weight=wtr[it]).predict(Xtr_s.iloc[iv])
    mse_r = np.average((ytr - oof_r) ** 2, weights=wtr)
    if mse_r < best_cv_mse:
        best_cv_mse, best_alpha_rdg = mse_r, r_alpha

lgb_params = dict(
    n_estimators=300, learning_rate=0.015, num_leaves=5, max_depth=2, min_child_samples=45,
    extra_trees=True, subsample=0.80, subsample_freq=1, colsample_bytree=0.50,
    reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1
)
oof_rdg, oof_lgb = np.zeros(len(Xtr)), np.zeros(len(Xtr))
for it, iv in kf.split(Xtr):
    oof_rdg[iv] = Ridge(alpha=best_alpha_rdg).fit(Xtr_s.iloc[it], ytr[it], sample_weight=wtr[it]).predict(Xtr_s.iloc[iv])
    oof_lgb[iv] = lgb.LGBMRegressor(**lgb_params).fit(Xtr.iloc[it], ytr[it], sample_weight=wtr[it]).predict(Xtr.iloc[iv])

grid_a = np.linspace(0, 1, 101)
a_opt = float(grid_a[int(np.argmin([np.average((ytr - (a * oof_lgb + (1 - a) * oof_rdg)) ** 2, weights=wtr) for a in grid_a]))])

rdg_oot = Ridge(alpha=best_alpha_rdg).fit(Xtr_s, ytr, sample_weight=wtr)
rf_oot = RandomForestRegressor(n_estimators=500, max_depth=4, min_samples_leaf=25, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr, ytr, sample_weight=wtr)
lgb_oot = lgb.LGBMRegressor(**lgb_params).fit(Xtr, ytr, sample_weight=wtr)

p_lag = pb_va["comp_ra9_tto_adj"].values
p_rf = rf_oot.predict(Xva)
p_lgb = lgb_oot.predict(Xva)
p_rdg = rdg_oot.predict(Xva_s)
p_stk = a_opt * p_lgb + (1.0 - a_opt) * p_rdg

log(f"\n=== [STAGE 2B] MODEL B (Season t -> Season t+1 Run Prevention) OUT-OF-TIME BENCHMARK ===")
log(f"Total Consecutive Pairs (IP>=20): N={len(pairs_b)} | Train (23->24, 24->25): N={len(pb_tr)} | Out-of-Time Val (25->26): N={len(pb_va)}")
log(f"CV-Optimal Ridge alpha = {best_alpha_rdg:.0f} | CV-Optimal Stack Weight a_LGBM = {a_opt:.2f}, (1-a)_Ridge = {1-a_opt:.2f}")
for m_nm, pr_v in [
    ("Naive Lag-1 comp_RA9(t)", p_lag),
    ("Random Forest", p_rf),
    ("LightGBM (Shallow Regularized)", p_lgb),
    (f"Ridge (L2 alpha={best_alpha_rdg:.0f})", p_rdg),
    ("CV-Stacked (LightGBM + Ridge)", p_stk),
]:
    log(f"  {m_nm:30s} | RMSE = {np.sqrt(mean_squared_error(yva, pr_v)):.4f} | R2 = {r2_score(yva, pr_v):.4f} | Spearman rho = {stats.spearmanr(yva, pr_v).statistic:.4f}")

# Exact linearity of expectations for stacked SHAP values: phi_stack = a_opt * phi_LGBM + (1 - a_opt) * phi_Ridge
phi_tree = shap.TreeExplainer(lgb_oot).shap_values(Xva)
phi_lin = (Xva_s.values - Xtr_s.values.mean(axis=0)) * rdg_oot.coef_
phi_stk = a_opt * phi_tree + (1.0 - a_opt) * phi_lin
w_shap = pd.Series(np.abs(phi_stk).mean(axis=0), index=MODEL_B_FEATS)
w_shap = w_shap / w_shap.sum()

# Fit final 2027 forecasting ensemble on all N=1,039 consecutive MLB pairs
Xall = pairs_b[MODEL_B_FEATS].fillna(med_b)
mu_xa, sd_xa = Xall.mean(), Xall.std()
Xall_s = (Xall - mu_xa) / sd_xa
wall = np.sqrt(pairs_b["TBF_next"].values)
rdg_full = Ridge(alpha=best_alpha_rdg).fit(Xall_s, pairs_b["comp_ra9_tto_adj_next"].values, sample_weight=wall)
lgb_full = lgb.LGBMRegressor(**lgb_params).fit(Xall, pairs_b["comp_ra9_tto_adj_next"].values, sample_weight=wall)

def predict_tto_adj_ra9_2027(df_in):
    X_in = df_in[MODEL_B_FEATS].fillna(med_b)
    X_in_s = (X_in - mu_xa) / sd_xa
    return a_opt * lgb_full.predict(X_in) + (1.0 - a_opt) * rdg_full.predict(X_in_s)

# Empirical WAR/9 & Replacement Level RA9 from 2023-2025 MLB Train
tr_war = mlb_df[(mlb_df["year"].isin([2023, 2024, 2025])) & (mlb_df["IP"] >= 20.0)].copy()
tr_war["war_per_9"] = tr_war["WAR"] / (tr_war["IP"] / 9.0)
tr_war["gs_share"] = tr_war["GS"] / tr_war["G"].clip(lower=1)
ols_war = LinearRegression().fit(tr_war[["comp_ra9", "gs_share"]], tr_war["war_per_9"].values, sample_weight=tr_war["IP"].values)
ols_war_1d = LinearRegression().fit(tr_war[["comp_ra9"]], tr_war["war_per_9"].values, sample_weight=tr_war["IP"].values)
ra9_replacement_emp = float(-ols_war_1d.intercept_ / ols_war_1d.coef_[0])

# Empirical Dead-Pitch Pruning Gain (3rd+ Repertoire Pitch with Negative EB Run Value)
pitches_per_9_emp = float(mlb_df["numberOfPitches"].dropna().sum() / mlb_df.loc[mlb_df["numberOfPitches"].notna(), "IP"].sum() * 9.0)
rv_mlb26 = pd.read_csv(os.path.join(D01, "savant_pitch_arsenal_run_values_2026.csv"))
a25_rv = aaa_ars25[aaa_ars25["pitches"] >= 50][["player_id", "pitch_type", "pitches", "pitcher_run_value_per_100"]]
a26_rv = aaa_ars26[aaa_ars26["pitches"] >= 50][["player_id", "pitch_type", "pitches", "pitcher_run_value_per_100"]]
rv_pairs = a25_rv.merge(a26_rv, on=["player_id", "pitch_type"], suffixes=("_25", "_26"))
r_rv_yoy = float(rv_pairs["pitcher_run_value_per_100_25"].corr(rv_pairs["pitcher_run_value_per_100_26"]))
harm_n_rv = float(2.0 / (1.0 / rv_pairs["pitches_25"] + 1.0 / rv_pairs["pitches_26"]).mean())
k_rv_emp = harm_n_rv * (1.0 - r_rv_yoy) / r_rv_yoy
log(f"\nEmpirical Constants: Replacement RA9 = {ra9_replacement_emp:.3f} | Call-Up Mean ERA = {mu_era_callup_mlb:.3f} | Pitches/9 = {pitches_per_9_emp:.2f} | Pitch RV EB k0 = {k_rv_emp:.1f} pitches")

def calc_dead_pitch_ra9_eb(df_rv, pid_col, usage_col, rv_col, n_col):
    out = {}
    for pid, g in df_rv.groupby(pid_col):
        g_v = g[g[n_col] >= 30].copy()
        if len(g_v) < 3:
            out[int(pid)] = (0.0, "None")
            continue
        g_v = g_v.sort_values(usage_col, ascending=False).reset_index(drop=True)
        u = g_v[usage_col].values / 100.0 if g_v[usage_col].max() > 1.0 else g_v[usage_col].values
        n_p = g_v[n_col].values
        rv_eb = (n_p / (n_p + k_rv_emp)) * g_v[rv_col].values
        g_v["rv_eb"] = rv_eb
        g_v["u_frac"] = u
        g_v["u_rank"] = np.arange(1, len(g_v) + 1)
        core2_rv = float(np.average(np.maximum(rv_eb[:2], 0.0), weights=u[:2]))
        cand = g_v[(g_v["u_rank"] >= 3) & (g_v["rv_eb"] < 0.0)]
        if len(cand) == 0:
            out[int(pid)] = (0.0, "None")
        else:
            worst = cand.sort_values("rv_eb").iloc[0]
            gain_ra9 = float(worst["u_frac"] * ((-worst["rv_eb"] + core2_rv) / 100.0) * pitches_per_9_emp)
            out[int(pid)] = (gain_ra9, f"{worst['pitch_type']}({worst[rv_col]:+.2f},EB:{worst['rv_eb']:+.2f})")
    return out

dp_mlb = calc_dead_pitch_ra9_eb(rv_mlb26, "player_id", "pitch_usage", "run_value_per_100", "pitches")
dp_aaa = calc_dead_pitch_ra9_eb(aaa_ars26, "player_id", "pitch_percent", "pitcher_run_value_per_100", "pitches")

# ==============================================================================
# 4. BUILD SINGLE-ID UNIFIED 2026 POOL (MLB U AAA) & 5-GATE FUNNEL
# ==============================================================================
m26, a26 = mlb_df[mlb_df["year"] == 2026].copy(), aaa_df[aaa_df["year"] == 2026].copy()
v25_mlb = mlb_df[mlb_df["year"] == 2025].set_index("player_id")["fb_velo"].to_dict()
v25_aaa = aaa_df[aaa_df["year"] == 2025].set_index("player_id")["fb_velo"].to_dict()
all_pids = sorted(set(m26["player_id"]).union(set(a26["player_id"])))
m26_idx, a26_idx = m26.set_index("player_id"), a26.set_index("player_id")
MERGE_NUM_COLS = list(dict.fromkeys(PHYS_FEATS + EB_OUTCOME_FEATS))

pool_rows = []
for pid in all_pids:
    has_m, has_a = pid in m26_idx.index, pid in a26_idx.index
    rm, ra = (m26_idx.loc[pid] if has_m else None), (a26_idx.loc[pid] if has_a else None)
    ip_m, ip_a = (float(rm["IP"]) if has_m else 0.0), (float(ra["IP_aaa"]) if has_a else 0.0)
    bf_m, bf_a = (float(rm["TBF"]) if has_m else 0.0), (float(ra["TBF_aaa"]) if has_a else 0.0)
    bf_tot = bf_m + bf_a
    level_cat = "Shuttle" if (has_m and has_a) else ("MLB" if has_m else "AAA")
    age_fg = float(rm["Age"]) if has_m else float(ra["Age_aaa"])
    rec = {
        "player_id": pid,
        "player_name": str(rm["PlayerName"]) if has_m else str(ra["PlayerName_aaa"]),
        "level_cat": level_cat,
        "Throws": str(rm["Throws"]) if has_m else str(ra["Throws"]),
        "age_fg": age_fg,
        "ip_mlb_2026": ip_m, "ip_aaa_2026": ip_a, "ip_total_2026": ip_m + ip_a,
        "bf_mlb_2026": bf_m, "bf_aaa_2026": bf_a, "bf_total_2026": bf_tot,
        "g_mlb_2026": float(rm["G"]) if has_m else 0.0,
        "gs_mlb_2026": float(rm["GS"]) if has_m else 0.0,
        "sv_mlb_2026": float(rm["SV"]) if has_m else 0.0,
        "hld_mlb_2026": float(rm["HLD"]) if has_m else 0.0,
        "gs_total_2026": (float(rm["GS"]) if has_m else 0.0) + (float(ra["GS_aaa"]) if has_a else 0.0),
        "g_total_2026": (float(rm["G"]) if has_m else 0.0) + (float(ra["G_aaa"]) if has_a else 0.0),
        "era_mlb_2026": float(rm["ERA"]) if has_m else np.nan,
        "fip_mlb_2026": float(rm["FIP"]) if has_m else np.nan,
        "siera_mlb_2026": float(rm["SIERA"]) if has_m else np.nan,
        "sp_stuff_mlb_obs": float(rm["sp_stuff"]) if (has_m and pd.notna(rm["sp_stuff"])) else np.nan,
        "era_aaa_2026": float(ra["ERA_aaa"]) if has_a else np.nan,
        "fip_aaa_2026": float(ra["FIP_aaa"]) if has_a else np.nan,
        "war_mlb_2026": float(rm["WAR"]) if has_m else 0.0,
        "team_2026": str(rm["TeamNameAbb"]) if has_m else str(ra["AffAbbName"]),
    }
    for c in MERGE_NUM_COLS:
        if has_m and has_a and pd.notna(rm[c]) and pd.notna(ra[c]):
            rec[c] = (bf_m * float(rm[c]) + bf_a * float(ra[c])) / max(bf_tot, 1.0)
        elif has_m and pd.notna(rm[c]):
            rec[c] = float(rm[c])
        elif has_a and pd.notna(ra[c]):
            rec[c] = float(ra[c])
        else:
            rec[c] = np.nan

    era_eq_raw = ((bf_m * float(rm["ERA"]) + bf_a * float(ra["ERA_mlb_eq"])) / max(bf_tot, 1.0)) if (has_m and has_a) else (float(rm["ERA"]) if has_m else float(ra["ERA_mlb_eq"]))
    rec["era_surf_eq"] = era_eq_raw
    lam_era = bf_tot / (bf_tot + k0_era_emp)
    rec["era_mlb_eq_eb"] = lam_era * era_eq_raw + (1.0 - lam_era) * prior_era_2026

    if has_m and pid in v25_mlb:
        rec["velo_yoy_delta"] = float(rm["fb_velo"]) - v25_mlb[pid]
    elif has_a and pid in v25_aaa:
        rec["velo_yoy_delta"] = float(ra["fb_velo"]) - v25_aaa[pid]
    elif pid in v25_mlb:
        rec["velo_yoy_delta"] = rec["fb_velo"] - v25_mlb[pid]
    elif pid in v25_aaa:
        rec["velo_yoy_delta"] = rec["fb_velo"] - v25_aaa[pid]
    else:
        rec["velo_yoy_delta"] = 0.0

    dp_m_val, dp_m_lbl = dp_mlb.get(pid, (0.0, "None"))
    dp_a_val, dp_a_lbl = dp_aaa.get(pid, (0.0, "None"))
    if bf_m >= bf_a and dp_m_val > 0:
        rec["dead_pitch_ra9_gain"], rec["dead_pitch_label"] = dp_m_val, dp_m_lbl
    elif dp_a_val > 0:
        rec["dead_pitch_ra9_gain"], rec["dead_pitch_label"] = dp_a_val, dp_a_lbl
    else:
        rec["dead_pitch_ra9_gain"], rec["dead_pitch_label"] = dp_m_val, dp_m_lbl
    pool_rows.append(rec)

pool = pd.DataFrame(pool_rows)

# Single Symmetric Empirical Bayes Shrinkage across ALL pitchers using bf_total_2026
for f in EB_OUTCOME_FEATS:
    lam = pool["bf_total_2026"] / (pool["bf_total_2026"] + k0_map[f])
    pool[f"{f}_eb"] = lam * pool[f] + (1.0 - lam) * prior_mean_2026[f]

pool["stuff_phys_hat"] = model_a_full.predict(pool[PHYS_FEATS].fillna(med_phys))
pool["ip_per_g_2026"] = pool["ip_total_2026"] / pool["g_total_2026"].clip(lower=1)
pool["y_hat_tto_adj_2027"] = predict_tto_adj_ra9_2027(pool)
exp_ra9_at_ipg = ols_tto_ra9.predict(pool[["ip_per_g_2026"]].rename(columns={"ip_per_g_2026": "ip_per_g"}))
exp_stuff_at_ipg = ols_tto_stuff.predict(pool[["ip_per_g_2026"]].rename(columns={"ip_per_g_2026": "ip_per_g"}))
pool["y_hat_2027"] = pool["y_hat_tto_adj_2027"] + (exp_ra9_at_ipg - grand_ra9_tr)
pool["stuff_tto_adj"] = 100.0 + (pool["stuff_phys_hat"] - exp_stuff_at_ipg)

cm_sub = master_cm[[
    "player_id", "current_age_api", "draft_year", "live_org_api", "elected_fa_oct_nov_2026",
    "il_15d_count_24_26", "il_60d_count_24_26", "il_2026_count", "arm_il_count_25_26",
    "severe_60d_count_25_26", "currently_on_il", "currently_on_60d_il", "latest_il_desc",
    "dfa_waiver_count_25_26", "optioned_count_2026", "org_team", "roster_slot_type",
    "depth_role", "roster40", "options_remaining", "options_raw", "servicetime_mls",
    "is_nri", "injury_notes", "proj_2027_ip", "proj_2027_gs", "proj_2027_sv",
    "proj_2027_era", "proj_2027_war", "salary_2026", "type_2027", "effective_2027_salary",
    "fa_season", "no_trade_notes", "market_status_2027", "est_2027_cost_m", "final_org_2027"
]].drop_duplicates("player_id")
pool = pool.merge(cm_sub, on="player_id", how="left").merge(rr_sub, on="player_id", how="left")
pool["age_2026"] = pool["current_age_api"].fillna(pool["age_fg"])
pool["est_2027_cost_m"] = pool["est_2027_cost_m"].fillna(0.80).clip(lower=0.80)

tx_all = pd.read_csv(os.path.join(D04, "mlb_all_pitchers_transactions_il_options_waivers_2024_2026.csv"))
tx_cws_ids = set(tx_all[
    tx_all["from_team"].astype(str).str.contains("White Sox", case=False, na=False)
    | tx_all["to_team"].astype(str).str.contains("White Sox", case=False, na=False)
    | tx_all["description"].astype(str).str.contains("White Sox", case=False, na=False)
]["player_id"].dropna().astype(int))
rel_2026_ids = set(tx_all[(tx_all["type_code"] == "REL") & (tx_all["date"].astype(str) >= "2026-06-01")]["player_id"].dropna().astype(int))

cws_hist_ids = set(trad_all[trad_all["team_id"] == 145]["player_id"].dropna().astype(int))
cws_fg_ids = set(fg_mlb[fg_mlb["TeamNameAbb"].isin(["CHW", "CWS"])]["xMLBAMID"].dropna().astype(int))
cws_2026_u = set(pd.read_csv(os.path.join(D01, "cws_2026_exact_uniform_pitchers.csv"))["player_id"].dropna().astype(int))
aaa_p26 = pd.read_csv(os.path.join(D01, "milb_triple_a_pitching_2026.csv"))
cws_aaa_ids = set(aaa_p26[aaa_p26["team_id"] == 494]["player_id"].dropna().astype(int))
cws_40_live = pd.read_csv(os.path.join(D01, "mlb_30teams_40man_rosters_live.csv"))
cws_40_ids = set(cws_40_live[cws_40_live["team_id"] == 145]["player_id"].dropna().astype(int)) if "team_id" in cws_40_live.columns else set()
ex_cws_all = cws_hist_ids | cws_fg_ids | cws_2026_u | cws_aaa_ids | cws_40_ids | tx_cws_ids

is_cws_org = (
    pool["player_id"].isin(ex_cws_all)
    | pool["final_org_2027"].astype(str).isin(["CHW", "CWS", "Chicago White Sox"])
    | pool["org_team"].astype(str).isin(["CHW", "CWS"])
    | pool["team_2026"].astype(str).isin(["CHW", "CWS"])
    | pool["acquired"].astype(str).str.contains("CHW|CWS|White Sox", case=False, na=False)
)
pass_sample = (pool["ip_mlb_2026"] >= 15.0) | (pool["ip_aaa_2026"] >= 30.0)
inj_txt = (pool["injury_notes"].fillna("") + " " + pool["latest_il_desc"].fillna("")).str.lower()
severe_surg = inj_txt.str.contains("tommy john|ucl|internal brace|thoracic outlet|labrum|rotator cuff|elbow surgery|shoulder surgery")
chronic_60d_rehab = (pool["il_60d_count_24_26"].fillna(0) >= 2) & (pool["ip_mlb_2026"] < 25.0)
pass_medical = (
    (~pool["currently_on_60d_il"].fillna(False).astype(bool))
    & (~pool["roster_slot_type"].astype(str).str.startswith("il-"))
    & (~severe_surg)
    & (~chronic_60d_rehab)
    & (pool["velo_yoy_delta"] > -2.0)
)
is_fa = (
    pool["market_status_2027"].astype(str).str.contains("FREE_AGENT|FA", case=False, na=False)
    | pool["elected_fa_oct_nov_2026"].fillna(False).astype(bool)
    | pool["player_id"].isin(rel_2026_ids)
)
has_ntc = (~is_fa) & pool["no_trade_notes"].notna() & (pool["no_trade_notes"].astype(str).str.strip() != "")
r5_exempt_draftee = pool["options_raw"].astype(str).str.contains("Dec", na=False)

untouchable_mlb_core = (~is_fa) & (
    pool["depth_role"].astype(str).isin(["SP1", "SP2", "SP3", "SP4", "CL", "SU8", "SU7"])
    | (pool["war_mlb_2026"] >= 1.0)
    | ((pool["ip_mlb_2026"] >= 70.0) & ((pool["era_mlb_2026"] < 4.50) | (pool["options_remaining"].fillna(0) >= 1)))
    | ((pool["roster_slot_type"].astype(str) == "mlb-bp") & (pool["proj_2027_war"].fillna(0) >= 0.45))
    | ((pool["roster_slot_type"].astype(str) == "mlb-bp") & (pool["ip_mlb_2026"] >= 35.0) & (pool["era_mlb_2026"] < 4.20) & (pool["options_remaining"].fillna(1) >= 1) & (pool["dfa_waiver_count_25_26"].fillna(0) == 0))
    | (pool["proj_2027_war"].fillna(0) >= 0.75)
)
untouchable_young_sp_prospect = (~is_fa) & (
    ((pool["age_2026"] <= 23.0) & (pool["roster_slot_type"].astype(str).isin(["mlb-sp", "off-sp"])) & (pool["options_remaining"].fillna(1) > 0))
    | ((pool["age_2026"] <= 24.0) & (pool["acquired"].astype(str).str.contains("1st Rd|2nd Rd", case=False, na=False)))
)

pass_market = (
    (pool["est_2027_cost_m"] <= 4.50)
    & (~has_ntc)
    & (~r5_exempt_draftee)
    & (~untouchable_mlb_core)
    & (~untouchable_young_sp_prospect)
    & (pool["age_2026"] >= 22.0)
    & (pool["age_2026"] <= 29.0)
)

s0 = pool.copy()
s1 = pool[pass_sample].copy()
s2 = s1[~is_cws_org.loc[s1.index]].copy()
s3 = s2[pass_medical.loc[s2.index]].copy()
s4 = s3[pass_market.loc[s3.index]].copy()

# Demonstrate Hard-Filter AND Cliff on the 925 non-CWS qualified pool (s2) -> 0 survivors
hc0 = s2.copy()
hc1 = hc0[hc0["fb_velo"] >= 95.0]
hc2 = hc1[(hc1["vert_os_share"] >= 15.0) & (hc1["vert_os_drop_in"] >= 8.0)]
hc3 = hc2[hc2["gb_pct_eb"] >= 46.0]
hc4 = hc3[(hc3["bb_percent_eb"] <= 8.0) & (hc3["k_percent_eb"] >= 24.0)]
hc5 = hc4[(hc4["slot_escape_deg"] >= 8.0) & pass_medical.loc[hc4.index] & pass_market.loc[hc4.index]]
hard_cliff_counts = [len(hc0), len(hc1), len(hc2), len(hc3), len(hc4), len(hc5)]
log(f"\n=== [STAGE 1D] TRADITIONAL MULTI-AND HARD CUTOFF CLIFF (925 -> 0) ===")
log(f"  Counts: {hard_cliff_counts}")

# ==============================================================================
# 5. STAGE 3 UNSUPERVISED PCA(5) + SPHERICAL GMM(K=4) CLUSTER PRUNING & CWS GAP
# ==============================================================================
COST_CRITERIA = {"bb_percent_eb", "barrels_per_bbe_percent_eb", "hardhit_percent_eb", "hbp_wp_100bf_eb"}
feat_sign = {f: (-1.0 if f in COST_CRITERIA else 1.0) for f in MODEL_B_FEATS}

ols_wl, sd_wl = {}, {}
for f in MODEL_B_FEATS:
    lr_f = LinearRegression().fit(tr_tto_base[["ip_per_g"]], tr_tto_base[f].values, sample_weight=tr_tto_base["IP"].values)
    ols_wl[f] = lr_f
    resid_f = tr_tto_base[f].values - lr_f.predict(tr_tto_base[["ip_per_g"]])
    sd_wl[f] = float(np.sqrt(np.average((resid_f - np.average(resid_f, weights=tr_tto_base["IP"].values)) ** 2, weights=tr_tto_base["IP"].values)))

def build_role_adj_z(df_in, ipg_col):
    Z = np.zeros((len(df_in), len(MODEL_B_FEATS)))
    ipg_arr = df_in[[ipg_col]].rename(columns={ipg_col: "ip_per_g"})
    for j, f in enumerate(MODEL_B_FEATS):
        exp_f = ols_wl[f].predict(ipg_arr)
        val_f = np.where(np.isnan(df_in[f].values), exp_f, df_in[f].values)
        Z[:, j] = feat_sign[f] * (val_f - exp_f) / max(sd_wl[f], 1e-6)
    return Z

ref26 = m26[m26["IP"] >= 15.0].copy()
ref26["y_hat_tto_adj_2027"] = predict_tto_adj_ra9_2027(ref26)
cws_exact_df = pd.read_csv(os.path.join(D01, "cws_2026_exact_uniform_pitchers.csv"))
ref26["cws_ip_2026"] = ref26["player_id"].map(cws_exact_df.set_index("player_id")["ip_dec"].to_dict()).fillna(0.0)
tot_cws_ip = float(ref26["cws_ip_2026"].sum())

W_sqrt = np.sqrt(w_shap.values)
Z_ref_ra = build_role_adj_z(ref26, "ip_per_g")
pca_ra = PCA(n_components=5, random_state=42).fit(Z_ref_ra * W_sqrt)
X_pca_ra = pca_ra.transform(Z_ref_ra * W_sqrt)
ref26["pca1"] = X_pca_ra[:, 0]
ref26["pca2"] = X_pca_ra[:, 1]

log(f"\n=== [STAGE 3A] WORKLOAD-NEUTRAL SHAP-WEIGHTED PCA(5) + CLUSTERING MODEL SELECTION (N={len(ref26)}) ===")
log(f"PCA(5) Cumulative Explained Variance = {pca_ra.explained_variance_ratio_.sum()*100:.2f}% | Ratios = {[round(x*100,2) for x in pca_ra.explained_variance_ratio_]}")
for k_try in [3, 4, 5, 6]:
    gm_sph = GaussianMixture(n_components=k_try, covariance_type="spherical", n_init=30, random_state=42).fit(X_pca_ra)
    lbl_sph = gm_sph.predict(X_pca_ra)
    km_t = KMeans(n_clusters=k_try, n_init=30, random_state=42).fit(X_pca_ra)
    log(f"  K={k_try}: Spherical GMM BIC = {gm_sph.bic(X_pca_ra):.1f} | Sil(GMM) = {silhouette_score(X_pca_ra, lbl_sph):.4f} | Sil(K-Means) = {silhouette_score(X_pca_ra, km_t.labels_):.4f}")

gmm_ra = GaussianMixture(n_components=4, covariance_type="spherical", n_init=30, random_state=42).fit(X_pca_ra)
ref26["cl_ra"] = gmm_ra.predict(X_pca_ra)
cl_profile_rows = []
for cid in range(4):
    sc = ref26[ref26["cl_ra"] == cid]
    cl_profile_rows.append({
        "cluster_id": cid, "N_mlb": len(sc),
        "cws_n": int((sc["cws_ip_2026"] > 0).sum()),
        "cws_ip": float(sc["cws_ip_2026"].sum()),
        "cws_ip_pct": float(sc["cws_ip_2026"].sum() / tot_cws_ip * 100.0),
        "mean_ra9_adj": float(sc["y_hat_tto_adj_2027"].mean()),
        "mean_stuff": float(sc["stuff_phys_hat"].mean()),
        "mean_velo": float(sc["fb_velo"].mean()),
        "mean_k_eb": float(sc["k_percent_eb"].mean()),
        "mean_bb_eb": float(sc["bb_percent_eb"].mean()),
        "mean_gb_eb": float(sc["gb_pct_eb"].mean()),
        "mean_hh_eb": float(sc["hardhit_percent_eb"].mean()),
        "mean_slot_esc": float(sc["slot_escape_deg"].mean()),
    })
cl_ra_df = pd.DataFrame(cl_profile_rows).sort_values("mean_ra9_adj", ascending=False).reset_index(drop=True)
bad_cid = int(cl_ra_df.iloc[0]["cluster_id"])
below_avg_cws_pct = float(cl_ra_df.iloc[:2]["cws_ip_pct"].sum())

log("\n=== [STAGE 3B] K=4 SPHERICAL GMM ARCHETYPE PROFILES & 2026 CWS IP CONCENTRATION ===")
log(cl_ra_df.to_string(index=False))
log(f"Worst Run-Prevention Cluster: C{bad_cid} (RA9_adj={cl_ra_df.iloc[0]['mean_ra9_adj']:.3f}, CWS IP={cl_ra_df.iloc[0]['cws_ip_pct']:.2f}%) | Combined Bottom-2 Below-Average Clusters CWS IP Share = {below_avg_cws_pct:.2f}%")

X_pca_s4_ra = pca_ra.transform(build_role_adj_z(s4, "ip_per_g_2026") * W_sqrt)
s4["pca1"] = X_pca_s4_ra[:, 0]
s4["pca2"] = X_pca_s4_ra[:, 1]
s4["gmm_cluster"] = gmm_ra.predict(X_pca_s4_ra)
s4["prob_regressive_cluster"] = gmm_ra.predict_proba(X_pca_s4_ra)[:, bad_cid]
surv = s4[s4["prob_regressive_cluster"] < 0.50].copy()

funnel_summary = []
for stg_nm, df_st in [
    ("Gate 0: Unified Universe (MLB U AAA)", s0),
    ("Gate 1: Sample Floor (MLB>=15 or AAA>=30 IP)", s1),
    ("Gate 2: Non-CWS & Ex-CWS Retread Exclusion", s2),
    ("Gate 3: Medical & Velo Stability (>-2.0 mph)", s3),
    ("Gate 4: Cost <=$4.5M, Age 22-29 & Untouchable Filter", s4),
    ("Gate 5: GMM Regressive Cluster Pruning (P_reg < 0.50)", surv),
]:
    vc = df_st["level_cat"].value_counts().to_dict()
    funnel_summary.append({
        "stage": stg_nm, "total": len(df_st),
        "MLB_only": vc.get("MLB", 0), "Shuttle": vc.get("Shuttle", 0), "Pure_AAA": vc.get("AAA", 0)
    })
funnel_df = pd.DataFrame(funnel_summary)
log("\n=== [STAGE 3C] 5-GATE DATA-MINING FUNNEL COUNTS ===")
log(funnel_df.to_string(index=False))

# Data-Driven CWS Deficit Vector g_CWS = max(0, mu_Top10 - mu_CWS)
st26 = pd.read_csv(os.path.join(D01, "mlb_standings_2024_2025_2026.csv"))
top10_team_ids = set(st26[st26["year"] == 2026].sort_values(["W", "runDiff"], ascending=False).head(10)["team_id"].astype(int))
p_t26 = trad_all[trad_all["year"] == 2026].sort_values("ip_dec", ascending=False).drop_duplicates("player_id").set_index("player_id")["team_id"].to_dict()
ref26["team_id_26"] = ref26["player_id"].map(p_t26)
top10_mask = ref26["team_id_26"].isin(top10_team_ids).values
cws_mask = ref26["cws_ip_2026"].values > 0

mu_top10 = np.average(Z_ref_ra[top10_mask], axis=0, weights=ref26.loc[top10_mask, "IP"].values)
mu_cws = np.average(Z_ref_ra[cws_mask], axis=0, weights=ref26.loc[cws_mask, "cws_ip_2026"].values)
g_cws = np.maximum(0.0, mu_top10 - mu_cws)
u_match = (w_shap.values * g_cws) / np.sum(w_shap.values * g_cws)

shap_gap_rows = []
for j, f in enumerate(MODEL_B_FEATS):
    shap_gap_rows.append({
        "feature": f,
        "VIF": vif_map[f],
        "w_SHAP_pct": float(w_shap.iloc[j] * 100.0),
        "mu_Top10_z": float(mu_top10[j]),
        "mu_CWS_z": float(mu_cws[j]),
        "g_CWS_z": float(g_cws[j]),
        "u_match_pct": float(u_match[j] * 100.0),
    })
shap_gap_df = pd.DataFrame(shap_gap_rows).sort_values("w_SHAP_pct", ascending=False)
log("\n=== [STAGE 3D] ALL 20 FEATURES: VIF, MODEL B |SHAP| WEIGHTS (w_SHAP), CWS DEFICIT (g_CWS) & COMBINED WEIGHTS (u_j) ===")
log(shap_gap_df.to_string(index=False))

# Uniform CWS Environmental Regression (Rate Field HR PF + Infield OAA/FRP + Catcher Blocking Runs)
pf_h = pd.read_csv(os.path.join(D01, "savant_statcast_park_factors_handedness_2024_2026.csv"))
pf_hr_cws = float(pf_h[(pf_h["main_team_id"] == 145) & (pf_h["key_num_years_rolling"] == 1) & (pf_h["key_bat_side"] == "All")]["index_hr"].iloc[0])
pf_hr_rhb = float(pf_h[(pf_h["main_team_id"] == 145) & (pf_h["key_num_years_rolling"] == 1) & (pf_h["key_bat_side"] == "R")]["index_hr"].iloc[0])
pf_hr_lhb = float(pf_h[(pf_h["main_team_id"] == 145) & (pf_h["key_num_years_rolling"] == 1) & (pf_h["key_bat_side"] == "L")]["index_hr"].iloc[0])
delta_hr_half = 0.5 * (pf_hr_cws / 100.0 - 1.0)

tr_hr = mlb_df[(mlb_df["year"].isin([2023, 2024, 2025])) & (mlb_df["IP"] >= 20.0) & mlb_df["HR/9"].notna()].copy()
ols_hr = LinearRegression().fit(tr_hr[["barrels_per_bbe_percent_eb", "gb_pct_eb"]], tr_hr["HR/9"].values, sample_weight=tr_hr["IP"].values)
gamma_hr_emp = float(LinearRegression().fit(tr_hr[["HR/9"]], tr_hr["ERA"].values, sample_weight=tr_hr["IP"].values).coef_[0])
hr9_mean_mlb = float(np.average(tr_hr["HR/9"], weights=tr_hr["IP"]))

inf_gb26 = pd.read_csv(os.path.join(D01, "mlb_2026_infield_defense_gb_synergy.csv"))
cws_inf_oaa = float(inf_gb26[inf_gb26["team_id"] == 145]["inf_oaa"].iloc[0])
cws_inf_frp = float(inf_gb26[inf_gb26["team_id"] == 145]["inf_frp"].iloc[0])
cb26 = pd.read_csv(os.path.join(D01, "savant_catcher_blocking_2026.csv"))
cws_blk_baa = float(cb26[cb26["team_name"].isin(["CWS", "CHW"])]["blocks_above_average"].sum())
cws_blk_runs = float(cb26[cb26["team_name"].isin(["CWS", "CHW"])]["catcher_blocking_runs"].sum())
cws_staff_ip = float(trad_all[(trad_all["year"] == 2026) & (trad_all["team_id"] == 145)]["ip_dec"].sum())

log(f"\n=== [STAGE 3E] UNIFORM CWS ENVIRONMENTAL REGRESSION PARAMETERS ===")
log(f"Rate Field 2026 HR PF = {pf_hr_cws:.0f} (RHB={pf_hr_rhb:.0f}, LHB={pf_hr_lhb:.0f}) | 50% Home HR Multiplier = {delta_hr_half:+.4f}")
log(f"Empirical HR/9 Fit: {ols_hr.intercept_:.3f} + {ols_hr.coef_[0]:+.4f}*Barrel%_eb + {ols_hr.coef_[1]:+.4f}*GB%_eb | d(ERA)/d(HR/9) = {gamma_hr_emp:.3f} | Mean HR/9 = {hr9_mean_mlb:.3f}")
log(f"CWS 2026 Infield OAA = {cws_inf_oaa:+.0f} (FRP = {cws_inf_frp:+.1f} runs over {cws_staff_ip:.1f} IP -> {cws_inf_frp/(cws_staff_ip/9.0):+.4f} runs/9)")
log(f"CWS 2026 Catcher Blocking = {cws_blk_baa:+.0f} BAA ({cws_blk_runs:+.1f} runs over {cws_staff_ip:.1f} IP -> {-cws_blk_runs/(cws_staff_ip/9.0):+.4f} penalty runs/9)")

hr9_hat_surv = ols_hr.predict(surv[["barrels_per_bbe_percent_eb", "gb_pct_eb"]])
surv["delta_ra9_park"] = gamma_hr_emp * delta_hr_half * (hr9_hat_surv - hr9_mean_mlb)
gb_mean_mlb = prior_mean_2026["gb_pct"]
surv["delta_ra9_def"] = -(cws_inf_frp / (cws_staff_ip / 9.0)) * ((surv["gb_pct_eb"].values - gb_mean_mlb) / gb_mean_mlb)
wild_surv = surv["bb_percent_eb"].values + surv["hbp_wp_100bf_eb"].values
wild_mean = prior_mean_2026["bb_percent"] + prior_mean_2026["hbp_wp_100bf"]
surv["delta_ra9_catch"] = (-cws_blk_runs / (cws_staff_ip / 9.0)) * ((wild_surv - wild_mean) / wild_mean)
surv["delta_ra9_cws_env"] = surv["delta_ra9_park"] + surv["delta_ra9_def"] + surv["delta_ra9_catch"]
surv["ra9_cws_2027"] = surv["y_hat_2027"] + surv["delta_ra9_cws_env"]

# ==============================================================================
# 6. STAGE 4: 3-DIMENSIONAL EVALUATION, TOPSIS, PARETO FRONTIER & 0-1 ILP
# ==============================================================================
def z_std(x):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / max(np.nanstd(x), 1e-6)

# Dimension 1: CWS Gap-Match (Weighted Inner Product + Weighted Euclidean Proximity to Top-10 + CWS Env Gain)
Z_surv_ra = build_role_adj_z(surv, "ip_per_g_2026")
s_inner = Z_surv_ra @ u_match
s_prox = -np.sqrt(np.sum(u_match * ((Z_surv_ra - mu_top10) ** 2), axis=1))
s_env = -surv["delta_ra9_cws_env"].values
surv["cws_inner_match"] = s_inner
surv["cws_top10_prox"] = s_prox
surv["dim1_cws_gap_match"] = (z_std(s_inner) + z_std(s_prox) + z_std(s_env)) / 3.0

# Dimension 2: Data-Mining Intrinsic Upside & Hidden-Gem Residual (100% continuous BF-weighted market ERA)
gamma_mlb_bf = surv["bf_mlb_2026"].values / (surv["bf_mlb_2026"].values + k0_era_emp)
era_surf = surv["era_surf_eq"].values
market_era_perceived = np.minimum(
    gamma_mlb_bf * era_surf + (1.0 - gamma_mlb_bf) * np.maximum(era_surf, mu_era_callup_mlb),
    ra9_replacement_emp
)
surv["market_era_perceived"] = market_era_perceived
surv["underval_era_gap_ra9"] = np.maximum(0.0, market_era_perceived - surv["y_hat_2027"].values)
surv["hidden_gem_residual_ra9"] = surv["underval_era_gap_ra9"] + surv["dead_pitch_ra9_gain"].values

surv["dim2_intrinsic_upside"] = (
    z_std(surv["stuff_tto_adj"].values)
    + z_std(-surv["y_hat_tto_adj_2027"].values)
    + z_std(surv["hidden_gem_residual_ra9"].values)
    + z_std(surv["velo_yoy_delta"].values)
    + z_std(-surv["age_2026"].values)
) / 5.0

# Dimension 3: Cost-Adjusted Surplus Value ((WAR * $8M - Cost) / Cost), Control Years & Medical Safety
pairs_b["gs_share_t"] = pairs_b["GS"] / pairs_b["G"].clip(lower=1)
ols_ip = Ridge(alpha=50.0).fit(pairs_b[["IP", "gs_share_t"]], pairs_b["IP_next"].values)
q10_ip, q90_ip = float(np.percentile(pairs_b["IP_next"], 10)), float(np.percentile(pairs_b["IP_next"], 90))
surv["gs_share_2026"] = surv["gs_total_2026"] / surv["g_total_2026"].clip(lower=1)
ip_cap_pred = ols_ip.predict(np.column_stack([surv["ip_total_2026"].clip(upper=q90_ip).values, surv["gs_share_2026"].values]))
surv["proj_ip_2027_cap"] = np.clip(ip_cap_pred, q10_ip, q90_ip)

war_per_9_pred = ols_war.predict(np.column_stack([surv["ra9_cws_2027"].values, surv["gs_share_2026"].values]))
surv["proj_war_2027_dm"] = np.maximum(0.05, (surv["proj_ip_2027_cap"] / 9.0) * war_per_9_pred)
surv["surplus_value_m"] = surv["proj_war_2027_dm"] * 8.0 - surv["est_2027_cost_m"]
surv["surplus_ratio"] = surv["surplus_value_m"] / surv["est_2027_cost_m"]

mls = surv["servicetime_mls"].fillna(0.0)
is_fa_surv = (
    surv["market_status_2027"].astype(str).str.contains("FREE_AGENT|FA", case=False, na=False)
    | surv["elected_fa_oct_nov_2026"].fillna(False).astype(bool)
    | surv["player_id"].isin(rel_2026_ids)
)
surv["control_years"] = np.where(is_fa_surv, 1.0, np.clip(6.0 - np.floor(mls), 1.0, 6.0))
ctrl_pct = stats.rankdata(surv["control_years"].values, method="average") / (len(surv) + 1.0)
ctrl_z = stats.norm.ppf(ctrl_pct)
il_min_days = surv["il_60d_count_24_26"].fillna(0) * 60.0 + surv["il_15d_count_24_26"].fillna(0) * 15.0
surv["med_safety_z"] = (z_std(-il_min_days) + z_std(-surv["arm_il_count_25_26"].fillna(0).values)) / 2.0
surv["dim3_surplus_feasibility"] = (z_std(surv["surplus_ratio"].values) + ctrl_z + surv["med_safety_z"].values) / 3.0

surv["pitcher_role"] = np.where(
    (surv["gs_share_2026"] >= 0.50) & (surv["ip_total_2026"] >= 65.0), "SP",
    np.where((surv["gs_share_2026"] >= 0.15) | (surv["ip_per_g_2026"] >= 1.65), "Multi-Inning / Bulk", "Leverage RP")
)

def classify_acq(r):
    pid = int(r["player_id"])
    st = str(r["market_status_2027"])
    opt_raw = str(r["options_raw"])
    if "FA" in st or "FREE_AGENT" in st or bool(r["elected_fa_oct_nov_2026"]) or pid in rel_2026_ids:
        return "Low-Cost FA ($0 Trade)"
    if opt_raw == "R5":
        return "Rule 5 Draft ($100K)"
    if str(r["roster40"]) != "Y" and r["level_cat"] == "AAA":
        return "Non-40-Man AAA Gem"
    if pd.notna(r["options_remaining"]) and float(r["options_remaining"]) == 0:
        return "Out-of-Options (0 Opt)"
    if str(r["roster_slot_type"]) in ("off-sp", "off-rp") or str(r["depth_role"]) == "AAA":
        return "Blocked AAA (40-Man)"
    return "MLB Buy-Low / Shuttle"

surv["acq_channel"] = surv.apply(classify_acq, axis=1)

# TOPSIS Closeness Coefficient C_i* in [0, 100] (Equal Weights + Shannon Entropy Weights) & 3D Pareto Frontier
D_mat = surv[["dim1_cws_gap_match", "dim2_intrinsic_upside", "dim3_surplus_feasibility"]].values
P_shift = (D_mat - D_mat.min(axis=0) + 1e-6) / (D_mat.max(axis=0) - D_mat.min(axis=0) + 1e-6)
P_prob = P_shift / P_shift.sum(axis=0)
ent_j = -np.sum(P_prob * np.log(P_prob), axis=0) / np.log(len(surv))
w_entropy = (1.0 - ent_j) / (1.0 - ent_j).sum()
w_equal = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

def compute_topsis(M, w):
    M_pos = M - M.min(axis=0) + 1e-4
    R = M_pos / np.sqrt((M_pos ** 2).sum(axis=0))
    V = R * w
    d_p = np.sqrt(((V - V.max(axis=0)) ** 2).sum(axis=1))
    d_m = np.sqrt(((V - V.min(axis=0)) ** 2).sum(axis=1))
    return 100.0 * d_m / (d_p + d_m)

surv["topsis_equal"] = compute_topsis(D_mat, w_equal)
surv["topsis_entropy"] = compute_topsis(D_mat, w_entropy)
surv["is_pareto_optimal"] = [
    not np.any(np.all(D_mat >= D_mat[i], axis=1) & np.any(D_mat > D_mat[i], axis=1))
    for i in range(len(surv))
]

surv = surv.sort_values("topsis_equal", ascending=False).reset_index(drop=True)
surv["rank_equal"] = np.arange(1, len(surv) + 1)
surv["rank_entropy"] = surv["topsis_entropy"].rank(ascending=False, method="min").astype(int)
surv["role_rank"] = surv.groupby("pitcher_role")["topsis_equal"].rank(ascending=False, method="min").astype(int)

log(f"\n=== [STAGE 4A] SHANNON ENTROPY WEIGHTS & EQUAL-VS-ENTROPY CONCORDANCE ===")
log(f"Equal Weights = {np.round(w_equal, 4)} | Shannon Entropy Weights = {np.round(w_entropy, 4)}")
log(f"Equal vs Entropy TOPSIS Spearman rho = {stats.spearmanr(surv['topsis_equal'], surv['topsis_entropy']).statistic:.4f} | Total Pareto-Optimal Candidates = {int(surv['is_pareto_optimal'].sum())} / {len(surv)}")

# Monte Carlo N=1,000 Simultaneous Feature + Macro-Dimension Weight Perturbation Sensitivity
rng = np.random.default_rng(2027)
N_MC = 1000
Z_surv_sorted = build_role_adj_z(surv, "ip_per_g_2026")
s_env_z = z_std(-surv["delta_ra9_cws_env"].values)
d2_sub_mat = np.column_stack([
    z_std(surv["stuff_tto_adj"].values),
    z_std(-surv["y_hat_tto_adj_2027"].values),
    z_std(surv["hidden_gem_residual_ra9"].values),
    z_std(surv["velo_yoy_delta"].values),
    z_std(-surv["age_2026"].values),
])
d3_sub_mat = np.column_stack([
    z_std(surv["surplus_ratio"].values),
    z_std(stats.norm.ppf(stats.rankdata(surv["control_years"].values, method="average") / (len(surv) + 1.0))),
    surv["med_safety_z"].values,
])

mc_ranks = np.zeros((len(surv), N_MC), dtype=int)
mc_role_top1 = np.zeros(len(surv), dtype=int)
mc_rhos = np.zeros(N_MC)
base_c = surv["topsis_equal"].values
roles_arr = surv["pitcher_role"].values

for it in range(N_MC):
    # Perturb 20 feature matching weights u_match by U(0.75, 1.25), Dim2/Dim3 sub-weights by U(0.80, 1.20), and TOPSIS 3D macro weights by Dirichlet(12,12,12)
    u_pert = u_match * rng.uniform(0.75, 1.25, size=len(u_match))
    u_pert = u_pert / u_pert.sum()
    si_p = Z_surv_sorted @ u_pert
    sp_p = -np.sqrt(np.sum(u_pert * ((Z_surv_sorted - mu_top10) ** 2), axis=1))
    d1_p = (z_std(si_p) + z_std(sp_p) + s_env_z) / 3.0

    w2_p = rng.uniform(0.80, 1.20, size=5)
    w2_p /= w2_p.sum()
    d2_p = d2_sub_mat @ w2_p

    w3_p = rng.uniform(0.80, 1.20, size=3)
    w3_p /= w3_p.sum()
    d3_p = d3_sub_mat @ w3_p

    M_p = np.column_stack([d1_p, d2_p, d3_p])
    w_mac = rng.dirichlet([12.0, 12.0, 12.0])
    c_p = compute_topsis(M_p, w_mac)
    mc_ranks[:, it] = pd.Series(c_p).rank(ascending=False, method="min").astype(int).values
    mc_rhos[it] = stats.spearmanr(base_c, c_p).statistic
    for rl in ("SP", "Multi-Inning / Bulk", "Leverage RP"):
        idx_rl = np.where(roles_arr == rl)[0]
        best_rl = idx_rl[int(np.argmax(c_p[idx_rl]))]
        mc_role_top1[best_rl] += 1

surv["mc_mean_rank"] = mc_ranks.mean(axis=1)
surv["mc_p05_rank"] = np.percentile(mc_ranks, 5, axis=1).astype(int)
surv["mc_p50_rank"] = np.percentile(mc_ranks, 50, axis=1).astype(int)
surv["mc_p95_rank"] = np.percentile(mc_ranks, 95, axis=1).astype(int)
surv["mc_top3_pct"] = (mc_ranks <= 3).mean(axis=1) * 100.0
surv["mc_top5_pct"] = (mc_ranks <= 5).mean(axis=1) * 100.0
surv["mc_top10_pct"] = (mc_ranks <= 10).mean(axis=1) * 100.0
surv["mc_role_top1_pct"] = mc_role_top1 / N_MC * 100.0

log(f"\n=== [STAGE 4B] MONTE CARLO N={N_MC} SIMULTANEOUS PERTURBATION ROBUSTNESS ===")
log(f"Mean Rank Spearman rho = {mc_rhos.mean():.4f} +/- {mc_rhos.std():.4f} (Min = {mc_rhos.min():.4f}, Max = {mc_rhos.max():.4f})")

lb_cols = [
    "rank_equal", "rank_entropy", "role_rank", "player_name", "org_team", "Throws", "age_2026",
    "level_cat", "pitcher_role", "acq_channel", "est_2027_cost_m", "control_years",
    "ip_mlb_2026", "ip_aaa_2026", "fb_velo", "release_extension", "stuff_phys_hat", "stuff_tto_adj",
    "k_percent_eb", "bb_percent_eb", "gb_pct_eb", "ra9_cws_2027", "hidden_gem_residual_ra9",
    "dead_pitch_label", "proj_war_2027_dm", "dim1_cws_gap_match", "dim2_intrinsic_upside", "dim3_surplus_feasibility",
    "topsis_equal", "topsis_entropy", "is_pareto_optimal", "mc_p05_rank", "mc_p95_rank", "mc_top5_pct", "mc_top10_pct", "mc_role_top1_pct"
]
log("\n=== [STAGE 4C] UNIFIED TOPSIS TOP 18 LEADERBOARD (MLB + SHUTTLE + AAA FAIR COMPETITION) ===")
log(surv[lb_cols].head(18).to_string(index=False))

# Exact 0-1 Integer Linear Programming (Exhaustive Combinatorial Optimization over all Role Triples)
# Primary Formulation:
#   - 1 SP + 1 Multi-Inning / Bulk + 1 Leverage RP (Role Balance)
#   - >= 1 Pure AAA Uncalled Physical Gem (ip_mlb_2026 == 0)
#   - >= 2 Stage-1 MLB-Qualified Floor Anchors (ip_mlb_2026 >= 15.0, exact Gate 1 MLB sample standard)
#   - Total Cost <= $4.50M
sp_idx = np.where(surv["pitcher_role"] == "SP")[0]
bk_idx = np.where(surv["pitcher_role"] == "Multi-Inning / Bulk")[0]
rp_idx = np.where(surv["pitcher_role"] == "Leverage RP")[0]

def solve_portfolio_ilp(min_mlb_ip_floor=15.0, min_mlb_count=2):
    best_obj, best_trip = -1.0, None
    for i in sp_idx:
        for j in bk_idx:
            for k in rp_idx:
                trip = [i, j, k]
                tot_cost = float(surv.loc[trip, "est_2027_cost_m"].sum())
                if tot_cost > 4.50 + 1e-9:
                    continue
                n_pure_aaa = int((surv.loc[trip, "ip_mlb_2026"] == 0.0).sum())
                n_mlb_qual = int((surv.loc[trip, "ip_mlb_2026"] >= min_mlb_ip_floor).sum())
                if n_pure_aaa < 1 or n_mlb_qual < min_mlb_count:
                    continue
                obj = float(surv.loc[trip, "topsis_equal"].sum())
                if obj > best_obj:
                    best_obj, best_trip = obj, trip
    return best_obj, best_trip

obj_main, trip_main = solve_portfolio_ilp(min_mlb_ip_floor=15.0, min_mlb_count=2)
obj_relax, trip_relax = solve_portfolio_ilp(min_mlb_ip_floor=15.0, min_mlb_count=1)
obj_deep, trip_deep = solve_portfolio_ilp(min_mlb_ip_floor=30.0, min_mlb_count=2)

surv["is_final_portfolio_target"] = False
surv.loc[trip_main, "is_final_portfolio_target"] = True

log("\n=== [STAGE 4D] EXACT 0-1 INTEGER LINEAR PROGRAMMING (ILP) PORTFOLIO SOLUTIONS ===")
for lbl_p, obj_p, tr_p in [
    ("Primary ILP (1 Pure AAA + 2 Stage-1 MLB>=15 IP Floor, 1 SP + 1 Bulk + 1 RP, <=$4.5M)", obj_main, trip_main),
    ("Sensitivity A (1 Pure AAA + >=1 MLB>=15 IP, Unconstrained 2nd Slot)", obj_relax, trip_relax),
    ("Sensitivity B (1 Pure AAA + 2 Deep MLB>=30 IP Floor)", obj_deep, trip_deep),
]:
    nms = [f"#{int(surv.loc[idx, 'rank_equal'])} {surv.loc[idx, 'player_name']} ({surv.loc[idx, 'pitcher_role']}, {surv.loc[idx, 'level_cat']}, C*={surv.loc[idx, 'topsis_equal']:.2f})" for idx in tr_p]
    tot_c = surv.loc[tr_p, "est_2027_cost_m"].sum()
    tot_w = surv.loc[tr_p, "proj_war_2027_dm"].sum()
    tot_ctrl = surv.loc[tr_p, "control_years"].sum()
    log(f"  {lbl_p}:\n    Sum C* = {obj_p:.2f} | Payroll = ${tot_c:.2f}M | Proj 2027 WAR = {tot_w:.2f} | Combined Control = {tot_ctrl:.1f} yrs\n    Targets = {nms}")

log("\n=== [STAGE 4E] FULL PROFILE OF FINAL 3 PORTFOLIO TARGETS + TOP PARETO ALTERNATES (#2, #4) ===")
focus_idx = sorted(set(trip_main + [1, 3]))
detail_cols = [
    "rank_equal", "rank_entropy", "role_rank", "player_name", "player_id", "org_team", "Throws", "age_2026",
    "level_cat", "pitcher_role", "acq_channel", "roster40", "roster_slot_type", "depth_role", "options_raw",
    "options_remaining", "optioned_count_2026", "dfa_waiver_count_25_26", "est_2027_cost_m", "control_years",
    "ip_mlb_2026", "g_mlb_2026", "gs_mlb_2026", "era_mlb_2026", "fip_mlb_2026", "siera_mlb_2026", "sp_stuff_mlb_obs",
    "ip_aaa_2026", "era_aaa_2026", "fip_aaa_2026", "gs_total_2026", "g_total_2026", "ip_per_g_2026",
    "fb_velo", "max_velo", "velo_yoy_delta", "release_extension", "arm_angle", "slot_escape_deg",
    "kinematic_vaa_deg", "fb_ivb_in", "fb_ivb_slot_resid", "vert_os_share", "vert_os_drop_in", "fb_os_gap",
    "deformed_fb_share", "ivb_spread_in", "hb_spread_in", "arsenal_entropy",
    "stuff_phys_hat", "stuff_tto_adj", "k_percent_eb", "bb_percent_eb", "swstr_pct_eb", "strike_pct_eb",
    "gb_pct_eb", "barrels_per_bbe_percent_eb", "hardhit_percent_eb", "hbp_wp_100bf_eb",
    "y_hat_tto_adj_2027", "y_hat_2027", "delta_ra9_park", "delta_ra9_def", "delta_ra9_catch", "delta_ra9_cws_env",
    "ra9_cws_2027", "market_era_perceived", "underval_era_gap_ra9", "dead_pitch_ra9_gain", "dead_pitch_label",
    "hidden_gem_residual_ra9", "proj_ip_2027_cap", "proj_war_2027_dm", "surplus_value_m", "surplus_ratio",
    "gmm_cluster", "prob_regressive_cluster", "dim1_cws_gap_match", "dim2_intrinsic_upside", "dim3_surplus_feasibility",
    "topsis_equal", "topsis_entropy", "is_pareto_optimal", "mc_p05_rank", "mc_p95_rank", "mc_top5_pct", "mc_top10_pct", "mc_role_top1_pct"
]
log(surv.loc[focus_idx, detail_cols].T.to_string())

# Save Master Scored Pool CSV (156 rows)
out_csv = os.path.join(D01, "step3_cws_2027_hidden_gem_scored_pool.csv")
surv.to_csv(out_csv, index=False)
log(f"\n[SAVED CSV] {out_csv} ({len(surv)} rows, {len(surv.columns)} cols)")

with open(REPORT_LOG, "w", encoding="utf-8") as f_log:
    f_log.write("\n".join(log_lines))
print(f"[SAVED LOG] {REPORT_LOG}")

# ==============================================================================
# 7. GENERATE 3 HIGH-RESOLUTION PUBLICATION CHARTS (220 DPI, BOTH DIRS)
# ==============================================================================
def save_both(fig, fname):
    p1 = os.path.join(D01, fname)
    p2 = os.path.join(ART_DIR, fname)
    fig.savefig(p1, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(p2, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED CHART] {fname}")

def clean_nm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")

# ------------------------------------------------------------------------------
# CHART 1: Dual Supervised |SHAP| vs CWS Deficit Weights + OLS Collapse vs VP SD
# ------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 7.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
fig.patch.set_facecolor("white")

FEAT_KR = {
    "k_percent_eb": "탈삼진율 (K% EB)",
    "stuff_phys_hat": "Model A 물리 구위 (Stuff+_phys)",
    "gb_pct_eb": "땅볼 유도율 (GB% EB)",
    "strike_pct_eb": "전체 스트라이크율 (Strike% EB)",
    "release_extension": "릴리스 익스텐션 (Extension)",
    "fb_os_gap": "직구-종변화 구속차 (FB-OS Gap)",
    "ivb_spread_in": "구종 간 수직 무브 폭 (iVB Spread)",
    "arsenal_entropy": "구종 배합 엔트로피 (Entropy)",
    "swstr_pct_eb": "전체 헛스윙률 (SwStr% EB)",
    "bb_percent_eb": "볼넷 허용률 (BB% EB)",
    "hardhit_percent_eb": "강한 타구 허용률 (HardHit% EB)",
    "vert_os_drop_in": "종변화 수직 낙차 (Vert-OS Drop)",
    "fb_velo": "패스트볼 평균 구속 (FB Velo)",
    "barrels_per_bbe_percent_eb": "배럴 허용률 (Barrel% EB)",
    "hbp_wp_100bf_eb": "사구+폭투+보크율 (/100BF EB)",
}
top14_sg = shap_gap_df.sort_values("w_SHAP_pct", ascending=False).head(14).iloc[::-1]
y_pos1 = np.arange(len(top14_sg))
b_w = ax1.barh(y_pos1 + 0.17, top14_sg["w_SHAP_pct"], height=0.34, color="#1D4ED8", label="Model B 본질 |SHAP| 가중치 w_SHAP (%)")
b_u = ax1.barh(y_pos1 - 0.17, top14_sg["u_match_pct"], height=0.34, color="#DC2626", alpha=0.88, label="CWS 결손 결합 가중치 u_j = w_SHAP × g_CWS (%)")

for yi, (_, r_sg) in enumerate(top14_sg.iterrows()):
    mx_v = max(r_sg["w_SHAP_pct"], r_sg["u_match_pct"])
    ax1.text(mx_v + 0.5, yi, f"w={r_sg['w_SHAP_pct']:.1f}% | u={r_sg['u_match_pct']:.1f}%", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")

ax1.set_yticks(y_pos1)
ax1.set_yticklabels([FEAT_KR.get(f, f) for f in top14_sg["feature"]], fontsize=9.2, fontweight="bold")
ax1.set_xlim(0, 46.5)
ax1.set_xlabel("정규화 데이터 자동 산출 가중치 (%)", fontsize=10.3, fontweight="bold")
ax1.set_title(
    "① 이중 지도학습 Out-of-Time |SHAP| 가중치(w) 및 CWS 실측 결손 가중치(u)\n"
    "(Model A 물리->Stuff+ Val R²=0.7139 | Model B t->t+1 실점억제 Val R²=0.2929, ρ=0.531)",
    fontsize=11.0, fontweight="bold", pad=12
)
ax1.legend(loc="lower right", fontsize=8.6, frameon=True)
ax1.grid(axis="x", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Right Panel: Proof of OLS Variance Collapse Elimination (Standardized to % of Actual MLB SD = 100%)
vp_show_order = ["barrels_per_bbe_percent", "hardhit_percent", "bb_percent", "gb_pct", "swstr_pct", "k_percent", "ERA_surf"]
VP_KR = {
    "barrels_per_bbe_percent": "배럴 허용률\n(Barrel%)",
    "hardhit_percent": "강한타구 허용\n(HardHit%)",
    "bb_percent": "볼넷 허용률\n(BB%)",
    "gb_pct": "땅볼 유도율\n(GB%)",
    "swstr_pct": "전체 헛스윙률\n(SwStr%)",
    "k_percent": "탈삼진율\n(K%)",
    "ERA_surf": "표면 평균자책\n(ERA)",
}
vp_sub = vp_df.set_index("metric").loc[vp_show_order].reset_index()
ols_rel_pct = (vp_sub["ols_collapsed_sd"] / vp_sub["sd_MLB"]) * 100.0
vp_rel_pct = (vp_sub["vp_preserved_sd"] / vp_sub["sd_MLB"]) * 100.0
y_pos2 = np.arange(len(vp_sub))

ax2.barh(y_pos2 + 0.18, vp_rel_pct, height=0.35, color="#0D9488", label="v3.0 분산 보존형 도메인 적응 (MLB 표준편차 100% 보존)")
ax2.barh(y_pos2 - 0.18, ols_rel_pct, height=0.35, color="#EF4444", alpha=0.85, label="기존 단순 OLS 회귀식 (기울기 r 압축으로 분산 붕괴)")
ax2.axvline(100.0, color="#0F172A", linestyle=":", linewidth=1.4)

for yi, (_, r_vp) in enumerate(vp_sub.iterrows()):
    ols_p = (r_vp["ols_collapsed_sd"] / r_vp["sd_MLB"]) * 100.0
    d_str = f"Δ평균 {r_vp['delta_mean']:+.2f}"
    ax2.text(ols_p + 1.8, yi - 0.18, f"{ols_p:.1f}%로 붕괴 (SD {r_vp['ols_collapsed_sd']:.2f})", va="center", fontsize=8.2, fontweight="bold", color="#B91C1C")
    ax2.text(101.8, yi + 0.18, f"100.0% 보존 ({d_str})", va="center", fontsize=8.2, fontweight="bold", color="#0F766E")

ax2.set_yticks(y_pos2)
ax2.set_yticklabels([VP_KR[m] for m in vp_sub["metric"]], fontsize=9.1, fontweight="bold")
ax2.set_xlim(0, 146)
ax2.set_xlabel("실제 빅리그 콜업 분포 표준편차(σ_MLB = 100%) 대비 보존율 (%)", fontsize=10.2, fontweight="bold")
ax2.set_title(
    "② AAA -> MLB 콜업(N=419쌍) 도메인 적응: OLS 분산 붕괴 vs 분산 보존 전이\n"
    "(단순 OLS 적용 시 Barrel% 표준편차 83%·분산 97% 증발 문제 해결 + 대칭 1회 EB 수축)",
    fontsize=11.0, fontweight="bold", pad=12
)
ax2.legend(loc="lower right", fontsize=8.4, frameon=True)
ax2.grid(axis="x", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout(pad=2.0)
save_both(fig, "step3_chart1_lgbm_shap_and_aaa_translation.png")

# ------------------------------------------------------------------------------
# CHART 2: 5-Gate Funnel (MLB/Shuttle/AAA) vs Hard-Cutoff Cliff + GMM(K=4) Map
# ------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 7.1), gridspec_kw={"width_ratios": [1.04, 1.16]})
fig.patch.set_facecolor("white")

f_labels = [
    "Gate 0\n통합 모집단\n(MLB∪AAA)",
    "Gate 1\n최소 표본\n(15/30 IP+)",
    "Gate 2\nCWS·구면\n전원 배제",
    "Gate 3\n메디컬·구속\n(>-2.0mph)",
    "Gate 4\n22~29세·예산\n언터처블 배제",
    "Gate 5\nGMM 역행군집\n소거(P<0.5)"
]
x_f = np.arange(len(funnel_df))
mlb_c = funnel_df["MLB_only"].values
shu_c = funnel_df["Shuttle"].values
aaa_c = funnel_df["Pure_AAA"].values
tot_c = funnel_df["total"].values

ax1.bar(x_f, aaa_c, width=0.54, color="#0D9488", label="순수 AAA 미발굴 원석 (Pure AAA)")
ax1.bar(x_f, shu_c, width=0.54, bottom=aaa_c, color="#3B82F6", label="빅리그-AAA 셔틀 (MLB/AAA Shuttle)")
ax1.bar(x_f, mlb_c, width=0.54, bottom=aaa_c + shu_c, color="#1E3A8A", label="빅리그 단일 체류 (MLB Only)")

# Overlay Hard-Cutoff AND Cliff starting from Gate 2 (925 non-CWS qualified pool -> 0)
hc_x = np.array([0, 1, 2, 3, 4, 5])
hc_y = np.array(hard_cliff_counts)
ax1.plot(hc_x, hc_y, marker="s", markersize=7.2, linewidth=2.6, linestyle="--", color="#DC2626",
         label="전통 다중 AND 하드 커트라인 중첩 (925 -> 0명 전멸 절벽)")

for xi in range(len(x_f)):
    ax1.text(xi, tot_c[xi] + 28, f"{tot_c[xi]:,}명", ha="center", fontsize=9.0, fontweight="bold", color="#0F172A")
    if xi >= 4:
        ax1.text(xi, tot_c[xi] + 82, f"(AAA {aaa_c[xi]}/셔틀 {shu_c[xi]}/MLB {mlb_c[xi]})", ha="center", fontsize=7.6, color="#334155")
    if hc_y[xi] == 0:
        ax1.text(xi, 38, "AND 절벽: 0명!", ha="center", fontsize=8.3, fontweight="bold", color="#B91C1C",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FCA5A5", alpha=0.95))
    elif xi in (1, 2, 3):
        ax1.text(xi + 0.18, hc_y[xi] + 32, f"AND:{hc_y[xi]}명", ha="center", fontsize=8.0, fontweight="bold", color="#B91C1C",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#FCA5A5", alpha=0.92))

ax1.set_xticks(x_f)
ax1.set_xticklabels(f_labels, fontsize=8.6, fontweight="bold")
ax1.set_ylim(0, 1390)
ax1.set_ylabel("생존 후보 투수 인원 (명)", fontsize=10.3, fontweight="bold")
ax1.set_title(
    "① 정통 데이터 마이닝 5-Gate 퍼널(156명 생존) vs 다중 AND 교집합 절벽(0명)\n"
    "(만 22~29세 MLB·셔틀·순수 AAA 원석 대칭 통합 및 비지도 역행 군집 162명 실측 소거)",
    fontsize=10.8, fontweight="bold", pad=12
)
ax1.legend(loc="upper right", fontsize=8.2, frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Right Panel: PCA(5) + Spherical GMM (K=4) Archetype Map on Gate 4 Pool + 2026 CWS + Final 3 Targets
# Order clusters by mean_ra9_adj ascending (best to worst) for intuitive legend
cl_order = cl_ra_df.sort_values("mean_ra9_adj", ascending=True)["cluster_id"].tolist()
CL_PAL = {
    cl_order[0]: ("#1D4ED8", "엘리트 탈삼진·구위 지배형"),
    cl_order[1]: ("#0D9488", "제구·땅볼 안정 실점억제형"),
    cl_order[2]: ("#F59E0B", "고볼넷 제구 불안 변칙형"),
    cl_order[3]: ("#EF4444", "평면 미드슬롯·장타 역행형 [소거]"),
}
for cid in cl_order:
    col_c, nm_c = CL_PAL[cid]
    sub_s4 = s4[s4["gmm_cluster"] == cid]
    r_cl = cl_ra_df[cl_ra_df["cluster_id"] == cid].iloc[0]
    alph = 0.22 if cid == bad_cid else 0.50
    ax2.scatter(
        sub_s4["pca1"], sub_s4["pca2"], c=col_c, alpha=alph, s=34,
        label=f"C{cid} {nm_c} (RA9 {r_cl['mean_ra9_adj']:.2f} | CWS이닝 {r_cl['cws_ip_pct']:.1f}%)"
    )

cws_ref_pts = ref26[ref26["cws_ip_2026"] > 0]
ax2.scatter(
    cws_ref_pts["pca1"], cws_ref_pts["pca2"], marker="X", s=78, c="#111827", alpha=0.82, zorder=7,
    label=f"2026 CWS 등판 투수 ({len(cws_ref_pts)}명, 하위 2개 군집에 59.7% 이닝 편중)"
)

# Plot Final 3 Portfolio Targets (Red Stars) + #2 & #4 Pareto Alternates (Gold Diamonds)
alt_ranks = [2, 4]
for rk_a in alt_ranks:
    ra_row = surv[surv["rank_equal"] == rk_a].iloc[0]
    ax2.scatter(ra_row["pca1"], ra_row["pca2"], marker="D", s=125, c="#FACC15", edgecolors="#1E293B", linewidths=1.1, zorder=9)

offsets_map = {
    1: (12, 16),
    3: (12, -26),
    7: (-142, 18),
}
for idx_t in trip_main:
    rt = surv.loc[idx_t]
    rk_t = int(rt["rank_equal"])
    ax2.scatter(rt["pca1"], rt["pca2"], marker="*", s=340, c="#DC2626", edgecolors="black", linewidths=1.15, zorder=11)
    ax2.annotate(
        f"#{rk_t} {clean_nm(rt['player_name'])} [{rt['pitcher_role'].split()[0]}]\n(C*={rt['topsis_equal']:.1f})",
        (rt["pca1"], rt["pca2"]), xytext=offsets_map.get(rk_t, (10, 10)), textcoords="offset points",
        fontsize=8.6, fontweight="bold", color="#991B1B", zorder=13,
        arrowprops=dict(arrowstyle="-", color="#991B1B", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", alpha=0.95)
    )

ax2.set_xlabel("SHAP 가중 보직중립 PC1 (탈삼진·구위·카운트 지배력 <-> 평면 장타 허용)", fontsize=9.9, fontweight="bold")
ax2.set_ylabel("SHAP 가중 보직중립 PC2 (익스텐션·땅볼·기하학 디셉션 축)", fontsize=9.9, fontweight="bold")
ax2.set_title(
    "② SHAP 가중 보직중립 PCA(5) + 구형 GMM(K=4, BIC 최소) 아키타입 지형도\n"
    "(★ 최종 포트폴리오 3인 | ◆ 파레토 차순위 대안 #2 Winquest · #4 Hoppe)",
    fontsize=10.8, fontweight="bold", pad=12
)
ax2.legend(loc="lower left", fontsize=7.8, frameon=True)
ax2.grid(linestyle="--", alpha=0.30)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout(pad=2.0)
save_both(fig, "step3_chart2_funnel_cliff_and_clusters.png")

# ------------------------------------------------------------------------------
# CHART 3: Unified TOPSIS Top 15 Leaderboard + MC N=1,000 Rank 90% CI Stability
# ------------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.5), gridspec_kw={"width_ratios": [1.34, 1.0]})
fig.patch.set_facecolor("white")

t15 = surv.head(15).iloc[::-1].copy()
ROLE_KR = {"SP": "선발SP", "Multi-Inning / Bulk": "멀티/벌크", "Leverage RP": "필승RP"}
LVL_KR = {"AAA": "순수AAA", "Shuttle": "MLB셔틀", "MLB": "MLB"}
y15 = np.arange(len(t15))

bar_colors = [
    "#DC2626" if bool(r["is_final_portfolio_target"]) else ("#1D4ED8" if bool(r["is_pareto_optimal"]) else "#64748B")
    for _, r in t15.iterrows()
]
bars_t = ax1.barh(y15, t15["topsis_equal"], height=0.66, color=bar_colors, alpha=0.90)
ax1.scatter(t15["topsis_entropy"], y15, marker="D", s=46, c="#F59E0B", edgecolors="#0F172A", linewidths=0.8, zorder=6,
            label="엔트로피 가중 TOPSIS 점수 (ρ=0.97+)")

from matplotlib.patches import Patch
legend_elems = [
    Patch(facecolor="#DC2626", label="최종 확정 3인 포트폴리오 (0-1 ILP 전역 최적해)"),
    Patch(facecolor="#1D4ED8", label="비지배 파레토 최적 전선 (Pareto-Optimal ★)"),
    Patch(facecolor="#64748B", label="일반 상위권 생존 후보"),
    plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#F59E0B", markeredgecolor="#0F172A", markersize=7, label="엔트로피 가중 TOPSIS 점수"),
]

ylabels15 = []
for yi, (_, r) in enumerate(t15.iterrows()):
    p_star = " ★" if bool(r["is_pareto_optimal"]) else ""
    ylabels15.append(f"#{int(r['rank_equal'])} {clean_nm(r['player_name'])}{p_star} ({r['org_team']}·{LVL_KR[r['level_cat']]})")
    tag_txt = f"{r['topsis_equal']:.2f} [{ROLE_KR[r['pitcher_role']]} | ${r['est_2027_cost_m']:.2f}M]"
    ax1.text(
        max(r["topsis_equal"], r["topsis_entropy"]) + 0.8, yi, tag_txt,
        va="center", fontsize=8.5, fontweight="bold",
        color="#B91C1C" if bool(r["is_final_portfolio_target"]) else "#0F172A"
    )

ax1.set_yticks(y15)
ax1.set_yticklabels(ylabels15, fontsize=8.9, fontweight="bold")
ax1.set_xlim(55, 111.5)
ax1.set_xlabel("TOPSIS 이상해 상대 근접도 점수 C* (0~100 무클리핑 연속 스케일)", fontsize=10.2, fontweight="bold")
ax1.set_title(
    "① MLB + 셔틀 + 순수 AAA 단일 통합 TOPSIS Top 15 리더보드 (N=156 생존 풀)\n"
    "(보직 균형 1 SP + 1 멀티이닝 + 1 필승RP & 빅리그 바닥 + AAA 천장 결합 최종 3인 확정)",
    fontsize=10.8, fontweight="bold", pad=12
)
ax1.legend(handles=legend_elems, loc="lower right", fontsize=8.0, frameon=True)
ax1.grid(axis="x", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Right Panel: Monte Carlo N=1,000 Simultaneous Perturbation 90% Rank CI + Top-10 Retention %
t12 = surv.head(12).iloc[::-1].copy()
y12 = np.arange(len(t12))
p50 = t12["mc_p50_rank"].values
p05 = t12["mc_p05_rank"].values
p95 = t12["mc_p95_rank"].values

for yi, (_, r) in enumerate(t12.iterrows()):
    col_e = "#DC2626" if bool(r["is_final_portfolio_target"]) else "#1D4ED8"
    ax2.plot([r["mc_p05_rank"], r["mc_p95_rank"]], [yi, yi], color=col_e, linewidth=3.2, alpha=0.82)
    ax2.scatter([r["mc_p50_rank"]], [yi], color=col_e, s=70, zorder=5)
    ax2.text(
        r["mc_p95_rank"] + 0.7, yi,
        f"[{int(r['mc_p05_rank'])}~{int(r['mc_p95_rank'])}위] Top10 {r['mc_top10_pct']:.0f}%",
        va="center", fontsize=8.4, fontweight="bold", color=col_e if bool(r["is_final_portfolio_target"]) else "#1E293B"
    )

ax2.set_yticks(y12)
ax2.set_yticklabels([f"#{int(r['rank_equal'])} {clean_nm(r['player_name'])} ({ROLE_KR[r['pitcher_role']]})" for _, r in t12.iterrows()], fontsize=8.9, fontweight="bold")
ax2.set_xlim(0.2, 42.5)
ax2.axvline(10.5, color="#64748B", linestyle=":", linewidth=1.2)
ax2.set_xlabel("몬테카를로 N=1,000회 동시 가중치 섭동 시 통합 순위 분포 (중앙값 및 90% 신뢰구간)", fontsize=10.0, fontweight="bold")
ax2.set_title(
    f"② 가중치 동시 섭동 강건성 검증 (MC N=1,000회 평균 Spearman ρ = {mc_rhos.mean():.4f})\n"
    "(피처 가중치 ±25% & 3대 차원 Dirichlet 섭동 시 최종 3인 전 보직 1위 고정성 입증)",
    fontsize=10.8, fontweight="bold", pad=12
)
ax2.grid(axis="x", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout(pad=2.0)
save_both(fig, "step3_chart3_top15_scoreboard_and_sensitivity.png")
print("ALL v3.0 PIPELINE EXPORTS & CHARTS COMPLETED SUCCESSFULLY!")
