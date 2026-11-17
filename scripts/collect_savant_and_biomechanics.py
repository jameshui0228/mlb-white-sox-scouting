import os
import requests
import pandas as pd
from io import StringIO

BASE_DIR = "./data/mlb_raw"
SAVANT_DIR = os.path.join(BASE_DIR, "01_league_scan")
DRIVELINE_DIR = os.path.join(BASE_DIR, "02_driveline_biomechanics")

os.makedirs(SAVANT_DIR, exist_ok=True)
os.makedirs(DRIVELINE_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

def download_csv(url, out_path, desc):
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code == 200 and len(r.text.strip()) > 50 and "<!DOCTYPE html>" not in r.text[:200]:
            text = r.content.decode("utf-8-sig")
            with open(out_path, "w", encoding="utf-8-sig") as f:
                f.write(text)
            df = pd.read_csv(StringIO(text))
            print(f"[OK] {desc}: {len(df)} rows, {len(df.columns)} cols -> {os.path.basename(out_path)}")
            return df
        else:
            print(f"[SKIP/WARN] {desc}: status={r.status_code}, len={len(r.text)}")
            return None
    except Exception as e:
        print(f"[ERR] {desc}: {e}")
        return None

def collect_all_savant():
    print("=== 1. Baseball Savant (Statcast) 2024-2025 전수 리더보드 수집 시작 ===")
    
    # 1. Custom Pitcher Leaderboard (2024, 2025)
    pitcher_cols = (
        "p_formatted_ip,pa,ab,hit,home_run,k_percent,bb_percent,whiff_percent,swing_percent,"
        "oz_swing_percent,iz_contact_percent,ba,est_ba,slg,est_slg,woba,est_woba,era,xera,"
        "exit_velocity_avg,launch_angle_avg,sweet_spot_percent,barrel_batted_rate,hard_hit_percent,"
        "gb_rate,fb_rate,ld_rate,arm_angle,fastball_avg_speed,fastball_avg_spin,"
        "breaking_avg_speed,breaking_avg_spin,offspeed_avg_speed,offspeed_avg_spin"
    )
    for yr in [2024, 2025]:
        url = f"https://baseballsavant.mlb.com/leaderboard/custom?year={yr}&type=pitcher&filter=&min=50&selections={pitcher_cols}&chart=false&csv=true"
        download_csv(url, os.path.join(SAVANT_DIR, f"savant_pitcher_custom_{yr}.csv"), f"Savant Pitcher Custom ({yr})")

    # 2. Custom Batter Leaderboard (2024, 2025)
    batter_cols = (
        "pa,ab,hit,home_run,k_percent,bb_percent,whiff_percent,swing_percent,oz_swing_percent,"
        "iz_contact_percent,ba,est_ba,slg,est_slg,woba,est_woba,exit_velocity_avg,launch_angle_avg,"
        "sweet_spot_percent,barrel_batted_rate,hard_hit_percent,avg_best_speed,avg_hyper_speed,"
        "bat_speed,swing_length,squared_up_rate,blast_rate,attack_angle,ideal_attack_angle_rate,"
        "swing_tilt,sprint_speed,outs_above_average"
    )
    for yr in [2024, 2025]:
        url = f"https://baseballsavant.mlb.com/leaderboard/custom?year={yr}&type=batter&filter=&min=50&selections={batter_cols}&chart=false&csv=true"
        download_csv(url, os.path.join(SAVANT_DIR, f"savant_batter_custom_{yr}.csv"), f"Savant Batter Custom ({yr})")

    # 3. Seam-Shifted Wake (Spin Direction Comparison) across all pitch types (2024, 2025)
    pitch_types = ["FF", "SI", "FC", "SL", "ST", "CU", "CH", "FS"]
    for yr in [2024, 2025]:
        ssw_dfs = []
        for pt in pitch_types:
            url = f"https://baseballsavant.mlb.com/leaderboard/spin-direction-comparison?year={yr}&min=25&pitch_type={pt}&csv=true"
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200 and len(r.text.strip()) > 50 and "<!DOCTYPE html>" not in r.text[:200]:
                df_pt = pd.read_csv(StringIO(r.content.decode("utf-8-sig")))
                df_pt["pitch_type_code"] = pt
                ssw_dfs.append(df_pt)
        if ssw_dfs:
            combined_ssw = pd.concat(ssw_dfs, ignore_index=True)
            out_path = os.path.join(SAVANT_DIR, f"savant_seam_shifted_wake_all_pitches_{yr}.csv")
            combined_ssw.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"[OK] Savant Seam-Shifted Wake All Pitches ({yr}): {len(combined_ssw)} rows, {len(combined_ssw.columns)} cols -> {os.path.basename(out_path)}")

    # 4. 3D Bat Tracking & Swing Path Attack Angle / Tilt / Intercept (2024, 2025)
    for yr in [2024, 2025]:
        url1 = f"https://baseballsavant.mlb.com/leaderboard/bat-tracking/swing-path-attack-angle?seasonStart={yr}&seasonEnd={yr}&min=1&csv=true"
        download_csv(url1, os.path.join(SAVANT_DIR, f"savant_3d_swing_path_attack_angle_{yr}.csv"), f"Savant 3D Swing Path & Attack Angle ({yr})")
        url2 = f"https://baseballsavant.mlb.com/leaderboard/bat-tracking?seasonStart={yr}&seasonEnd={yr}&min=1&csv=true"
        download_csv(url2, os.path.join(SAVANT_DIR, f"savant_bat_tracking_summary_{yr}.csv"), f"Savant Bat Tracking Summary ({yr})")

    # 5. Pitcher 3D Arm Angles (2024, 2025)
    for yr in [2024, 2025]:
        url = f"https://baseballsavant.mlb.com/leaderboard/pitcher-arm-angles?season={yr}&min=50&csv=true"
        download_csv(url, os.path.join(SAVANT_DIR, f"savant_pitcher_3d_arm_angles_{yr}.csv"), f"Savant Pitcher 3D Arm Angles ({yr})")

    # 6. Pitch Arsenal Run Values & Stats (2024, 2025)
    for yr in [2024, 2025]:
        url = f"https://baseballsavant.mlb.com/leaderboard/pitch-arsenal-stats?type=pitcher&pitchType=&year={yr}&min=10&csv=true"
        download_csv(url, os.path.join(SAVANT_DIR, f"savant_pitch_arsenal_run_values_{yr}.csv"), f"Savant Pitch Arsenal Run Values ({yr})")
        for metric in ["avg_speed", "avg_spin", "n_"]:
            url_m = f"https://baseballsavant.mlb.com/leaderboard/pitch-arsenals?year={yr}&min=50&type={metric}&hand=&csv=true"
            download_csv(url_m, os.path.join(SAVANT_DIR, f"savant_pitch_arsenals_{metric}_{yr}.csv"), f"Savant Pitch Arsenals {metric} ({yr})")

    # 7. Pitch Movement vs Expected Movement (2024, 2025)
    for yr in [2024, 2025]:
        pm_dfs = []
        for pt in pitch_types:
            url = f"https://baseballsavant.mlb.com/leaderboard/pitch-movement?year={yr}&team=&min=25&pitch_type={pt}&csv=true"
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200 and len(r.text.strip()) > 50 and "<!DOCTYPE html>" not in r.text[:200]:
                df_pm = pd.read_csv(StringIO(r.content.decode("utf-8-sig")))
                pm_dfs.append(df_pm)
        if pm_dfs:
            combined_pm = pd.concat(pm_dfs, ignore_index=True)
            out_path = os.path.join(SAVANT_DIR, f"savant_pitch_movement_all_pitches_{yr}.csv")
            combined_pm.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"[OK] Savant Pitch Movement All Pitches ({yr}): {len(combined_pm)} rows, {len(combined_pm.columns)} cols -> {os.path.basename(out_path)}")

    # 8. 90ft Running Splits (5ft intervals) & Baserunning (2024, 2025)
    for yr in [2024, 2025]:
        download_csv(f"https://baseballsavant.mlb.com/leaderboard/running_splits?type=raw&bats=&year={yr}&position=&team=&min=5&csv=true",
                     os.path.join(SAVANT_DIR, f"savant_90ft_running_splits_{yr}.csv"), f"Savant 90ft Running Splits ({yr})")
        download_csv(f"https://baseballsavant.mlb.com/leaderboard/baserunning?year={yr}&team=&min=5&csv=true",
                     os.path.join(SAVANT_DIR, f"savant_baserunning_value_{yr}.csv"), f"Savant Baserunning Value ({yr})")

    # 9. Catcher One-Knee Stance, Framing & Throwing (2024, 2025)
    for yr in [2024, 2025]:
        download_csv(f"https://baseballsavant.mlb.com/leaderboard/catcher-stance?type=catcher&seasonStart={yr}&seasonEnd={yr}&min=10&csv=true",
                     os.path.join(SAVANT_DIR, f"savant_catcher_one_knee_stance_{yr}.csv"), f"Savant Catcher One-Knee Stance ({yr})")
        download_csv(f"https://baseballsavant.mlb.com/leaderboard/catcher-framing?type=catcher&season={yr}&team=&min=q&csv=true",
                     os.path.join(SAVANT_DIR, f"savant_catcher_framing_{yr}.csv"), f"Savant Catcher Framing ({yr})")
        download_csv(f"https://baseballsavant.mlb.com/leaderboard/catcher-throwing?type=catcher&year={yr}&team=&min=5&csv=true",
                     os.path.join(SAVANT_DIR, f"savant_catcher_throwing_{yr}.csv"), f"Savant Catcher Throwing ({yr})")

    # 10. Directional Outs Above Average (OAA) (2024, 2025)
    for yr in [2024, 2025]:
        download_csv(f"https://baseballsavant.mlb.com/leaderboard/outs_above_average?type=Fielder&year={yr}&team=&range=year&min=25&pos=&roles=&viz=hide&csv=true",
                     os.path.join(SAVANT_DIR, f"savant_fielding_directional_oaa_{yr}.csv"), f"Savant Directional Fielding OAA ({yr})")


def collect_driveline_obp():
    print("\n=== 2. Driveline OpenBiomechanics 3D 모션캡처 & 지면반력 실측 데이터 수집 시작 ===")
    base_gh = "https://raw.githubusercontent.com/drivelineresearch/openbiomechanics/main"
    files = [
        ("baseball_pitching/data/poi/poi_metrics.csv", "driveline_pitching_3d_biomechanics_poi.csv", "Pitching 3D Biomechanics POI (81 vars)"),
        ("baseball_pitching/data/metadata.csv", "driveline_pitching_metadata.csv", "Pitching Metadata"),
        ("baseball_pitching/data/data_dictionary.csv", "driveline_pitching_data_dictionary.csv", "Pitching Data Dictionary"),
        ("baseball_hitting/data/poi/poi_metrics.csv", "driveline_hitting_3d_biomechanics_poi.csv", "Hitting 3D Biomechanics POI (127 vars)"),
        ("baseball_hitting/data/poi/hittrax.csv", "driveline_hitting_hittrax.csv", "Hitting HitTrax Batted Ball"),
        ("baseball_hitting/data/metadata.csv", "driveline_hitting_metadata.csv", "Hitting Metadata"),
        ("high_performance/data/hp_obp.csv", "driveline_high_performance_force_plate.csv", "High Performance Force Plate & Strength"),
        ("high_performance/data/data_dictionary.csv", "driveline_high_performance_data_dictionary.csv", "High Performance Data Dictionary"),
    ]
    for rel_path, out_name, desc in files:
        download_csv(f"{base_gh}/{rel_path}", os.path.join(DRIVELINE_DIR, out_name), desc)

if __name__ == "__main__":
    collect_all_savant()
    collect_driveline_obp()
    print("\n=== 전체 수집 완료 ===")
