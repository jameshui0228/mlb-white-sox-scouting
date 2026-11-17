import os
import json
import time
import requests
import pandas as pd
from io import StringIO

BASE_DIR = "./data/mlb_raw"
TARGET_DIR = os.path.join(BASE_DIR, "03_target_players")
PAPER_DIR = os.path.join(BASE_DIR, "04_market_and_papers")

os.makedirs(TARGET_DIR, exist_ok=True)
os.makedirs(PAPER_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

def collect_mil_transactions():
    print("=== 1. 밀워키 브루어스 & MLB 공식 트랜잭션/부상자 명단(IL) 로그 수집 ===")
    url = "https://statsapi.mlb.com/api/v1/transactions?teamId=158&startDate=2024-01-01&endDate=2025-12-31"
    r = requests.get(url, timeout=20).json()
    rows = []
    for t in r.get("transactions", []):
        rows.append({
            "id": t.get("id"),
            "date": t.get("date"),
            "effective_date": t.get("effectiveDate"),
            "type_code": t.get("typeCode"),
            "type_desc": t.get("typeDesc"),
            "player_id": t.get("person", {}).get("id"),
            "player_name": t.get("person", {}).get("fullName"),
            "from_team": t.get("fromTeam", {}).get("name"),
            "to_team": t.get("toTeam", {}).get("name"),
            "description": t.get("description")
        })
    df = pd.DataFrame(rows)
    out = os.path.join(PAPER_DIR, "mil_transactions_and_il_2024_2025.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {os.path.basename(out)}: {len(df)} transactions")

def collect_pitch_by_pitch():
    print("\n=== 2. 핵심 후보 선수 14명 2025시즌 1구 단위(119개 물리 컬럼) 전수 데이터 수집 ===")
    pitchers = [
        ("Jacob_Misiorowski", 694819),
        ("Brandon_Woodruff", 605540),
        ("Abner_Uribe", 682842),
        ("Grant_Anderson", 681982),
        ("Quinn_Priester", 682990),
        ("Chad_Patrick", 694477),
        ("Trevor_Megill", 656730),
        ("Cole_Ragans", 666142),
        ("Devin_Williams", 642207),
    ]
    batters = [
        ("Brice_Turang", 668930),
        ("Jackson_Chourio", 694192),
        ("Sal_Frelick", 686217),
        ("Andrew_Vaughn", 683734),
        ("William_Contreras", 661388),
    ]

    for name, pid in pitchers:
        url = (
            f"https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfGT=R%7CPO%7C&hfSea=2025%7C2024%7C"
            f"&player_type=pitcher&pitchers_lookup%5B%5D={pid}&type=details"
        )
        try:
            r = requests.get(url, headers=HEADERS, timeout=45)
            if r.status_code == 200 and len(r.text) > 200:
                df = pd.read_csv(StringIO(r.content.decode("utf-8-sig")), low_memory=False)
                out = os.path.join(TARGET_DIR, f"statcast_pitch_by_pitch_pitcher_{name}_{pid}.csv")
                df.to_csv(out, index=False, encoding="utf-8-sig")
                print(f"[OK] Pitcher {name} ({pid}): {len(df)} pitches x {len(df.columns)} cols")
            else:
                print(f"[WARN] Pitcher {name}: status={r.status_code}")
        except Exception as e:
            print(f"[ERR] Pitcher {name}: {e}")

    for name, pid in batters:
        url = (
            f"https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfGT=R%7CPO%7C&hfSea=2025%7C2024%7C"
            f"&player_type=batter&batters_lookup%5B%5D={pid}&type=details"
        )
        try:
            r = requests.get(url, headers=HEADERS, timeout=45)
            if r.status_code == 200 and len(r.text) > 200:
                df = pd.read_csv(StringIO(r.content.decode("utf-8-sig")), low_memory=False)
                out = os.path.join(TARGET_DIR, f"statcast_pitch_by_pitch_batter_{name}_{pid}.csv")
                df.to_csv(out, index=False, encoding="utf-8-sig")
                print(f"[OK] Batter {name} ({pid}): {len(df)} pitches x {len(df.columns)} cols")
            else:
                print(f"[WARN] Batter {name}: status={r.status_code}")
        except Exception as e:
            print(f"[ERR] Batter {name}: {e}")

def collect_academic_papers():
    print("\n=== 3. OpenAlex & PubMed 스포츠 생체역학/유체역학/스포츠의학 핵심 논문 수집 ===")
    queries = [
        ("Seam-Shifted Wake & Aerodynamics", "baseball seam shifted wake aerodynamics pitch movement"),
        ("Pitching Biomechanics & Elbow Varus Torque", "baseball pitching biomechanics elbow varus torque arm slot fatigue"),
        ("Pitcher Shoulder & UCL Surgery Return to Play", "baseball pitcher shoulder capsule repair OR Tommy John return to play outcomes"),
        ("Baseball Bat Speed & Swing Plane Biomechanics", "baseball hitting biomechanics bat speed attack angle swing plane pelvis torso"),
        ("Pitch Tunneling & Batter Visual Perception", "baseball pitch tunneling visual perception vertical approach angle"),
    ]
    paper_rows = []
    for category, q in queries:
        try:
            url = f"https://api.openalex.org/works?search={requests.utils.quote(q)}&per-page=8&sort=relevance_score:desc"
            r = requests.get(url, timeout=15).json()
            for w in r.get("results", []):
                # Reconstruct abstract if inverted index exists
                inv = w.get("abstract_inverted_index")
                abstract_text = ""
                if inv:
                    word_positions = []
                    for word, pos_list in inv.items():
                        for pos in pos_list:
                            word_positions.append((pos, word))
                    word_positions.sort()
                    abstract_text = " ".join([wd for _, wd in word_positions])
                paper_rows.append({
                    "category": category,
                    "title": w.get("title"),
                    "publication_year": w.get("publication_year"),
                    "cited_by_count": w.get("cited_by_count"),
                    "doi": w.get("doi"),
                    "journal": (w.get("primary_location") or {}).get("source", {}).get("display_name") if (w.get("primary_location") or {}).get("source") else "",
                    "open_access_url": (w.get("open_access") or {}).get("oa_url"),
                    "abstract": abstract_text[:1500]
                })
        except Exception as e:
            print(f"[ERR] OpenAlex {category}: {e}")

    df_papers = pd.DataFrame(paper_rows)
    out = os.path.join(PAPER_DIR, "academic_papers_baseball_science_db.csv")
    df_papers.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {os.path.basename(out)}: {len(df_papers)} peer-reviewed papers with abstracts")

if __name__ == "__main__":
    collect_mil_transactions()
    collect_academic_papers()
    collect_pitch_by_pitch()
    print("\n=== 심층 데이터 수집 완료 ===")
