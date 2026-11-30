"""Päivän kunto: kuntokäyrä, rasitus, kerroinliike ja Veikkauksen kuntokentät.

    python -m aitoto.form drift      # kerroinliikkeen vaikutus (live-ajojen tallentamista)
    python -m aitoto.form fields     # Veikkauksen condition- ja expectedValue-kentät

Mallin kuntotekijät (model.py käyttää näitä):
  - kuntokäyrä: viimeisten km-aikojen ero hevosen omaan tasoon (prevStarts),
    radan päiväkohtainen hitaus vähennettynä
  - laukkaherkkyys viimeisissä starteissa
  - koelähtö viimeisen 45 päivän aikana
  - rasitus: väli edellisestä startista ja starttien määrä 30 päivän aikana

Kerroinliike tallentuu jokaisella `live today` -ajolla tauluun odds_snap. Kun dataa
on kertynyt muutama viikko, `drift` näyttää, ennustaako kertoimen lasku tulosta.
"""

import argparse
import json
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .common import as_bool, connect as _dbconnect


# ---------------------------------------------------------------- mallin tekijät

def _table_exists(con, name):
    return con.execute("SELECT name FROM sqlite_master WHERE name=?", (name,)).fetchone()


def prev_form_table(db, horse_ids=None):
    """prevStarts -> rullaavat kuntoluvut hevosittain (sisältäen kyseisen startin)."""
    con = _dbconnect(db)
    if not _table_exists(con, "prev_starts"):
        return None
    q = "SELECT horse_id, date, track_abbr, result, distance, km, auto, gallop FROM prev_starts"
    if horse_ids is None:
        p = pd.read_sql(q, con, parse_dates=["date"])
    else:                      # vain tarvittavat hevoset, paloina -> vähän muistia
        keep = set(horse_ids)
        parts = [c[c["horse_id"].isin(keep)]
                 for c in pd.read_sql(q, con, parse_dates=["date"], chunksize=200_000)]
        p = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if p.empty:
        return None
    p = p.drop_duplicates(["horse_id", "date"]).sort_values(["horse_id", "date"])
    res = p["result"].astype(str).str.lower()
    p["trial"] = res.eq("kl")
    p["gallop"] = as_bool(p["gallop"])
    ok = p["km"].notna() & ~p["gallop"] & ~p["trial"]
    p["km_adj"] = np.where(ok, p["km"] - 0.002 * (p["distance"].fillna(2100) - 2100), np.nan)
    # hevosen oma taso: aiempien km-aikojen mediaani (sama lähtötapa)
    p["auto"] = as_bool(p["auto"])
    p["own"] = p.groupby(["horse_id", "auto"])["km_adj"].transform(
        lambda s: s.shift().expanding().median())
    p["resid"] = p["km_adj"] - p["own"]
    # radan päiväkohtainen hitaus (kaikkien hevosten mediaani samana päivänä)
    day = p.groupby(["date", "track_abbr"])["resid"].agg(["median", "count"])
    day = day[day["count"] >= 8]["median"].rename("day_eff")
    p = p.join(day, on=["date", "track_abbr"])
    p["resid"] = p["resid"] - p["day_eff"].fillna(0)
    g = p.groupby("horse_id")
    p["km2"] = g["resid"].transform(lambda s: s.rolling(2, min_periods=1).mean())
    p["gal5"] = g["gallop"].transform(lambda s: s.astype(float).rolling(5, min_periods=1).mean())
    p["n_prev"] = g.cumcount() + 1
    p["trial_date"] = p["date"].where(p["trial"])
    p["trial_date"] = g["trial_date"].ffill()
    return p[["horse_id", "date", "km2", "gal5", "n_prev", "trial_date"]]


def add_form_features(df, db):
    """Lisää kunto- ja rasitustekijät. Kaikki vain kyseistä päivää edeltävästä."""
    df = df.copy()
    # rasitus: väli edellisestä startista ja startit 30 pv aikana
    days = pd.to_numeric(df.get("days_off"), errors="coerce")
    df["rest_short"] = (days <= 10).astype(float)
    df["rest_long"] = ((days >= 21) & (days <= C.LAYOFF_DAYS)).astype(float)
    s = df[["horse_id", "date"]].drop_duplicates().sort_values("date").copy()
    s["one"] = 1.0
    cnt = (s.set_index("date").groupby("horse_id")["one"]
           .rolling("30D", closed="left").sum().reset_index())
    cnt = cnt.rename(columns={"one": "starts30"})
    df = df.merge(cnt, on=["horse_id", "date"], how="left")
    df["busy30"] = (df["starts30"].fillna(0) >= 3).astype(float)

    # kuntokäyrä prevStarts-tiedoista
    t = prev_form_table(db, df["horse_id"].unique()) if db else None
    df["form_km"] = 0.0
    df["form_gallop"] = 0.0
    df["form_trial"] = 0.0
    df["form_missing"] = 1.0
    if t is not None and not t.empty:
        left = df[["horse_id", "date"]].reset_index().sort_values("date")
        m = pd.merge_asof(left, t.sort_values("date"), on="date", by="horse_id",
                          allow_exact_matches=False).set_index("index").reindex(df.index)
        has = m["km2"].notna()
        df["form_km"] = m["km2"].clip(-3, 3).fillna(0)
        df["form_gallop"] = m["gal5"].fillna(0)
        df["form_trial"] = ((df["date"] - m["trial_date"]).dt.days <= 45).astype(float)
        df["form_missing"] = (~has).astype(float)
    return df


# ---------------------------------------------------------------- kerroinliike

def save_snapshot(rows, db=None):
    """Tallenna live-ajon kertoimet ja peliprosentit (yksi rivi per hevonen)."""
    if not rows:
        return
    con = _dbconnect(db or C.DB_PATH)
    info = [r.pop("_info") for r in rows if r.get("_info")]
    for r in rows:
        r.pop("_info", None)
    pd.DataFrame(rows).to_sql("odds_snap", con, if_exists="append", index=False)
    if info:                 # tallikommentit ym. vain ennen lähtöä saatavat tiedot talteen
        pd.DataFrame(info, columns=INFO_COLS).to_sql("runner_info", con, if_exists="append",
                                                     index=False)
    con.commit()


INFO_COLS = ["ts", "date", "race_id", "start_time", "runner_no", "horse", "trainer", "driver",
             "comment_text", "comment_updated", "placement_exp", "equip_text", "stats"]


def _info_row(ts, day, race, r, no):
    """Veikkauksen ennen lähtöä antamat tekstitiedot (puuttuvat jälkikäteen haetuista)."""
    from .common import pick
    vals = {"comment_text": r.get("commentText"), "comment_updated": r.get("commentUpdateTime"),
            "placement_exp": r.get("placementExpectations"),
            "equip_text": r.get("equipmentChangesText"),
            "stats": json.dumps(r.get("stats")) if r.get("stats") else None}
    if not any(vals.values()):
        return None
    return {"ts": ts, "date": day.isoformat(), "race_id": pick(race, "race_id"),
            "start_time": race.get("startTime"), "runner_no": no, "horse": pick(r, "horse"),
            "trainer": pick(r, "trainer"), "driver": pick(r, "driver"), **vals}


def snapshot_rows(day, card, race, runners, win_odds, ts):
    from .common import pick
    odds = {}
    for o in win_odds:
        n, v = pick(o, "odds_runner"), pick(o, "odds_value")
        try:
            odds[int(n)] = float(v)
        except (TypeError, ValueError):
            pass
    out = []
    for r in runners:
        no = pick(r, "runner_no")
        try:
            no = int(no)
        except (TypeError, ValueError):
            continue
        out.append({
            "ts": ts, "date": day.isoformat(), "race_id": pick(race, "race_id"),
            "start_time": race.get("startTime"), "runner_no": no,
            "horse": pick(r, "horse"), "scratched": bool(pick(r, "scratched", False)),
            "odds_raw": odds.get(no),
            "bet_pct": json.dumps(r.get("betPercentages") or {}),
            "condition": r.get("condition"),
            "expected_value": json.dumps(r.get("expectedValue")),
            "_info": _info_row(ts, day, race, r, no),
        })
    return out


def drift_for_today(con, day):
    """Ensimmäinen ja viimeisin tallennettu kerroin tänään hevosittain."""
    if not _table_exists(con, "odds_snap"):
        return None
    s = pd.read_sql("SELECT ts, race_id, runner_no, odds_raw FROM odds_snap WHERE date=?",
                    con, params=(day.isoformat(),))
    if s.empty:
        return None
    s = s.dropna(subset=["odds_raw"]).sort_values("ts")
    g = s.groupby(["race_id", "runner_no"])["odds_raw"]
    return pd.DataFrame({"odds_first": g.first(), "n_snap": g.size()}).reset_index()


def cmd_drift(a):
    con = _dbconnect(a.db)
    if not _table_exists(con, "odds_snap"):
        print("Ei vielä kerroinhistoriaa. Se kertyy jokaisella 'live today' -ajolla."); return
    s = pd.read_sql("SELECT * FROM odds_snap", con)
    s["ts"] = pd.to_datetime(s["ts"], utc=True, format="ISO8601")
    s["st"] = pd.to_datetime(s["start_time"], unit="ms", utc=True, errors="coerce")
    s = s[(s["ts"] < s["st"]) & s["odds_raw"].notna() & ~s["scratched"].astype(bool)]
    s = s.sort_values("ts")
    g = s.groupby(["race_id", "runner_no"])
    d = pd.DataFrame({"first": g["odds_raw"].first(), "last": g["odds_raw"].last(),
                      "t_first": g["ts"].first(), "t_last": g["ts"].last(),
                      "st": g["st"].first()}).reset_index()
    d["min_before"] = (d["st"] - d["t_last"]).dt.total_seconds() / 60
    d["span_min"] = (d["t_last"] - d["t_first"]).dt.total_seconds() / 60
    d = d[d["span_min"] >= a.min_span]
    st = pd.read_sql("SELECT race_id, runner_no, position, win_odds FROM starts", con)
    d = d.merge(st, on=["race_id", "runner_no"])
    d = d[d.groupby("race_id")["position"].transform(lambda x: x.notna().any())]
    if d.empty:
        print("Ei vielä tuloksia kerroinhistorian lähdöille. Aja ensin 'live results'."); return
    d["win"] = d["position"] == 1
    inv = 1 / d["last"]
    d["p_last"] = inv / inv.groupby(d["race_id"]).transform("sum")
    d["drift"] = np.log(d["last"] / d["first"])
    d["liike"] = pd.cut(d["drift"], [-9, -0.3, -0.1, 0.1, 0.3, 9],
                        labels=["iso lasku", "lasku", "vakaa", "nousu", "iso nousu"])
    d["ret"] = d["win"] * d["win_odds"] - 1
    t = d.groupby("liike", observed=True).agg(
        n=("win", "size"), voitot=("win", "sum"), odotetut=("p_last", "sum"),
        roi=("ret", "mean"))
    t["A/E"] = t["voitot"] / t["odotetut"]
    t["roi"] = (100 * t["roi"]).round(1)
    print(f"Kerroinliike ensimmäisestä viimeiseen tallennukseen ennen lähtöä "
          f"({d['race_id'].nunique()} lähtöä, väh. {a.min_span} min väli).")
    print("A/E viimeisimpään tallennettuun kertoimeen nähden: > 1 = liike ennustaa enemmän")
    print("kuin viimeinen kerroin jo kertoo. ROI lopullisella kertoimella.\n")
    print(t.round(2).to_string())
    print(f"\nKeskimäärin viimeinen tallennus {d['min_before'].median():.0f} min ennen lähtöä.")
    if len(d) < 3000:
        print("Dataa on vielä vähän; tulos tarkentuu, kun live-ajoja kertyy.")


def cmd_fields(a):
    con = _dbconnect(a.db)
    df = pd.read_sql("SELECT race_id, runner_no, vk_condition, vk_expected, win_odds, "
                     "position, scratched FROM starts", con)
    df = df[~df["scratched"].astype(bool) & df["win_odds"].notna() & df["position"].notna()].copy()
    df["vk_condition"] = pd.to_numeric(df["vk_condition"], errors="coerce")
    df["vk_expected"] = pd.to_numeric(df["vk_expected"], errors="coerce")
    inv = 1 / df["win_odds"]
    df["p"] = inv / inv.groupby(df["race_id"]).transform("sum")
    df["win"] = df["position"] == 1
    # Onko condition lähdön/ravipäivän ominaisuus (radan kunto) vai hevosen?
    full = pd.read_sql("SELECT race_id, date, track, runner_no, vk_condition, scratched "
                       "FROM starts", con)
    full["vk_condition"] = pd.to_numeric(full["vk_condition"], errors="coerce")
    full = full[~full["scratched"].astype(bool) & full["vk_condition"].notna()]
    rr = full.groupby("race_id")["vk_condition"].agg(["nunique", "size", "min", "max"])
    non50 = rr[(rr["min"] != 50) | (rr["max"] != 50)]
    print("ONKO CONDITION RADAN KUNTO?")
    print(f"  Lähtöjä, joissa jollain hevosella muu arvo kuin 50: {len(non50)} / {len(rr)}")
    if len(non50):
        same = (non50["nunique"] == 1).mean()
        print(f"  Niistä lähtöjä, joissa KAIKILLA hevosilla sama arvo: {same:.0%}")
        n_h = full[full["race_id"].isin(non50.index)].assign(
            muu=lambda d: d["vk_condition"] != 50).groupby("race_id")["muu"].sum()
        print(f"  Muun kuin 50:n saaneita hevosia per tällainen lähtö: keskim. {n_h.mean():.1f}, "
              f"mediaani {n_h.median():.0f}")
        dd = full.groupby(["date", "track"])["vk_condition"].nunique()
        print(f"  Ravipäiviä, joilla vain yksi arvo kaikilla hevosilla: {(dd == 1).mean():.0%}")
        print("  -> Jos lähes kaikissa lähdöissä kaikilla on sama arvo, kenttä kuvaa rataa/keliä.")
        print("     Jos arvo poikkeaa vain yhdellä tai kahdella hevosella, se kuvaa hevosta.\n")
    print("Veikkauksen 'condition'-kenttä (arvo, startit, A/E kertoimiin nähden):")
    c = df.groupby(df["vk_condition"].round(0)).agg(n=("win", "size"), voitot=("win", "sum"),
                                                     odotetut=("p", "sum"))
    c["A/E"] = c["voitot"] / c["odotetut"]
    print(c[c["n"] >= 20].round(2).to_string())
    e = df.dropna(subset=["vk_expected"])
    if len(e):
        print(f"\n'expectedValue': {len(e)} riviä, korrelaatio markkinatodennäköisyyteen "
              f"{e['vk_expected'].corr(e['p']):.2f}, voittoon {e['vk_expected'].corr(e['win'].astype(float)):.2f}")
        e = e.assign(q=pd.qcut(e["vk_expected"], 5, duplicates="drop"))
        q = e.groupby("q", observed=True).agg(n=("win", "size"), voitot=("win", "sum"),
                                              odotetut=("p", "sum"))
        q["A/E"] = q["voitot"] / q["odotetut"]
        print(q.round(2).to_string())
    else:
        print("\n'expectedValue' ei ole numeerinen tai puuttuu.")
    if _table_exists(con, "odds_snap"):
        s = pd.read_sql("SELECT race_id, runner_no, condition, expected_value FROM odds_snap",
                        con).drop_duplicates(["race_id", "runner_no"], keep="last")
        m = s.merge(pd.read_sql("SELECT race_id, runner_no, vk_condition FROM starts", con),
                    on=["race_id", "runner_no"])
        m = m.dropna(subset=["condition", "vk_condition"])
        if len(m):
            same = (pd.to_numeric(m["condition"], errors="coerce") == m["vk_condition"]).mean()
            print(f"\nVUOTOTARKISTUS: condition sama ennen lähtöä ja jälkikäteen {same:.0%}:ssa "
                  f"{len(m)} hevosesta.")
            print("Jos selvästi alle 100 %, kenttä muuttuu lähdön jälkeen eikä sitä saa "
                  "käyttää mallissa historiadatasta.")
    print("\nHUOM: jos A/E-erot ovat hyvin suuria (esim. 0,2 vs. 3), kenttä on todennäköisesti")
    print("päivitetty lähdön jälkeen. Tarkista vuototarkistuksesta live-ajojen jälkeen.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["drift", "fields"])
    ap.add_argument("--min-span", type=float, default=30,
                    help="drift: väh. minuutit ensimmäisen ja viimeisen tallennuksen välillä")
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    {"drift": cmd_drift, "fields": cmd_fields}[a.cmd](a)


if __name__ == "__main__":
    main()
