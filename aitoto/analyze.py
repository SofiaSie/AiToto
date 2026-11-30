"""Tekijäanalyysi: tuotto 1 € voittajapanoksella per startti.

Esimerkkejä:
    python -m aitoto.analyze factor track_group
    python -m aitoto.analyze factor barefoot_status --where "breed=='L'"
    python -m aitoto.analyze factor trainer_to --where "trainer_change and starts_with_trainer==1"
    python -m aitoto.analyze combo track_group start_track
    python -m aitoto.analyze combo season keli
    python -m aitoto.analyze entity horse start_track     # hevoset joille lähtörata merkitsee
    python -m aitoto.analyze entity driver month           # kuskit tiettynä aikana vuodesta
    python -m aitoto.analyze scan                          # kaikki tekijät, opetus vs. testi

Opetus/testi: säännöt katsotaan ennen --split-päivää ja tarkistetaan sen jälkeen.
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .common import connect as _dbconnect

SCAN_FACTORS = [
    "odds_band", ["odds_band", "breed"], ["odds_band", "start_type"],
    "layoff_phase", ["layoff_type", "layoff_phase"], ["odds_band", "layoff_phase"],
    ["odds_band", "shoes"], ["odds_band", "cart_status"], ["odds_band", "barefoot_status"],
    "track_group", "open_stretch", "track_canon", "season", "month", "race_type",
    "start_type", "start_track", "keli", "saa", "shoes", "barefoot_status",
    "cart_status", "trainer_change", "shoe_change", "breed", "gender", "horse_age",
    ["track_group", "start_track"], ["race_type", "start_track"],
    ["season", "barefoot_status"], ["saa", "shoes"], ["saa", "breed"], ["track_group", "saa"], ["saa", "start_track"],
    ["track_group", "cart_status"],
]


def load(db_path, where=None):
    df = pd.read_sql("SELECT * FROM starts WHERE playable=1", _dbconnect(db_path),
                     parse_dates=["date"])
    for c in ("open_stretch", "trainer_change", "win", "barefoot_any"):
        if c in df:
            df[c] = df[c].astype(bool)
    if "monte" in df:                       # monté-lähdöt pois oletuksena
        df = df[~df["monte"].astype(bool)]
    if "breed" in df:                       # S-rotu (10 lähtöä otoksessa) pois oletuksena
        df = df[df["breed"].isin(["L", "K"]) | (df.get("country", "FI") != "FI")]
    df["odds_band"] = pd.cut(df["win_odds"], [0, 2, 3, 5, 8, 13, 21, 40, 1e9],
                             labels=["<2", "2-3", "3-5", "5-8", "8-13", "13-21", "21-40", "40+"])
    df["odds_band"] = df["odds_band"].astype(str)
    # Lisätuotto verrattuna saman kerroinluokan hevosiin (poistaa kertoimen vaikutuksen)
    df["ret_vs_odds"] = df["ret"] - df.groupby("odds_band")["ret"].transform("mean")
    if where:
        df = df.query(where, engine="python")
    return df


def summarize(df, cols, min_n):
    g = df.groupby(cols, dropna=True)["ret"]
    out = pd.DataFrame({
        "n": g.size(),
        "voitot": df.groupby(cols, dropna=True)["win"].sum(),
        "roi": g.mean(),
        "ci95": 1.96 * g.std() / np.sqrt(g.size()),
    })
    out["voitto%"] = 100 * out["voitot"] / out["n"]
    out = out[out["n"] >= min_n]
    out["roi_ala"] = out["roi"] - out["ci95"]
    return out.sort_values("roi", ascending=False)


def fmt(t):
    t = t.copy()
    for c in ("roi", "ci95", "roi_ala", "roi_testi"):
        if c in t:
            t[c] = (100 * t[c]).round(1).astype(str) + " %"
    if "voitto%" in t:
        t["voitto%"] = t["voitto%"].round(1)
    return t.to_string()


def cmd_factor(df, cols, a):
    base = df["ret"].mean()
    print(f"Kaikki startit: n={len(df)}, ROI {100*base:.1f} % (vertailutaso)\n")
    train, test = df[df["date"] < a.split], df[df["date"] >= a.split]
    tr = summarize(train, cols, a.min_n)
    te = summarize(test, cols, max(1, a.min_n // 3))
    joined = tr[["n", "voitto%", "roi", "ci95"]].join(
        te[["n", "roi"]].rename(columns={"n": "n_testi", "roi": "roi_testi"}), how="left")
    print(f"Opetus < {a.split.date()}, testi >= {a.split.date()}")
    print(fmt(joined) if not joined.empty else "Ei ryhmiä (laske --min-n)")


def cmd_entity(df, ent, col, a):
    """Missä kuskeissa/hevosissa/valmentajissa tekijä muuttaa eniten voitto-%:a."""
    t = df.groupby([ent, col]).agg(n=("ret", "size"), wins=("win", "sum"), roi=("ret", "mean"))
    t = t[t["n"] >= a.min_n].reset_index()
    t["voitto%"] = 100 * t["wins"] / t["n"]
    tot = df.groupby(ent).agg(n_kaikki=("ret", "size"), wins_kaikki=("win", "sum"))
    t = t.join(tot, on=ent)
    t["voitto%_muut"] = 100 * (t["wins_kaikki"] - t["wins"]) / (t["n_kaikki"] - t["n"]).clip(lower=1)
    t["ero"] = t["voitto%"] - t["voitto%_muut"]
    t = t[(t["n_kaikki"] - t["n"]) >= a.min_n]
    t = t.sort_values("ero", ascending=False).head(a.top)
    t["roi"] = (100 * t["roi"]).round(1).astype(str) + " %"
    print(t[[ent, col, "n", "voitto%", "voitto%_muut", "ero", "roi"]].round(1).to_string(index=False))


def cmd_scan(df, a):
    train, test = df[df["date"] < a.split], df[df["date"] >= a.split]
    base_tr, base_te = train["ret"].mean(), test["ret"].mean()
    print(f"Vertailutaso (kaikki startit): opetus {100*base_tr:.1f} %, testi {100*base_te:.1f} %")
    print(f"Opetus < {a.split.date()} ({len(train)} starttia), testi ({len(test)} starttia)\n")
    rows, tested, sig = [], 0, 0
    for cols in SCAN_FACTORS:
        cols = cols if isinstance(cols, list) else [cols]
        if not all(c in df and df[c].notna().any() for c in cols):
            continue
        tr = summarize(train, cols, a.min_n)
        tested += len(tr)
        sig += int((tr["roi_ala"] > 0).sum())
        te = summarize(test, cols, 1)
        for key, row in tr.iterrows():
            t = te.loc[key] if key in te.index else None
            rows.append({
                "tekijä": " × ".join(cols), "arvo": key, "n": int(row["n"]),
                "roi": 100 * row["roi"],
                "n_testi": int(t["n"]) if t is not None else 0,
                "roi_testi": 100 * t["roi"] if t is not None else np.nan,
            })
    r = pd.DataFrame(rows)
    both = r[(r["roi"] > 0) & (r["roi_testi"] > 0)]
    print(f"Testattu {tested} ryhmää.")
    print(f"  tilastollisesti varmasti voitollisia opetusjaksolla: {sig} (sattumalla ~{tested*0.025:.0f})")
    print(f"  voitollisia (ROI > 0) sekä opetus- että testijaksolla: {len(both)}\n")
    r["ero_testi"] = r["roi_testi"] - 100 * base_te
    print(f"Parhaat {a.top} ryhmää opetusjakson mukaan (ero_testi = testi-ROI miinus vertailutaso):")
    print(r.sort_values("roi", ascending=False).head(a.top).round(1).to_string(index=False))
    print(f"\nRyhmät, jotka ovat parempia kuin vertailutaso molemmilla jaksoilla, parhaat {a.top}:")
    better = r[(r["roi"] > 100 * base_tr) & (r["roi_testi"] > 100 * base_te)]
    print(better.sort_values("ero_testi", ascending=False).head(a.top).round(1).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["factor", "combo", "entity", "scan"])
    ap.add_argument("cols", nargs="*")
    ap.add_argument("--where", help="pandas-ehto, esim. \"track_group=='pitkä'\"")
    ap.add_argument("--min-n", type=int, default=100)
    ap.add_argument("--split", default="2025-07-01", help="opetus/testi-raja")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--db", default=C.DB_PATH)
    ap.add_argument("--vs-odds", action="store_true",
                    help="vertaa saman kerroinluokan hevosiin: onko tekijällä arvoa yli kertoimen")
    a = ap.parse_args()
    a.split = pd.Timestamp(a.split)
    df = load(a.db, a.where)
    if a.vs_odds:
        print("Tuotto verrattuna saman kerroinluokan hevosiin (0 = ei lisäarvoa markkinaan nähden)\n")
        df["ret"] = df["ret_vs_odds"]
    if a.cmd in ("factor", "combo"):
        cmd_factor(df, a.cols, a)
    elif a.cmd == "entity":
        cmd_entity(df, a.cols[0], a.cols[1], a)
    else:
        cmd_scan(df, a)


if __name__ == "__main__":
    main()
