"""Paluu romahduksen jälkeen ("juoksi sairaana?").

    python -m aitoto.sick                 # Suomi
    python -m aitoto.sick --maa SE --tauko 35 --rajat 1.5 2.5 3.5

Tauon jälkeisessä startissa katsotaan hevosen viimeistä starttia ennen taukoa
(prevStarts-historiasta, joten tulevaan ei kurkisteta):
  romahdus    km-aika vähintään RAJA s/km hevosen omaa tasoa hitaampi, ilman laukkaa
              (oma taso = aiempien km-aikojen mediaani samalla lähtötavalla, matka- ja
              ratapäiväkorjattu)
  keskeytys   tulos keskeytys tai hylätty ilman laukkamerkintää
  laukka      laukka viimeisessä startissa
  normaali    muut
Ryhmien A/E kertoimiin nähden: > 1 = markkina aliarvioi, < 1 = yliarvioi.
Vertailuna samat ryhmät ilman taukoa (hevonen jatkoi normaalisti).
"""

import argparse

import numpy as np
import pandas as pd

from . import config as C
from . import model as M
from .common import as_bool, connect as _dbconnect


def prev_history(db):
    con = _dbconnect(db)
    p = pd.read_sql("SELECT horse_id, date, track_abbr, result, distance, km, auto, gallop "
                    "FROM prev_starts", con, parse_dates=["date"])
    p = p.drop_duplicates(["horse_id", "date"]).sort_values(["horse_id", "date"])
    res = p["result"].astype(str).str.lower().str.strip()
    p["res"] = res
    p["trial"] = res.isin(["kl", "ol"])     # koe- ja opetuslähdöt
    p["gallop"] = as_bool(p["gallop"]) | res.str.match(r"^(hpl|hll|hml|hlo)")
    p["auto"] = as_bool(p["auto"])
    p["dnf"] = res.str.match(r"^(kesk|k$|hyl|hrp)") & ~p["gallop"]
    ok = p["km"].notna() & ~p["gallop"] & ~p["trial"]
    p["km_adj"] = np.where(ok, p["km"] - 0.002 * (p["distance"].fillna(2100) - 2100), np.nan)
    p["own"] = p.groupby(["horse_id", "auto"])["km_adj"].transform(
        lambda s: s.shift().rolling(8, min_periods=2).median())
    p["resid"] = p["km_adj"] - p["own"]
    day = p.groupby(["date", "track_abbr"])["resid"].agg(["median", "count"])
    day = day[day["count"] >= 8]["median"].rename("day_eff")
    p = p.join(day, on=["date", "track_abbr"])
    p["resid"] = p["resid"] - p["day_eff"].fillna(0)
    p = p[~p["trial"]]    # kl/ol eivät ole kilpailustartteja
    return p[["horse_id", "date", "res", "gallop", "dnf", "resid"]]


def ae(d, by):
    g = d.groupby(by, observed=True)
    t = pd.DataFrame({"startteja": g.size(), "voittoja": g["win"].sum(),
                      "odotetut": g["p_market"].sum(),
                      "keskikerroin": g["win_odds"].median()})
    t["A/E"] = t["voittoja"] / t["odotetut"]
    t["±95%"] = 1.96 * np.sqrt(t["odotetut"]) / t["odotetut"]
    r = d["win"] * d["win_odds"] - 1
    t["ROI % (1 €)"] = 100 * r.groupby([d[b] for b in ([by] if isinstance(by, str) else by)],
                                        observed=True).mean()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maa", default="FI")
    ap.add_argument("--tauko", type=int, default=35, help="tauko = vähintään näin monta päivää")
    ap.add_argument("--rajat", type=float, nargs="+", default=[1.5, 2.5, 3.5],
                    help="romahdusraja: s/km omaa tasoa hitaampi")
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()

    p = prev_history(a.db)
    print("Tulosmerkinnät aiemmissa starteissa (yleisimmät):",
          ", ".join(f"{k} {v}" for k, v in p["res"].value_counts().head(25).items()))
    print(f"Keskeytys/hylätty ilman laukkaa tunnistettu {int(p['dnf'].sum())} startista.\n")

    df = M.load(a.db, countries=[a.maa])
    df = df[df["known"]].copy()
    left = df[["horse_id", "date"]].reset_index().sort_values("date")
    last = p.rename(columns={"date": "l_date"}).sort_values("l_date")
    m = pd.merge_asof(left, last, left_on="date", right_on="l_date", by="horse_id",
                      allow_exact_matches=False).set_index("index").reindex(df.index)
    df["gap"] = (df["date"] - m["l_date"]).dt.days
    df["l_resid"] = m["resid"]
    df["l_gallop"] = as_bool(m["gallop"])
    df["l_dnf"] = as_bool(m["dnf"])
    df = df[df["gap"].notna() & (df["gap"] > 0)]
    df["tauko"] = np.where(df["gap"] >= a.tauko, f"tauko ≥ {a.tauko} pv", "ei taukoa")
    mid = df["date"].median()                 # historiaa on vain osalta jaksoa -> jaetaan puoliksi
    df["jakso"] = np.where(df["date"] < mid, f"ennen {mid.date()}", f"{mid.date()} alkaen")
    print(f"{a.maa}: {len(df)} starttia, joista tauon jälkeen {int((df['gap'] >= a.tauko).sum())}.")

    for raja in a.rajat:
        col = np.select(
            [df["l_gallop"], df["l_dnf"], df["l_resid"] >= raja, df["l_resid"].isna()],
            ["laukka", "keskeytys/hylätty", "romahdus", "ei km-aikaa"], "normaali")
        df["edellinen"] = pd.Categorical(
            col, ["romahdus", "keskeytys/hylätty", "laukka", "normaali", "ei km-aikaa"])
        print(f"\n===== ROMAHDUSRAJA {raja:g} s/km =====")
        print("Viimeinen startti ennen tätä × tauko (A/E kertoimiin nähden):")
        t = ae(df, ["edellinen", "tauko"])
        print(t.round(3).to_string())
        print("\nToistuuko? Tauon jälkeiset kahdella jaksolla (A/E):")
        s = df[df["gap"] >= a.tauko]
        print(ae(s, ["edellinen", "jakso"])["A/E"].unstack().round(3).to_string())

    # toinen startti romahduksen + tauon jälkeen (raja = keskimmäinen)
    raja = a.rajat[len(a.rajat) // 2]
    ret = df[(df["gap"] >= a.tauko) & (df["l_resid"] >= raja) & ~df["l_gallop"]]
    keys = set(zip(ret["horse_id"], ret["date"]))
    df = df.sort_values(["horse_id", "date"])
    prev_key = list(zip(df["horse_id"], df.groupby("horse_id")["date"].shift()))
    df["toinen"] = [k in keys for k in prev_key]
    s2 = df[df["toinen"]]
    if len(s2):
        w, e = s2["win"].sum(), s2["p_market"].sum()
        print(f"\nToinen startti romahduksen ({raja:g} s/km) ja tauon jälkeen: {len(s2)} starttia, "
              f"A/E {w / e:.3f} (±{1.96 * np.sqrt(e) / e:.3f})")
    ret[["date", "track", "horse", "trainer", "gap", "l_resid", "win_odds", "position"]] \
        .to_csv("sairaus_paluut.csv", index=False)
    print("\nPaluustartit romahduksen jälkeen: sairaus_paluut.csv")
    print("Tulkinta: ero on todellinen, jos 'romahdus + tauko' -rivin A/E poikkeaa 1:stä enemmän")
    print("kuin ±95% ja suunta toistuu molemmilla jaksoilla ja usealla rajalla.")


if __name__ == "__main__":
    main()
