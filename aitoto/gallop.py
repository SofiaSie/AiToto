"""Jyrkät kaarteet / vähäinen kallistus ja laukat.

    python -m aitoto.gallop               # Suomi
    python -m aitoto.gallop --maa SE

Radat: tracks.TIGHT_CURVES (lisää uusia sinne). Kolme kysymystä:
 1. Laukataanko näillä radoilla useammin? (laukka-% radoittain, auto/voltti erikseen)
 2. Laukkaavatko laukkaherkät hevoset (laukka viime 5 startista ≥ 2) näillä radoilla
    vielä enemmän?
 3. Hinnoitteleeko markkina tämän: A/E kertoimiin nähden laukkaherkille ja muille,
    jyrkillä ja muilla radoilla.
Laukka = km-ajan x-merkintä tai hylkäys laukasta (hpl, hll). Maali- ja lähtölaukat
(hml, hlo) eivät liity kaarrejuoksuun, joten ne eivät ole laukkoja tässä.
 4. HEVOSKOHTAINEN: hevonen, joka on laukannut jyrkillä radoilla selvästi useammin kuin
    muilla, seuraavalla jyrkän radan startilla: laukka-% ja A/E.
"""

# Veikkauksen tulosmerkinnät: hll9, hll10 ... = hll + sijoitus -> alkuosa ratkaisee
CURVE_GALLOP_RE = r"^(hpl|hll)"           # lasketaan laukaksi
NOT_CURVE_RE = r"^(hml|hlo)"              # ei kaarrelaukka -> ei lasketa

import argparse

import numpy as np
import pandas as pd

from . import config as C
from . import model as M
from . import tracks
from .common import as_bool, connect as _dbconnect


def history(db, abbr2canon, horse_ids=None):
    con = _dbconnect(db)
    q = "SELECT horse_id, date, track_abbr, result, auto, gallop FROM prev_starts"
    if horse_ids is None:
        p = pd.read_sql(q, con, parse_dates=["date"])
    else:
        keep = set(horse_ids)
        parts = [c[c["horse_id"].isin(keep)]
                 for c in pd.read_sql(q, con, parse_dates=["date"], chunksize=200_000)]
        p = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["horse_id", "date", "track_abbr", "result", "auto", "gallop"])
    p = p.drop_duplicates(["horse_id", "date"]).sort_values(["horse_id", "date"])
    p = p[~p["result"].astype(str).str.lower().str.strip().isin(["kl", "ol"])]   # koe- ja opetuslähdöt pois
    res = p["result"].astype(str).str.lower().str.strip()
    p["gallop"] = ((as_bool(p["gallop"]) | res.str.match(CURVE_GALLOP_RE))
                   & ~res.str.match(NOT_CURVE_RE))
    p["auto"] = as_bool(p["auto"])
    p["rata"] = p["track_abbr"].map(abbr2canon)
    p["tight"] = p["rata"].isin(tracks.TIGHT_CURVES)
    # hevosen oma laukkahistoria ennen starttia: jyrkät radat ja muut erikseen
    for name, mask in (("t", p["tight"]), ("o", ~p["tight"])):
        n = mask.astype(float)
        gl = (p["gallop"] & mask).astype(float)
        p[f"n_{name}"] = n.groupby(p["horse_id"]).cumsum() - n
        p[f"g_{name}"] = gl.groupby(p["horse_id"]).cumsum() - gl
    # laukkaherkkyys ennen starttia: laukat viidessä edellisessä
    p["gal5_before"] = p.groupby("horse_id")["gallop"].transform(
        lambda s: s.astype(float).shift().rolling(5, min_periods=3).sum())
    return p


def tight_feature(df, db, k=3.0):
    """Mallin tekijä: jyrkän radan startissa hevosen oma kaarrelaukkaherkkyys = kutistettu
    laukka-% jyrkillä radoilla miinus laukka-% muilla (vain ennen tätä päivää). Muuten 0."""
    out = pd.Series(0.0, index=df.index)
    on_tight = df["track_canon"].isin(tracks.TIGHT_CURVES)
    if not on_tight.any() or db is None:
        return out
    con = _dbconnect(db)
    if not con.execute("SELECT name FROM sqlite_master WHERE name='prev_starts'").fetchone():
        return out
    abbr2canon = (df.dropna(subset=["track_abbr"])
                  .groupby("track_abbr")["track_canon"].agg(lambda s: s.mode().iat[0]))
    p = history(db, abbr2canon, df.loc[on_tight, "horse_id"].unique())
    if p.empty:
        return out
    p["n_t2"] = p["n_t"] + p["tight"]
    p["g_t2"] = p["g_t"] + (p["gallop"] & p["tight"])
    p["n_o2"] = p["n_o"] + ~p["tight"]
    p["g_o2"] = p["g_o"] + (p["gallop"] & ~p["tight"])
    d = df.loc[on_tight, ["horse_id", "date"]].reset_index().sort_values("date")
    m = pd.merge_asof(d, p[["horse_id", "date", "n_t2", "g_t2", "n_o2", "g_o2"]]
                      .sort_values("date"), on="date", by="horse_id",
                      allow_exact_matches=False).set_index("index")
    ro = (m["g_o2"] / m["n_o2"]).where(m["n_o2"] >= 3)
    ero = (m["g_t2"] + k * ro) / (m["n_t2"] + k) - ro
    out.loc[m.index] = ero.where(m["n_t2"] >= 1).fillna(0).values
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maa", default="FI")
    ap.add_argument("--min-startteja", type=int, default=500)
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    df = M.load(a.db, countries=[a.maa])
    abbr2canon = (df.dropna(subset=["track_abbr"])
                  .loc[~df["special_meeting"].astype(bool)]
                  .groupby("track_abbr")["track_canon"].agg(lambda s: s.mode().iat[0]))
    p = history(a.db, abbr2canon)
    p = p[p["rata"].isin(set(df["track_canon"]))]
    p["jyrkkä"] = np.where(p["rata"].isin(tracks.TIGHT_CURVES), "jyrkät kaarteet", "muut radat")
    p["lähtö"] = np.where(p["auto"], "auto", "voltti")
    print(f"{a.maa}: {len(p)} aiempaa starttia laukkatiedolla. Jyrkät radat: "
          + ", ".join(sorted(tracks.TIGHT_CURVES)))

    # 1. laukka-% ryhmittäin ja radoittain
    t = p.groupby(["jyrkkä", "lähtö"])["gallop"].agg(["mean", "size"])
    t["mean"] *= 100
    print("\n1. LAUKKA-% (osuus starteista, joissa laukka):")
    print(t.rename(columns={"mean": "laukka %", "size": "startteja"}).round(1).to_string())
    r = p.groupby("rata").agg(laukka=("gallop", "mean"), startteja=("gallop", "size"),
                              auto_osuus=("auto", "mean"))
    r = r[r["startteja"] >= a.min_startteja]
    # vakioi lähtötapa: odotettu laukka-% radan auto/voltti-jakaumalla
    base = p.groupby("auto")["gallop"].mean()
    r["odotettu"] = r["auto_osuus"] * base.get(True, np.nan) + (1 - r["auto_osuus"]) * base.get(False, np.nan)
    r["suhde"] = r["laukka"] / r["odotettu"]
    r["jyrkkä"] = ["X" if x in tracks.TIGHT_CURVES else "" for x in r.index]
    r = r.sort_values("suhde", ascending=False)
    print(f"\nRadoittain (väh. {a.min_startteja} starttia). suhde = laukka-% / odotettu "
          "lähtötapajakauman perusteella (1 = keskimääräinen):")
    print((r.assign(laukka=100 * r["laukka"], odotettu=100 * r["odotettu"],
                    auto_osuus=100 * r["auto_osuus"]))
          .round(2).to_string())

    # 2. laukkaherkät hevoset
    p["herkkä"] = np.select([p["gal5_before"] >= 2, p["gal5_before"].notna()],
                            ["laukkaherkkä (≥2/5)", "muut"], "ei historiaa")
    t2 = p[p["herkkä"] != "ei historiaa"].groupby(["herkkä", "jyrkkä"])["gallop"].mean().unstack()
    print("\n2. LAUKKA-% LAUKKAHERKILLÄ JA MUILLA:")
    print((100 * t2).round(1).to_string())
    if {"jyrkät kaarteet", "muut radat"} <= set(t2.columns):
        rr = t2["jyrkät kaarteet"] / t2["muut radat"]
        print("Suhde jyrkät / muut: " + ", ".join(f"{k} {v:.2f}" for k, v in rr.items()))

    # 3. markkinan hinnoittelu
    d = df[df["known"]].copy()
    left = d[["horse_id", "date"]].reset_index().sort_values("date")
    h = p[["horse_id", "date", "gallop"]].sort_values("date").copy()
    h["g5"] = h.groupby("horse_id")["gallop"].transform(
        lambda s: s.astype(float).rolling(5, min_periods=3).sum())
    m = pd.merge_asof(left, h[["horse_id", "date", "g5"]], on="date", by="horse_id",
                      allow_exact_matches=False).set_index("index").reindex(d.index)
    d["herkkä"] = np.select([m["g5"] >= 2, m["g5"].notna()],
                            ["laukkaherkkä (≥2/5)", "muut"], "ei historiaa")
    d["jyrkkä"] = np.where(d["track_canon"].isin(tracks.TIGHT_CURVES),
                           "jyrkät kaarteet", "muut radat")
    g = d.groupby(["herkkä", "jyrkkä"])
    t3 = pd.DataFrame({"startteja": g.size(), "voittoja": g["win"].sum(),
                       "odotetut": g["p_market"].sum()})
    t3["A/E"] = t3["voittoja"] / t3["odotetut"]
    t3["±95%"] = 1.96 * np.sqrt(t3["odotetut"]) / t3["odotetut"]
    print("\n3. MARKKINA (A/E kertoimiin nähden, 1 = hinnoiteltu oikein):")
    print(t3.round(3).to_string())
    mid = d.loc[d["herkkä"] != "ei historiaa", "date"].median()
    d["jakso"] = np.where(d["date"] < mid, f"ennen {mid.date()}", f"{mid.date()} alkaen")
    g = d[d["herkkä"] == "laukkaherkkä (≥2/5)"].groupby(["jyrkkä", "jakso"])
    print("\nLaukkaherkät kahdella jaksolla (A/E):")
    print((g["win"].sum() / g["p_market"].sum()).unstack().round(3).to_string())
    print("\nTulkinta: jos laukkaherkkien A/E jyrkillä radoilla on selvästi alle muiden ratojen")
    print("ja toistuu molemmilla jaksoilla, markkina ei huomioi rataa -> mallin tekijäksi.")
    # 4. hevoskohtainen kaarreongelma
    k = 3.0
    q = p[p["tight"] & (p["n_t"] >= 2) & (p["n_o"] >= 3)].copy()
    rate_o = q["g_o"] / q["n_o"]
    rate_t = (q["g_t"] + k * rate_o) / (q["n_t"] + k)          # kutistettu kohti omaa muuta tasoa
    q["ero"] = rate_t - rate_o
    q["ryhmä"] = pd.cut(q["ero"], [-1, 0.0, 0.10, 0.20, 1],
                        labels=["ei eroa tai parempi", "+0–10 %-yks", "+10–20 %-yks", "yli +20 %-yks"])
    t4 = q.groupby("ryhmä", observed=True).agg(startteja=("gallop", "size"),
                                                laukka_nyt=("gallop", "mean"),
                                                laukka_muualla=("g_o", "sum"))
    t4["laukka_nyt"] *= 100
    sums = q.groupby("ryhmä", observed=True)[["g_o", "n_o"]].sum()
    t4["oma laukka-% muilla radoilla"] = 100 * sums["g_o"] / sums["n_o"]
    if q.empty:
        print("\n4. HEVOSKOHTAINEN: ei jyrkän radan startteja, joilla riittävä historia.")
    print("\n4. HEVOSKOHTAINEN: jyrkän radan startti, ryhmitelty sen mukaan kuinka paljon")
    print("   enemmän hevonen on aiemmin laukannut jyrkillä radoilla kuin muilla:")
    print(t4.drop(columns="laukka_muualla").round(1).to_string())
    # markkina: sama ryhmittely startteihin, joilla kerroin ja tulos
    hist = p[["horse_id", "date", "n_t", "g_t", "n_o", "g_o", "gallop", "tight"]].copy()
    hist["n_t2"] = hist["n_t"] + hist["tight"]
    hist["g_t2"] = hist["g_t"] + (hist["gallop"] & hist["tight"])
    hist["n_o2"] = hist["n_o"] + ~hist["tight"]
    hist["g_o2"] = hist["g_o"] + (hist["gallop"] & ~hist["tight"])
    m = pd.merge_asof(left, hist[["horse_id", "date", "n_t2", "g_t2", "n_o2", "g_o2"]]
                      .sort_values("date"), on="date", by="horse_id",
                      allow_exact_matches=False).set_index("index").reindex(d.index)
    ok = (m["n_t2"] >= 2) & (m["n_o2"] >= 3) & (d["jyrkkä"] == "jyrkät kaarteet")
    ro = m["g_o2"] / m["n_o2"]
    ero = (m["g_t2"] + k * ro) / (m["n_t2"] + k) - ro
    d["kaarreongelma"] = np.where(ok & (ero >= 0.10), "kyllä (≥ +10 %-yks)",
                                  np.where(ok, "ei", "ei historiaa"))
    s4 = d[d["jyrkkä"] == "jyrkät kaarteet"].groupby("kaarreongelma")
    t5 = pd.DataFrame({"startteja": s4.size(), "A/E": s4["win"].sum() / s4["p_market"].sum()})
    t5["±95%"] = 1.96 / np.sqrt(s4["p_market"].sum())
    print("\n   Jyrkän radan startit, markkina (A/E):")
    print(t5.round(3).to_string())
    d["kaarreongelma_jakso"] = d["kaarreongelma"] + " " + d["jakso"]
    s5 = d[(d["jyrkkä"] == "jyrkät kaarteet") & (d["kaarreongelma"] != "ei historiaa")] \
        .groupby(["kaarreongelma", "jakso"])
    print((s5["win"].sum() / s5["p_market"].sum()).unstack().round(3).to_string())
    r.to_csv(f"laukat_radoittain_{a.maa}.csv")
    print(f"Radat: laukat_radoittain_{a.maa}.csv")


if __name__ == "__main__":
    main()
