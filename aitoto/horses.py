"""Hevoskohtainen olosuhdearvio: kengät, kärryt ja sää.

    python -m aitoto.horses backtest                  # säännöt opetusjaksolta, ROI testijaksolla
    python -m aitoto.horses horse --name "Hevosen nimi"

Jokaiselle hevoselle lasketaan opetusjaksolta, miten se suoriutuu eri olosuhteissa
suhteessa omaan tasoonsa:
  - kengät:  kengät vs. kengättä (myös osittain)
  - kärryt:  normikärryt vs. jenkkikärryt
  - sää:     kuiva vs. sateinen (kostea, märkä, suojasää)

Mittarina on kolmen joukkoon pääsy (top 3) verrattuna kertoimien perusteella
odotettuun (Harvillen kaava). Top 3 -tieto antaa kolme kertaa enemmän signaalia kuin
pelkät voitot, mikä on tärkeää, koska hevosella on vähän startteja.

Hevosen olosuhdetaso tasoitetaan kohti "hevosen oma taso × olosuhteen yleinen
vaikutus". Muutama huono startti ei siis vielä leimaa hevosta, vaan vasta toistuva
ero. Säädä tasoitusta valinnalla --k (oletus 2 odotettua top 3 -sijaa).
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .common import connect as _dbconnect

DIMS = {
    "kengät": "c_shoes",
    "kärryt": "c_cart",
    "sää": "c_saa",
}


def harville_top3(p):
    """Top 3 -todennäköisyys jokaiselle hevoselle voittotodennäköisyyksistä."""
    p = np.clip(np.nan_to_num(np.asarray(p, float)), 0, 0.98)   # 1 hevosen lähtö ym.
    q = 1 - p
    s = p / q
    p2 = p * (s.sum() - s)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (p[:, None] * p[None, :]) / (q[:, None] * (1 - p[:, None] - p[None, :]))
    np.fill_diagonal(m, 0)
    m = np.nan_to_num(m, nan=0.0, posinf=0.0)
    p3 = p * (m.sum() - m.sum(1) - m.sum(0))
    return np.clip(p + p2 + p3, 0, 1)


def load(db):
    df = pd.read_sql("SELECT * FROM starts WHERE playable=1", _dbconnect(db),
                     parse_dates=["date"])
    if "monte" in df:
        df = df[~df["monte"].astype(bool)]
    df = df[df["breed"].isin(["L", "K"])].copy()
    df["win"] = df["win"].astype(bool)
    df["top3"] = df["position"] <= 3
    df["e3"] = 0.0
    for _, idx in df.groupby("race_id").indices.items():
        df.iloc[idx, df.columns.get_loc("e3")] = harville_top3(df["p_market"].values[idx])
    # olosuhteet
    df["c_shoes"] = np.where(df["shoes"].isna(), None,
                             np.where(df["barefoot_any"].astype(bool), "kengättä", "kengät"))
    ac = pd.to_numeric(df["american_cart"], errors="coerce")
    df["c_cart"] = np.where(ac.isna(), None, np.where(ac == 1, "jenkit", "normikärryt"))
    if "saa" in df:
        df["c_saa"] = df["saa"].map({"kuiva": "kuiva", "kostea": "sateinen",
                                     "märkä": "sateinen", "suojasää": "sateinen"})
    else:
        df["c_saa"] = None
    return df


def horse_condition_table(tr, k):
    """Hevonen × olosuhde: suhteellinen taso opetusjaksolta (1,0 = oma normaali)."""
    tot_ratio = tr["top3"].sum() / tr["e3"].sum()
    base = tr.groupby("horse_id").agg(T=("top3", "sum"), E=("e3", "sum"), n=("top3", "size"))
    base["base"] = (base["T"] + k * tot_ratio) / (base["E"] + k)
    out = []
    pops = {}
    for dim, col in DIMS.items():
        d = tr[tr[col].notna()]
        if d.empty:
            continue
        pop = d.groupby(col).apply(lambda x: x["top3"].sum() / x["e3"].sum() / tot_ratio,
                                   include_groups=False)
        pops[dim] = pop
        g = d.groupby(["horse_id", col]).agg(T=("top3", "sum"), E=("e3", "sum"),
                                             n=("top3", "size")).reset_index()
        g = g.join(base["base"], on="horse_id")
        g["pop"] = g[col].map(pop)
        g["level"] = (g["T"] + k * g["base"] * g["pop"]) / (g["E"] + k)
        g["rel"] = g["level"] / g["base"]
        g = g.rename(columns={col: "arvo"})
        g["olosuhde"] = dim
        out.append(g)
    t = pd.concat(out) if out else pd.DataFrame()
    return t, base, pops


def flag_starts(te, table, a):
    """Merkitse testistartit, joissa hevonen on opetusjakson perusteella huonossa/hyvässä olosuhteessa."""
    te = te.copy()
    te["under"] = False
    te["over"] = False
    te["under_why"] = ""
    for dim, col in DIMS.items():
        t = table[table["olosuhde"] == dim][["horse_id", "arvo", "rel", "n"]]
        if t.empty:
            continue
        m = te[["horse_id", col]].reset_index().merge(
            t, left_on=["horse_id", col], right_on=["horse_id", "arvo"], how="left"
        ).set_index("index")
        ok_n = m["n"] >= a.min_starts
        u = ok_n & (m["rel"] < a.under)
        o = ok_n & (m["rel"] > a.over)
        te.loc[u[u].index, "under"] = True
        te.loc[u[u].index, "under_why"] += dim + " "
        te.loc[o[o].index, "over"] = True
    return te


def summary(name, d):
    if len(d) == 0:
        return {"sääntö": name, "n": 0}
    r = d["ret"]
    return {"sääntö": name, "n": len(d), "voitot": int(d["win"].sum()),
            "A/E voitto": d["win"].sum() / d["p_market"].sum(),
            "A/E top3": d["top3"].sum() / d["e3"].sum(),
            "ROI": 100 * r.mean(), "±95%": 100 * 1.96 * r.std() / np.sqrt(len(d)),
            "tulos €": r.sum()}


def cmd_backtest(df, a):
    sp = pd.Timestamp(a.split)
    tr, te = df[df["date"] < sp], df[df["date"] >= sp]
    table, base, pops = horse_condition_table(tr, a.k)
    print(f"Opetus < {sp.date()} | testi {sp.date()} – {te['date'].max().date()}")
    print("Olosuhteiden yleinen vaikutus opetusjaksolla (top 3 suhteessa odotettuun, 1,00 = normaali):")
    for dim, pop in pops.items():
        print(f"  {dim}: " + ", ".join(f"{k} {v:.2f}" for k, v in pop.items()))
    print(f"\nHevonen alisuorittaa olosuhteessa, jos sen taso siinä < {a.under} × oma taso "
          f"(vähintään {a.min_starts} starttia olosuhteessa opetusjaksolla).")
    print(f"Ylisuorittaa, jos > {a.over} × oma taso.\n")
    te = flag_starts(te, table, a)

    # valmentajat opetusjaksolta
    tt = tr.groupby("trainer").agg(n=("win", "size"), w=("win", "sum"), e=("p_market", "sum"))
    tt["ae"] = (tt["w"] + 3) / (tt["e"] + 3)
    good = set(tt.index[(tt["n"] >= a.min_n) & (tt["ae"] >= a.min_ae)])
    is_good = te["trainer"].isin(good)
    odds_ok = te["win_odds"].between(a.min_odds, a.max_odds)
    U, O = te["under"], te["over"]

    rows = [
        summary("Kaikki startit (vertailu)", te),
        summary("Alisuoritusstartit pois", te[~U]),
        summary("  pois jätetyt (alisuoritus)", te[U]),
        summary("  ylisuoritusolosuhteessa", te[O & ~U]),
    ]
    for dim in DIMS:
        rows.append(summary(f"    alisuoritus: {dim}", te[te["under_why"].str.contains(dim)]))
    rows += [
        summary(f"Hyvät valmentajat ({len(good)} kpl)", te[is_good]),
        summary("  + alisuoritusstartit pois", te[is_good & ~U]),
        summary(f"  + kerroin {a.min_odds}–{a.max_odds}", te[is_good & ~U & odds_ok]),
        summary("  + vain ylisuoritusolosuhde", te[is_good & ~U & O]),
        summary(f"Kaikki, ylisuoritus + kerroin {a.min_odds}–{a.max_odds}", te[O & ~U & odds_ok]),
    ]
    o = pd.DataFrame(rows).set_index("sääntö")
    print("TESTIJAKSO, 1 € voittajapanos per startti:")
    print(o.round({"A/E voitto": 2, "A/E top3": 2, "ROI": 1, "±95%": 1, "tulos €": 0}).to_string())
    print("\nJos ROI-ero kahden rivin välillä on pienempi kuin ±95%, ero voi olla sattumaa.")
    print("A/E top3 kertoo, toimiiko arvio ylipäätään (1,00 = ei eroa kertoimiin).")

    names = tr.drop_duplicates("horse_id").set_index("horse_id")["horse"]
    t = table[table["n"] >= a.min_starts].copy()
    t["horse"] = t["horse_id"].map(names)
    t = t[["horse", "olosuhde", "arvo", "n", "T", "E", "rel"]].rename(
        columns={"T": "top3", "E": "odotettu top3", "rel": "suhde omaan tasoon"})
    t.sort_values("suhde omaan tasoon").to_csv("hevoset_olosuhteet.csv", index=False)
    te[U | O][["date", "track", "race_no", "horse", "trainer", "c_shoes", "c_cart", "c_saa",
               "under", "under_why", "over", "win_odds", "position", "ret"]] \
        .sort_values("date").to_csv("hevoset_merkityt_startit.csv", index=False)
    print("\nHevosten olosuhdetasot: hevoset_olosuhteet.csv")
    print("Testijakson merkityt startit: hevoset_merkityt_startit.csv")


def cmd_horse(df, a):
    d = df[df["horse"].str.lower() == (a.name or "").lower()]
    if d.empty:
        cand = df.loc[df["horse"].str.contains(a.name or "", case=False, na=False), "horse"]
        print(f"Hevosta '{a.name}' ei löytynyt. Ehdokkaita: {', '.join(sorted(set(cand))[:10])}")
        return
    print(f"=== {d['horse'].iat[0]} ({len(d)} starttia) ===")
    for dim, col in DIMS.items():
        g = d.groupby(col).agg(n=("top3", "size"), top3=("top3", "sum"),
                               odotettu=("e3", "sum"), voitot=("win", "sum"),
                               roi=("ret", "mean"))
        if g.empty:
            continue
        g["top3/odotettu"] = (g["top3"] / g["odotettu"]).round(2)
        g["odotettu"] = g["odotettu"].round(1)
        g["roi"] = (100 * g["roi"]).round(1).astype(str) + " %"
        print(f"\n{dim}:")
        print(g.to_string())
    cols = ["date", "track", "trainer", "c_shoes", "c_cart", "c_saa", "win_odds", "position"]
    print("\nStartit:")
    print(d.sort_values("date")[cols].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backtest", "horse"])
    ap.add_argument("--name")
    ap.add_argument("--split", default="2025-07-01")
    ap.add_argument("--k", type=float, default=2.0, help="tasoitus (odotettuja top3-sijoja)")
    ap.add_argument("--min-starts", type=int, default=3,
                    help="vähimmäisstartit olosuhteessa opetusjaksolla")
    ap.add_argument("--under", type=float, default=0.75)
    ap.add_argument("--over", type=float, default=1.25)
    ap.add_argument("--min-n", type=int, default=100, help="valmentajan vähimmäisstartit")
    ap.add_argument("--min-ae", type=float, default=1.10)
    ap.add_argument("--min-odds", type=float, default=2.0)
    ap.add_argument("--max-odds", type=float, default=15.0)
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    df = load(a.db)
    {"backtest": cmd_backtest, "horse": cmd_horse}[a.cmd](df, a)


if __name__ == "__main__":
    main()
