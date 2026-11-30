"""Valmentaja-analyysit: tauot, valmentajavaihdokset ja valmentajalistat.

    python -m aitoto.trainers list               # parhaat ja huonoimmat valmentajat
    python -m aitoto.trainers layoff             # kuka saa hevosen kuntoon tauon jälkeen
    python -m aitoto.trainers change             # vaihdokset huonolta hyvälle jne.
    python -m aitoto.trainers backtest           # säännöt opetusjaksolta, ROI testijaksolla
    python -m aitoto.trainers trainer --name "Matias Salo"   # yhden valmentajan luvut

Mittari A/E (actual / expected): toteutuneet voitot jaettuna markkinan odottamilla
voitoilla (kertoimista laskettu todennäköisyys). 1,00 = hevoset voittavat juuri niin
usein kuin kertoimet ennustavat. 1,20 = 20 % useammin kuin pelaajat odottavat, eli
valmentaja on aliarvostettu. Tämä on parempi mittari kuin pelkkä voitto-%,
koska se huomioi, millaisia hevosia valmentajalla on.

Pienillä otoksilla A/E heiluu paljon, joten se tasoitetaan kohti 1,00:aa
(lisätään --prior verran "odotettuja" voittoja molemmille puolille). Tauon jälkeiset
A/E:t tasoitetaan kohti valmentajan omaa normaalitasoa (--layoff-prior).
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .common import connect as _dbconnect


def load(db):
    df = pd.read_sql("SELECT * FROM starts WHERE playable=1", _dbconnect(db),
                     parse_dates=["date"])
    df = df[~df["monte"].astype(bool)] if "monte" in df else df
    df["win"] = df["win"].astype(bool)
    df["trainer_change"] = df["trainer_change"].astype(bool)
    return df


def ae(w, e, prior):
    return (w + prior) / (e + prior)


def stats(g, prior):
    out = g.agg(n=("win", "size"), voitot=("win", "sum"), odotetut=("p_market", "sum"),
                roi=("ret", "mean"))
    out["A/E"] = ae(out["voitot"], out["odotetut"], prior)
    out["roi"] = 100 * out["roi"]
    return out


def fmt(t):
    t = t.copy()
    for c in t.columns:
        if c.startswith("A/E"):
            t[c] = t[c].round(2)
        elif c.startswith("roi"):
            t[c] = t[c].round(1).astype(str) + " %"
        elif c.startswith("odotetut"):
            t[c] = t[c].round(1)
    return t.to_string()


def quality(ae_val, n, min_n):
    if pd.isna(ae_val) or pd.isna(n) or n < min_n:
        return "vähän dataa"
    if ae_val >= 1.10:
        return "hyvä"
    if ae_val <= 0.85:
        return "huono"
    return "keski"


def cmd_list(df, a):
    if a.split:
        return cmd_list_split(df, a)
    t = stats(df.groupby("trainer"), a.prior)
    t["pelaajien suosio"] = (100 * t["odotetut"] / t["n"]).round(1)   # keskim. voittotod. %
    t = t[t["n"] >= a.min_n]
    print(f"Valmentajia, joilla vähintään {a.min_n} starttia: {len(t)}\n")
    print("PARHAAT (A/E: voittavat useammin kuin kertoimet ennustavat):")
    print(fmt(t.sort_values("A/E", ascending=False).head(a.top)))
    print("\nHUONOIMMAT:")
    print(fmt(t.sort_values("A/E").head(a.top)))
    print("\n'pelaajien suosio' = hevosten keskimääräinen voittotodennäköisyys kertoimista (%).")
    print("Matala suosio + korkea A/E = tuntemattomampi mutta hyvä valmentaja.")


def cmd_list_split(df, a):
    """Onko valmentajan taito pysyvää? A/E opetusjaksolla vs. testijaksolla."""
    sp = pd.Timestamp(a.split)
    tr = stats(df[df["date"] < sp].groupby("trainer"), a.prior)
    te = stats(df[df["date"] >= sp].groupby("trainer"), a.prior)
    t = tr[["n", "A/E", "roi"]].merge(te[["n", "voitot", "odotetut", "A/E", "roi"]],
                                      left_index=True, right_index=True,
                                      suffixes=("", "_testi"))
    t = t[(t["n"] >= a.min_n) & (t["n_testi"] >= a.min_n // 2)]
    print(f"Opetus < {sp.date()}, testi sen jälkeen. Valmentajia molemmilla jaksoilla: {len(t)}")
    r = t["A/E"].corr(t["A/E_testi"])
    print(f"Korrelaatio opetus-A/E vs. testi-A/E: {r:.2f} "
          "(0 = ei pysyvää taitoa, > 0,3 = selvä pysyvä ero)\n")
    t["ryhmä"] = pd.qcut(t["A/E"], 5, labels=["huonoin 20 %", "2.", "3.", "4.", "paras 20 %"])
    g = t.groupby("ryhmä", observed=True)
    q = pd.DataFrame({"valmentajia": g.size(), "A/E opetus": g["A/E"].mean(),
                      "testi voitot": g["voitot"].sum(), "testi odotetut": g["odotetut"].sum()})
    q["A/E testi"] = q["testi voitot"] / q["testi odotetut"]
    print("Valmentajat jaettu viidenneksiin OPETUSjakson A/E:n mukaan, tulos TESTIjaksolla:")
    print(q.round(2).to_string())
    print(f"\nOpetusjakson parhaat {a.top} ja miten heille kävi testijaksolla:")
    print(fmt(t.sort_values("A/E", ascending=False).drop(columns="ryhmä").head(a.top)))
    print(f"\nOpetusjakson huonoimmat {a.top}:")
    print(fmt(t.sort_values("A/E").drop(columns="ryhmä").head(a.top)))


def layoff_table(d, a):
    """Valmentajakohtainen taukoprofiili annetusta datasta."""
    d = d[d["layoff_phase"].notna()]
    piv = {}
    for ph in ("1. tauon jälkeen", "2. tauon jälkeen", "3. tauon jälkeen", "normaali"):
        piv[ph] = stats(d[d["layoff_phase"] == ph].groupby("trainer"), a.prior)
    t = pd.DataFrame({
        "n_1": piv["1. tauon jälkeen"]["n"],
        "A/E_1": piv["1. tauon jälkeen"]["A/E"],
        "roi_1": piv["1. tauon jälkeen"]["roi"],
        "n_2": piv["2. tauon jälkeen"]["n"],
        "A/E_2": piv["2. tauon jälkeen"]["A/E"],
        "A/E_3": piv["3. tauon jälkeen"]["A/E"],
        "n_norm": piv["normaali"]["n"],
        "A/E_norm": piv["normaali"]["A/E"],
    })
    t = t[(t["n_1"] >= a.min_layoff) & (t["n_norm"] >= a.min_n)]
    # Tauon jälkeiset A/E:t tasoitetaan kohti valmentajan omaa normaalitasoa:
    # pieni otos ei riitä erottamaan valmentajaa omasta tasostaan.
    k = a.layoff_prior
    for ph, col in (("1. tauon jälkeen", "A/E_1"), ("2. tauon jälkeen", "A/E_2"),
                    ("3. tauon jälkeen", "A/E_3")):
        p = piv[ph].reindex(t.index)
        t[col] = (p["voitot"] + k * t["A/E_norm"]) / (p["odotetut"] + k)
    t["ero_1"] = t["A/E_1"] - t["A/E_norm"]

    def profile(r):
        if r["A/E_1"] >= r["A/E_norm"] * 1.1:
            return "parempi tauon jälkeen"
        if r["A/E_1"] >= r["A/E_norm"] * 0.9:
            return "normaali heti"
        if not pd.isna(r["A/E_2"]) and r["A/E_2"] >= r["A/E_norm"] * 0.9:
            return "tarvitsee 1 startin"
        if not pd.isna(r["A/E_3"]) and r["A/E_3"] >= r["A/E_norm"] * 0.9:
            return "tarvitsee 2 starttia"
        return "heikko tauon jälkeen"
    t["profiili"] = t.apply(profile, axis=1) if len(t) else []
    return t


SKIP_PHASES = {
    "parempi tauon jälkeen": 0, "normaali heti": 0, "tarvitsee 1 startin": 1,
    "tarvitsee 2 starttia": 2, "heikko tauon jälkeen": 3,
}


def cmd_backtest(df, a):
    """Säännöt opetusjaksolta, tuotto testijaksolla.

    1) hyvät valmentajat = opetusjakson A/E normaaleista starteista
    2) tauon jälkeen pois ne startit, joissa valmentajan hevonen ei opetusjakson
       perusteella ole vielä valmis (taukoprofiili)
    3) valmentajavaihdoksen jälkeiset ensimmäiset startit pois
    """
    sp = pd.Timestamp(a.split)
    df = df.sort_values(["horse_id", "date", "race_no"]).copy()
    df["change_block"] = df["trainer_change"].astype(int).groupby(df["horse_id"]).cumsum()
    df["after_change"] = (df["change_block"] > 0) & (df["starts_with_trainer"] <= a.skip_change)
    df["phase_no"] = df["start_after_layoff"].where(df["start_after_layoff"] <= 3, 0).fillna(0)
    tr, te = df[df["date"] < sp], df[df["date"] >= sp].copy()

    # 1) valmentajan taso vain "puhtaista" starteista (ei tauon/vaihdon alkua)
    clean = tr[(tr["layoff_phase"] == "normaali") & ~tr["after_change"]]
    lvl = stats(clean.groupby("trainer"), a.prior)
    lvl = lvl[lvl["n"] >= a.min_n]
    good = set(lvl.index[lvl["A/E"] >= a.min_ae])
    bad = set(lvl.index[lvl["A/E"] <= a.max_ae_bad])

    # 2) taukoprofiilit opetusjaksolta; muille yleinen sääntö opetusjakson perusteella
    prof = layoff_table(tr, a)
    skip = prof["profiili"].map(SKIP_PHASES).to_dict()
    gen = stats(tr[tr["layoff_phase"].notna()].groupby("layoff_phase"), a.prior)["A/E"]
    default_skip = 0
    for i, ph in enumerate(("1. tauon jälkeen", "2. tauon jälkeen", "3. tauon jälkeen"), 1):
        if gen.get(ph, 1) < a.ready_ae:
            default_skip = i
        else:
            break
    te["skip_n"] = te["trainer"].map(skip).fillna(default_skip)
    te["not_ready"] = (te["phase_no"] > 0) & (te["phase_no"] <= te["skip_n"])
    if a.no_layoff:
        te["not_ready"] = False

    print(f"Opetus < {sp.date()} | testi {sp.date()} – {te['date'].max().date()}")
    print(f"Hyviä valmentajia (A/E ≥ {a.min_ae} puhtaista starteista, n ≥ {a.min_n}): {len(good)}")
    print(f"Huonoja valmentajia (A/E ≤ {a.max_ae_bad}): {len(bad)}")
    print(f"Taukoprofiili opetusjaksolta {len(prof)} valmentajalle; muille ohitetaan "
          f"{default_skip} ensimmäistä starttia tauon jälkeen (yleinen taso opetusjaksolla).")
    print(f"Valmentajavaihdoksen jälkeen ohitetaan {a.skip_change} ensimmäistä starttia.\n")

    is_good = te["trainer"].isin(good)
    odds_ok = te["win_odds"].between(a.min_odds, a.max_odds)
    rows = [
        ("Kaikki startit (vertailu)", te),
        ("Hyvät valmentajat", te[is_good]),
        ("  + tauon 'ei valmis' -startit pois", te[is_good & ~te["not_ready"]]),
        ("  + vaihdon jälkeiset pois", te[is_good & ~te["not_ready"] & ~te["after_change"]]),
        (f"  + kerroin {a.min_odds}–{a.max_odds}",
         te[is_good & ~te["not_ready"] & ~te["after_change"] & odds_ok]),
        ("Pois jätetyt: hyvien 'ei valmis' -startit", te[is_good & te["not_ready"]]),
        ("Pois jätetyt: hyvien vaihdon jälkeiset", te[is_good & te["after_change"]]),
        ("Kaikki 'ei valmis' -startit (kaikki valmentajat)", te[te["not_ready"]]),
        ("Huonot valmentajat (vältettävät)", te[te["trainer"].isin(bad)]),
    ]
    out = []
    for name, d in rows:
        n = len(d)
        if n == 0:
            out.append({"sääntö": name, "n": 0}); continue
        r = d["ret"]
        out.append({"sääntö": name, "n": n, "voitot": int(d["win"].sum()),
                    "A/E": ae(d["win"].sum(), d["p_market"].sum(), 0),
                    "ROI": 100 * r.mean(), "±95%": 100 * 1.96 * r.std() / np.sqrt(n),
                    "panos €": n, "tulos €": r.sum()})
    o = pd.DataFrame(out).set_index("sääntö")
    print("TESTIJAKSO, 1 € voittajapanos per startti:")
    print(o.round({"A/E": 2, "ROI": 1, "±95%": 1, "tulos €": 0}).to_string())
    print("\nJos ROI-ero kahden rivin välillä on pienempi kuin ±95%, ero voi olla sattumaa.")
    # Valmentajakohtainen erittely: hyvät valmentajat
    def per(d):
        g = d.groupby("trainer")
        return pd.DataFrame({"n": g.size(), "voitot": g["win"].sum(),
                             "A/E": g["win"].sum() / g["p_market"].sum(),
                             "roi": 100 * g["ret"].mean()})
    allg = per(te[is_good])
    kept = per(te[is_good & ~te["not_ready"] & ~te["after_change"] & odds_ok])
    nr = per(te[is_good & te["not_ready"]])
    tab = pd.DataFrame({
        "A/E opetus": lvl["A/E"].reindex(allg.index),
        "taukoprofiili": prof["profiili"].reindex(allg.index).fillna(
            f"(yleinen: ohita {default_skip})"),
        "n testi": allg["n"], "A/E testi": allg["A/E"], "roi testi": allg["roi"],
        "n valitut": kept["n"], "roi valitut": kept["roi"],
        "n ei valmis": nr["n"], "roi ei valmis": nr["roi"],
    }).sort_values("A/E opetus", ascending=False)
    print("\nHYVÄT VALMENTAJAT TESTIJAKSOLLA ('valitut' = kaikki säännöt + kerroinrajaus):")
    print(fmt(tab.fillna({"n valitut": 0, "n ei valmis": 0})))
    tab.to_csv("backtest_valmentajat.csv")
    print("Taulukko: backtest_valmentajat.csv")
    if a.trainer:
        trainer_detail(df, a.trainer, sp, a)

    sel = te[is_good & ~te["not_ready"] & ~te["after_change"]]
    sel[["date", "track", "race_no", "horse", "trainer", "win_odds", "position", "ret"]] \
        .to_csv("backtest_pelit.csv", index=False)
    print("Valitut pelit: backtest_pelit.csv")


def trainer_detail(df, name, sp, a):
    """Yhden valmentajan kaikki luvut opetus- ja testijaksolla."""
    d = df[df["trainer"].str.lower() == name.lower()].copy()
    if d.empty:
        cand = sorted(set(df.loc[df["trainer"].str.contains(name.split()[-1], case=False,
                                                              na=False), "trainer"]))
        print(f"\nValmentajaa '{name}' ei löytynyt. Ehdokkaita: {', '.join(cand[:10])}")
        return
    d["jakso"] = np.where(d["date"] < sp, "opetus", "testi")
    d["vaihe"] = d["layoff_phase"].fillna("ei historiaa")
    print(f"\n=== {d['trainer'].iat[0]} ===")
    print(fmt(stats(d.groupby(["jakso"]), 0)))
    print("\nTauon mukaan:")
    print(fmt(stats(d.groupby(["vaihe", "jakso"]), 0)))
    if "layoff_type" in d:
        print("\n1. startti tauon jälkeen, taukotyypeittäin:")
        print(fmt(stats(d[d["vaihe"] == "1. tauon jälkeen"].groupby(["layoff_type"]), 0)))
    print("\nKerroinluokittain:")
    d["kerroin"] = pd.cut(d["win_odds"], [0, 2, 4, 8, 15, 30, 1e9],
                          labels=["<2", "2-4", "4-8", "8-15", "15-30", "30+"])
    print(fmt(stats(d.groupby(["kerroin"], observed=True), 0)))


def cmd_trainer(df, a):
    if not a.name:
        print("Anna nimi: python -m aitoto.trainers trainer --name \"Matias Salo\""); return
    trainer_detail(df, a.name, pd.Timestamp(a.split or "2025-07-01"), a)


def cmd_layoff(df, a):
    d = df[df["layoff_phase"].notna()]
    print(f"Tauko = yli {C.LAYOFF_DAYS} päivää edellisestä startista.\n")
    print("KAIKKI VALMENTAJAT YHTEENSÄ:")
    print(fmt(stats(d.groupby(["layoff_phase"]), a.prior)))
    print()
    print(fmt(stats(d[d["layoff_phase"] != "normaali"].groupby(
        ["layoff_type", "layoff_phase"]), a.prior)))

    t = layoff_table(d, a)
    print(f"\nValmentajia, joilla vähintään {a.min_layoff} starttia tauon jälkeen: {len(t)}")
    print("Profiilien jakauma:", t["profiili"].value_counts().to_dict())
    cols = ["profiili", "n_1", "A/E_1", "roi_1", "n_2", "A/E_2", "A/E_3", "n_norm", "A/E_norm"]
    print(f"\nPARHAAT TAUON JÄLKEEN (1. startti vs. oma normaali taso):")
    print(fmt(t.sort_values("ero_1", ascending=False)[cols].head(a.top)))
    print(f"\nHUONOIMMAT TAUON JÄLKEEN:")
    print(fmt(t.sort_values("ero_1")[cols].head(a.top)))
    t.to_csv("valmentajat_tauko.csv")
    print("\nKoko lista: valmentajat_tauko.csv")


def cmd_change(df, a):
    ch = df[df["trainer_change"]].copy()
    ch["from_q"] = [quality(x, n, a.min_n) for x, n in zip(ch["from_ae"], ch["from_n"])]
    ch["to_q"] = [quality(x, n, a.min_n) for x, n in zip(ch["t_ae"], ch["t_n"])]
    # vaihdon jälkeiset startit samalla valmentajalla
    key = ch[["horse_id", "date", "from_q", "to_q"]].rename(columns={"date": "change_date"})
    after = df.merge(key, on="horse_id")
    after = after[(after["date"] >= after["change_date"])
                  & (after["starts_with_trainer"] <= 3)]
    after = after.sort_values("change_date").drop_duplicates(
        ["horse_id", "date", "race_id"], keep="last")
    after["startti"] = after["starts_with_trainer"].astype(int)
    print(f"Valmentajavaihdoksia: {len(ch)}. Valmentajan taso arvioitu vaihtohetkellä "
          f"aiemmista starteista (hyvä A/E ≥ 1,10, huono ≤ 0,85, vähintään {a.min_n} starttia).\n")
    print("Vaihdon jälkeiset 3 starttia, edellinen → uusi valmentaja:")
    t = stats(after.groupby(["from_q", "to_q"]), a.prior)
    print(fmt(t[t["n"] >= 20].sort_values("A/E", ascending=False)))
    print("\nHuono → hyvä, startti kerrallaan:")
    hh = after[(after["from_q"] == "huono") & (after["to_q"] == "hyvä")]
    print(fmt(stats(hh.groupby("startti"), a.prior)) if len(hh) else "ei tapauksia")
    print("\nVertailu: kaikki muut startit:", end=" ")
    s = stats(df.assign(k=1).groupby("k"), a.prior).iloc[0]
    print(f"A/E {s['A/E']:.2f}, ROI {s['roi']:.1f} %")

    print(f"\nValmentajat, joille siirtyy hevosia ja jotka parantavat niitä eniten "
          f"(vähintään {a.min_change} vaihdosta):")
    tt = stats(after.groupby("trainer"), a.prior)      # trainer = uusi valmentaja
    tt["vaihtoja"] = after.groupby("trainer")["horse_id"].nunique()
    tt.index.name = "uusi valmentaja"
    tt = tt[tt["vaihtoja"] >= a.min_change]
    print(fmt(tt.sort_values("A/E", ascending=False).head(a.top)))
    ch[["date", "horse", "trainer_from", "from_q", "trainer_to", "to_q", "win_odds",
        "position"]].sort_values("date").to_csv("valmentajavaihdokset.csv", index=False)
    print("\nKaikki vaihdokset: valmentajavaihdokset.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "layoff", "change", "backtest", "trainer"])
    ap.add_argument("--min-n", type=int, default=100, help="vähimmäisstartit valmentajalle")
    ap.add_argument("--min-layoff", type=int, default=15,
                    help="vähimmäismäärä tauon jälkeisiä startteja valmentajalle")
    ap.add_argument("--min-change", type=int, default=5)
    ap.add_argument("--prior", type=float, default=3.0, help="A/E-tasoitus")
    ap.add_argument("--layoff-prior", type=float, default=5.0,
                    help="tauon jälkeisen A/E:n tasoitus kohti valmentajan normaalitasoa")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--split", help="opetus/testi-raja, esim. 2025-07-01")
    ap.add_argument("--min-ae", type=float, default=1.10, help="backtest: hyvän valmentajan raja")
    ap.add_argument("--max-ae-bad", type=float, default=0.80, help="backtest: huonon raja")
    ap.add_argument("--skip-change", type=int, default=2,
                    help="backtest: ohitettavat startit valmentajavaihdoksen jälkeen")
    ap.add_argument("--ready-ae", type=float, default=0.95,
                    help="backtest: tauon jälkeinen A/E, jota pienempi = ei valmis")
    ap.add_argument("--maa", help="rajaa maahan: FI, SE tai FR")
    ap.add_argument("--name", help="trainer: valmentajan nimi")
    ap.add_argument("--no-layoff", action="store_true", help="backtest: ei taukosääntöä")
    ap.add_argument("--trainer", help="backtest: näytä myös tämän valmentajan erittely")
    ap.add_argument("--min-odds", type=float, default=2.0)
    ap.add_argument("--max-odds", type=float, default=15.0)
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    df = load(a.db)
    if a.maa and "country" in df:
        df = df[df["country"].fillna("FI").replace("", "FI") == a.maa]
    if a.cmd == "backtest" and not a.split:
        a.split = "2025-07-01"
    {"list": cmd_list, "layoff": cmd_layoff, "change": cmd_change,
     "backtest": cmd_backtest, "trainer": cmd_trainer}[a.cmd](df, a)


if __name__ == "__main__":
    main()
