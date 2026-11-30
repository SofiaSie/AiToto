"""Kaksari (KAK): saman lähdön kaksi ensimmäistä hevosta, järjestyksellä ei väliä.

    python -m aitoto.doubles backtest                 # opetus < split, testi sen jälkeen
    python -m aitoto.doubles inspect                  # tarkista Veikkauksen kaksarikertoimet

Kaksi pelitapaa (lähtö kerrallaan):
  A) "2 parasta" (1 €): lähdön kaksi hevosta, joiden ylikerroin voittajapeliin
     nähden on suurin (p_malli × voittajakerroin). Yksi pari.
  B) "3 parasta ristiin" (enintään 3 €): lähdön kolme suurimman ylikertoimen hevosta
     ristiin = 3 paria (1–2, 1–3, 2–3).

Pari pelataan vain, jos sen odotusarvo kaksarikertoimella on vähintään --edge:
    P(pari kahden ensimmäisen joukossa) × kaksarikerroin ≥ 1 + edge.
Parin todennäköisyys mallin voittotodennäköisyyksistä (Harville):
    P(i,j) = p_i·p_j/(1−p_i) + p_j·p_i/(1−p_j)

KAKSARIKERROIN arvioidaan pelaajien kaksariprosenteista samalla kaavalla: hevosen
osuus kaksaripoolin rahasta normalisoidaan ja parin osuus lasketaan kuten yllä,
    kerroin ≈ palautusosuus / parin rahaosuus,  palautusosuus = nettopooli / myynti.
Todellinen kerroin voi poiketa arviosta. `inspect` näyttää, saako oikeat parikohtaiset
kertoimet suoraan Veikkaukselta.
"""

import argparse
import itertools
import json
import os
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from . import model as M
from .common import connect as _dbconnect, Fetcher, connect, items

KAK_LOG = os.path.join("live", "kaksari.csv")
POOL_COLS = ["pool_id", "race_id", "sales", "net", "status"]


# ---------------------------------------------------------------- poolit

def kak_pools(db, types_seen=None):
    """Kaksaripoolit välimuistista. Yksi pooli = yksi lähtö."""
    con = _dbconnect(db)
    out = {}
    for path, body in con.execute(
            "SELECT path, body FROM raw WHERE (path LIKE '/race/%/pools' OR "
            "path LIKE '/card/%/pools') AND status=200"):
        for p in items(json.loads(body)):
            ptype = str(p.get("poolType", "")).upper()
            if types_seen is not None:
                types_seen[ptype] = types_seen.get(ptype, 0) + 1
            if ptype != "KAK":
                continue
            races = p.get("races") or []
            rid = races[0].get("raceId") if races else p.get("firstRaceId")
            if rid is None and path.startswith("/race/"):
                rid = int(path.split("/")[2])
            if rid is None:
                continue
            pid = p.get("poolId")
            prev = out.get(pid, {})
            out[pid] = {"pool_id": pid, "race_id": rid,
                        "sales": p.get("netSales") or prev.get("sales"),
                        "net": p.get("netPool") or prev.get("net"),
                        "status": p.get("poolStatus") or prev.get("status")}
    return pd.DataFrame(list(out.values()), columns=POOL_COLS)


def real_pair_odds(db):
    """Veikkauksen parikohtaiset kaksarikertoimet: {pool_id: {(pieni, iso): kerroin}}."""
    con = _dbconnect(db)
    out = {}
    for path, body in con.execute(
            "SELECT path, body FROM raw WHERE path LIKE '/pool/%/odds' AND status=200 "
            "AND body LIKE '%runnerNumber2%'"):
        d = json.loads(body)
        if str(d.get("poolType", "")).upper() != "KAK":
            continue
        m = {}
        for o in d.get("odds") or []:
            a, b, v = o.get("runnerNumber1"), o.get("runnerNumber2"), o.get("probable")
            if a is None or b is None or not v:
                continue
            m[(min(a, b), max(a, b))] = v / 100
        if m:
            out[d.get("poolId") or int(path.split("/")[2])] = m
    return out


def pair_prob(pi, pj):
    """Todennäköisyys, että i ja j ovat kaksi ensimmäistä (järjestys vapaa)."""
    return pi * pj / (1 - pi) + pj * pi / (1 - pj)


def race_pairs(pool, race, top_n=3, real=None, exclude=None):
    """Lähdön parhaat ylikerroinhevoset ja niiden parit (top_n = 3 -> 3 paria)."""
    d = race[race["p_model"].notna() & race["win_odds"].notna()].copy()
    if len(d) < 3:
        return pd.DataFrame()
    real = (real or {}).get(pool["pool_id"])
    if real is None and (not pool["sales"] or not pool["net"]):
        return pd.DataFrame()
    # pelaajien kaksariosuudet normalisoituna (summa 1), puuttuvat pienellä osuudella.
    # Tarvitaan vain arvioituun kertoimeen; oikeilla parikertoimilla ei tarvita.
    k = (d["kak_pct"] if "kak_pct" in d else pd.Series(0.0, index=d.index)).fillna(0).clip(lower=0)
    if k.sum() <= 0 and real is None:
        return pd.DataFrame()
    if k.sum() <= 0:
        k = pd.Series(1.0, index=d.index)
    d["q"] = (k + 1e-3) / (k + 1e-3).sum()
    d["win_ev"] = d["p_model"] * d["win_odds"] - 1           # ylikerroin voittajapeliin
    if exclude:
        d = d[~d["trainer"].isin(exclude)]                    # heikoimmat valmentajat pois
    top = d.sort_values("win_ev", ascending=False).head(top_n).reset_index(drop=True)
    if len(top) < 2:
        return pd.DataFrame()
    ratio = pool["net"] / pool["sales"] if pool["sales"] and pool["net"] else np.nan
    rows = []
    for (ia, a), (ib, b) in itertools.combinations(top.iterrows(), 2):
        p = pair_prob(a["p_model"], b["p_model"])
        if real is not None:
            key = (int(min(a["runner_no"], b["runner_no"])), int(max(a["runner_no"], b["runner_no"])))
            odds, src = real.get(key, np.nan), "oikea"
        else:
            share = pair_prob(a["q"], b["q"])
            odds, src = (ratio / share if share > 0 else np.nan), "arvio"
        rows.append({"pool_id": pool["pool_id"], "race_id": pool["race_id"],
                     "rank_a": ia + 1, "rank_b": ib + 1,
                     "no_a": a["runner_no"], "no_b": b["runner_no"],
                     "horse_a": a["horse"], "horse_b": b["horse"],
                     "p": p, "kak_odds": odds, "ev": p * odds - 1, "payout_ratio": ratio,
                     "kerroin": src})
    return pd.DataFrame(rows)


def choose(pairs, edge, max_odds, max_edge=None):
    """A = parhaat 2 (rank 1+2), B = kolme parasta ristiin. Pari vain jos edge ≤ EV (≤ max_edge)."""
    if pairs.empty:
        return pairs.assign(tapa=pd.Series(dtype=str))
    ok = (pairs["kak_odds"] <= max_odds) & (pairs["ev"] >= edge)
    if max_edge is not None:
        ok &= pairs["ev"] <= max_edge
    a = pairs[ok & (pairs["rank_a"] == 1) & (pairs["rank_b"] == 2)]
    b = pairs[ok]
    return pd.concat([a.assign(tapa="A: 2 parasta"), b.assign(tapa="B: 3 ristiin")])


def actual_pair_odds(pool, race, first, second, real=None):
    """Lopullinen kaksarikerroin toteutuneelle parille (oikea, jos saatavilla)."""
    m = (real or {}).get(pool["pool_id"])
    if m is not None:
        return m.get((int(min(first, second)), int(max(first, second))), np.nan)
    if not pool["sales"] or not pool["net"]:
        return np.nan
    k = race["kak_pct"].fillna(0).clip(lower=0)
    if k.sum() <= 0:
        return np.nan
    q = (k + 1e-3) / (k + 1e-3).sum()
    q = dict(zip(race["runner_no"], q))
    if first not in q or second not in q:
        return np.nan
    return (pool["net"] / pool["sales"]) / pair_prob(q[first], q[second])


def evaluate(pool, race, picks, real=None):
    """Osuiko pari kahden ensimmäisen joukkoon, ja tuotto arvioidulla kertoimella."""
    f = race.loc[race["position"] == 1, "runner_no"]
    s = race.loc[race["position"] == 2, "runner_no"]
    if f.empty or s.empty:
        return None
    f, s = f.iat[0], s.iat[0]
    odds = actual_pair_odds(pool, race, f, s, real)
    p = picks.copy()
    p["hit"] = [{a, b} == {f, s} for a, b in zip(p["no_a"], p["no_b"])]
    p["winner_odds"] = odds
    p["ret"] = np.where(p["hit"], odds, 0.0) - 1
    return p


# ---------------------------------------------------------------- backtest

def predict_split(df, sp, feature_set, maa="FI"):
    feats = [f for f in M.feature_set(feature_set, maa) if f in df]
    coef, _ = M.fit(df[df["date"] < sp], feats)
    te = df[(df["date"] >= sp) & df["p_market"].notna()].copy()
    te["p_model"] = M.predict(te, coef)
    return te


def cmd_backtest(a):
    sp = pd.Timestamp(a.split)
    seen = {}
    pools = kak_pools(a.db, types_seen=seen)
    if pools.empty:
        print("Välimuistista ei löytynyt kaksaripooleja. Löytyneet pooltyypit:", seen)
        print("Hae ravipäivien poolit: python -m aitoto.collect ALKU LOPPU")
        return
    df = M.features(M.load(a.db, countries=[a.maa]), a.db)
    print(f"Maa: {a.maa}")
    if "kak_pct" not in df or df["kak_pct"].notna().sum() == 0:
        print("Kaksariprosentteja ei löydy. Aja ensin: python -m aitoto.build"); return
    te = predict_split(df, sp, a.set, a.maa)
    excl = set(M.worst_trainers(df[df["date"] < sp], sp).index)
    if excl:
        print(f"Heikoimmat {len(excl)} valmentajaa (opetusjaksolta) eivät ole ehdokkaina.")
    real = real_pair_odds(a.db)
    g = dict(tuple(te.groupby("race_id")))
    pools = pools[pools["race_id"].isin(g.keys())]
    results = []
    for _, pool in pools.iterrows():
        race = g[pool["race_id"]]
        if race["position"].notna().sum() < 2:
            continue
        pairs = race_pairs(pool, race, real=real, exclude=excl)
        if pairs.empty:
            continue
        res = evaluate(pool, race, pairs, real)
        if res is not None:
            res["date"] = race["date"].iat[0]
            res["rata"] = race["track_canon"].iat[0] if "track_canon" in race else ""
            results.append(res)
    if not results:
        print("Ei laskettavia kaksaripooleja testijaksolla."); return
    r = pd.concat(results)
    n_real = r.loc[r["kerroin"] == "oikea", "pool_id"].nunique()
    print(f"Malli ({a.set}) opetus < {sp.date()} | kaksarilähtöjä testijaksolla: "
          f"{r['pool_id'].nunique()}, joista oikeat parikertoimet {n_real}")
    if a.only_real:
        if n_real == 0:
            print("Oikeita kertoimia ei vielä ole. Hae ne: python -m aitoto.collect ALKU LOPPU")
            print("(näytetään arvioiduilla kertoimilla)\n")
        else:
            r = r[r["kerroin"] == "oikea"]
            print("Lasketaan vain lähdöt, joilla on oikeat kertoimet (--kaikki = myös arviot).")
    print(f"Kaksarin palautusosuus (nettopooli/myynti) keskim. {100 * r['payout_ratio'].mean():.1f} %\n")

    def summary(sel, label):
        if sel.empty:
            return {"tapa": label, "pareja": 0}
        per = sel.groupby("pool_id")["ret"].sum()
        return {"tapa": label, "lähtöjä": len(per), "pareja": len(sel),
                "osumia": int(sel["hit"].sum()),
                "keskikerroin osumissa": sel.loc[sel["hit"], "winner_odds"].mean(),
                "tulos €": sel["ret"].sum(), "ROI %": 100 * sel["ret"].sum() / len(sel),
                "±95%": 100 * 1.96 * per.std() * np.sqrt(len(per)) / len(sel)}

    cols = ["edge", "tapa", "lähtöjä", "pareja", "osumia", "keskikerroin osumissa",
            "tulos €", "ROI %", "±95%"]
    rows = []
    for e in a.edges:
        ch = choose(r, e, a.max_odds, a.max_edge)
        for tapa in ("A: 2 parasta", "B: 3 ristiin"):
            s = summary(ch[ch["tapa"] == tapa], tapa)
            s["edge"] = e
            rows.append(s)
    print("TESTIJAKSO, 1 € per pari, lopullisella kaksarikertoimella:")
    print(pd.DataFrame(rows).reindex(columns=cols).round(2).to_string(index=False))

    base_a = r[(r["rank_a"] == 1) & (r["rank_b"] == 2)]
    print("\nVERTAILU ilman EV-ehtoa (pelataan joka lähdössä):")
    print(pd.DataFrame([summary(base_a, "A: 2 parasta aina"), summary(r, "B: 3 ristiin aina")])
          .reindex(columns=cols[1:]).round(2).to_string(index=False))

    ch = choose(r, a.edge, a.max_odds, a.max_edge)
    if not ch.empty:
        m = ch.assign(kk=pd.to_datetime(ch["date"]).dt.to_period("M")).groupby(
            ["kk", "tapa"]).agg(pareja=("ret", "size"), tulos=("ret", "sum")).reset_index()
        m["ROI %"] = 100 * m["tulos"] / m["pareja"]
        m["tapa"] = m["tapa"].str[:1]
        t = m.pivot(index="kk", columns="tapa", values=["pareja", "tulos", "ROI %"])
        t.columns = [f"{tp} {col.replace('tulos', 'tulos €')}" for col, tp in t.columns]
        t = t[sorted(t.columns)]
        t.loc["yhteensä"] = [t[c].sum() if not c.endswith("ROI %") else np.nan for c in t.columns]
        for tp in ("A", "B"):
            if f"{tp} pareja" in t:
                t.loc["yhteensä", f"{tp} ROI %"] = 100 * t.loc["yhteensä", f"{tp} tulos €"] / \
                    t.loc["yhteensä", f"{tp} pareja"]
        print(f"\nKuukausittain (edge {a.edge}, 1 € per pari): pareja, tulos € ja ROI %. "
              "Yksittäisen kuukauden ROI heiluu paljon (noin ±20 %-yks. pelkkää sattumaa):")
        print(t.round(1).to_string())
        rt = []
        for (rata, tapa), g in ch.groupby(["rata", ch["tapa"].str[:1]]):
            rt.append({"rata": str(rata).title(), "tapa": tapa, "pareja": len(g),
                       "osumia": int(g["hit"].sum()), "tulos €": g["ret"].sum(),
                       "ROI %": 100 * g["ret"].mean(),
                       "±95%": 100 * 1.96 * g["ret"].std() / np.sqrt(len(g)) if len(g) > 1 else np.nan})
        if rt:
            rt = pd.DataFrame(rt)
            w = rt.pivot(index="rata", columns="tapa", values=["pareja", "tulos €", "ROI %", "±95%"])
            w.columns = [f"{tp} {c}" for c, tp in w.columns]
            w = w[sorted(w.columns)]
            key = "B ROI %" if "B ROI %" in w else w.columns[0]
            print(f"\nRadoittain (edge {a.edge}, 1 € per pari). Radalla on vähän pareja -> ±95% on "
                  "leveä; ero on todellinen vain, jos väli ei ulotu nollan yli:")
            print(w.sort_values(key).round(1).to_string())
        ch.to_csv("kaksari_pelit.csv", index=False)
        print("\nPelit: kaksari_pelit.csv")
    if not a.only_real:
        print("\nHUOM: osa kertoimista on arvioita pelaajien kaksariprosenteista.")


# ---------------------------------------------------------------- live

def live_suggestions(today, db, now, edge=None, max_odds=None, exclude=None):
    """Päivän kaksariehdotukset. today: live-ennusteen hevosrivit (p_model mukana)."""
    edge = C.KAK_EDGE if edge is None else edge
    max_odds = C.KAK_MAX_ODDS if max_odds is None else max_odds
    pools = kak_pools(db)
    if pools.empty:
        return pd.DataFrame()
    real = real_pair_odds(db)
    g = dict(tuple(today.groupby("race_id")))
    out = []
    for _, pool in pools.iterrows():
        race = g.get(pool["race_id"])
        if race is None:
            continue
        pairs = race_pairs(pool, race, real=real, exclude=exclude)
        if pairs.empty:
            continue
        pairs["start_time"] = race["start_time"].iat[0]
        pairs["track"] = race["track"].iat[0]
        pairs["race_no"] = race["race_no"].iat[0]
        pairs["country"] = race["country"].iat[0] if "country" in race else "FI"
        out.append(pairs)
    if not out:
        return pd.DataFrame()
    c = pd.concat(out, ignore_index=True)
    key = lambda d: list(zip(d["pool_id"], d["no_a"], d["no_b"]))
    marks = {}
    for maa, cc in c.groupby("country"):
        rule = C.KAK_RULES.get(maa)
        if not rule:
            continue                                # vain seurantaan, ei pelimerkintää
        win_min = rule.get("max_min_before", C.KAK_MAX_MIN_BEFORE)
        if win_min:                                 # vain lähellä lähtöä (kertoimet vakaampia)
            mins = (pd.to_numeric(cc["start_time"], errors="coerce") / 1000
                    - now.timestamp()) / 60
            cc = cc[mins <= win_min]
        if cc.empty:
            continue
        ch = choose(cc, rule.get("edge", edge), max_odds, rule.get("max_edge"))
        for t in rule.get("tapa", "AB"):
            for k in key(ch[ch["tapa"].str.startswith(t)]):
                marks.setdefault(k, []).append(t)
    c["pelaa"] = ["+".join(marks.get(k, [])) for k in key(c)]
    c["logged_at"] = now.isoformat()
    return c


def print_live(c):
    if c.empty:
        print("Ei kaksaripooleja tälle päivälle (tai kaksariprosentteja ei vielä ole).")
        return
    rules = ", ".join(f"{m} tapa {r.get('tapa', 'AB')} EV ≥ {r.get('edge', C.KAK_EDGE):.0%}"
                      + (f"…{r['max_edge']:.0%}" if r.get("max_edge") is not None else "")
                      for m, r in C.KAK_RULES.items()) or "ei pelattavia maita"
    print("KAKSARI – lähdön 2 ensimmäistä, järjestys vapaa (A = 2 parasta, "
          f"B = 3 parasta ristiin; ~ = arvioitu kerroin). Pelataan: {rules}; muut maat seurantaan:")
    for _, r in c.sort_values(["start_time", "race_no"]).groupby("pool_id", sort=False):
        print(f"  {r['track'].iat[0]} lähtö {int(r['race_no'].iat[0])}")
        for _, h in r.sort_values("ev", ascending=False).iterrows():
            mark = (f">> PELI {h['pelaa']} {C.KAK_STAKE:g} €" if C.KAK_STAKE else f">> PELI {h['pelaa']}") \
                if h["pelaa"] else ""
            print(f"    {int(h['no_a']):>2}-{int(h['no_b']):<2} {str(h['horse_a'])[:18]:<18} + "
                  f"{str(h['horse_b'])[:18]:<18} kerroin {'~' if h['kerroin'] == 'arvio' else ' '}"
                  f"{h['kak_odds']:6.1f} | "
                  f"p {100 * h['p']:4.1f}% | EV {100 * h['ev']:+5.0f}% {mark}")
    print()


def log_live(c, started_mask_fn):
    if c.empty:
        return 0
    c = c[~started_mask_fn(c)]
    if c.empty:
        return 0
    cols = ["logged_at", "pool_id", "race_id", "start_time", "track", "race_no",
            "rank_a", "rank_b", "no_a", "no_b", "horse_a", "horse_b", "p", "kak_odds",
            "ev", "pelaa", "kerroin", "country"]
    os.makedirs("live", exist_ok=True)
    if os.path.exists(KAK_LOG):
        head = pd.read_csv(KAK_LOG, nrows=0).columns.tolist()
        if head == cols[:-1]:                 # ennen maasaraketta: kaikki rivit Suomesta
            old = pd.read_csv(KAK_LOG)
            old["country"] = "FI"
            old.reindex(columns=cols).to_csv(KAK_LOG, index=False)
        elif head != cols:                    # vanha (väärä) muoto talteen
            os.replace(KAK_LOG, KAK_LOG.replace(".csv", "_vanha.csv"))
    c.reindex(columns=cols).to_csv(KAK_LOG, mode="a", index=False,
                                   header=not os.path.exists(KAK_LOG))
    return int((c["pelaa"] != "").sum())


def live_report(db):
    if not os.path.exists(KAK_LOG):
        return
    log = pd.read_csv(KAK_LOG)
    if "race_id" not in log:
        return
    log["logged_at"] = pd.to_datetime(log["logged_at"], utc=True, format="ISO8601")
    log["st"] = pd.to_datetime(log["start_time"], unit="ms", utc=True, errors="coerce")
    log = log[log["logged_at"] < log["st"]]
    if log.empty:
        return
    log = log[log["logged_at"] == log.groupby("pool_id")["logged_at"].transform("max")]
    if "country" not in log:
        log["country"] = "FI"
    pool_country = log.groupby("pool_id")["country"].first().fillna("FI")
    s = pd.read_sql("SELECT race_id, runner_no, position, kak_pct FROM starts",
                    _dbconnect(db))
    pools = kak_pools(db).drop_duplicates("pool_id").set_index("pool_id")
    real = real_pair_odds(db)
    rows = []
    for pid, r in log.groupby("pool_id"):
        if pid not in pools.index:
            continue
        pool = pools.loc[pid]
        res = evaluate(pool.rename(None).to_dict() | {"pool_id": pid},
                       s[s["race_id"] == pool["race_id"]], r, real)
        if res is not None:
            rows.append(res)
    if not rows:
        print("\nKAKSARI: ei vielä ratkenneita kirjauksia."); return
    r = pd.concat(rows)
    r["pelaa"] = r["pelaa"].fillna("").astype(str)
    r["country"] = r["pool_id"].map(pool_country).fillna("FI")
    # lopullinen kerroin jokaiselle kirjatulle parille (ei vain osuneelle)
    r["final_odds"] = [(real.get(pid) or {}).get((int(min(a, b)), int(max(a, b))), np.nan)
                       for pid, a, b in zip(r["pool_id"], r["no_a"], r["no_b"])]
    for maa, rr in r.groupby("country"):
        print(f"\nKAKSARI LIVETESTI {maa} ({rr['pool_id'].nunique()} lähtöä, "
              "lopullinen kaksarikerroin):")
        out = []
        for tapa in ("A", "B"):
            sel = rr[rr["pelaa"].str.contains(tapa)]
            if len(sel):
                fin = sel["final_odds"]
                mins = ((sel["st"] - sel["logged_at"]).dt.total_seconds() / 60) \
                    if "st" in sel and "logged_at" in sel else pd.Series(dtype=float)
                out.append({"tapa": tapa, "pareja": len(sel), "osumia": int(sel["hit"].sum()),
                            "min ennen lähtöä": mins.median(),
                            "odotetut osumat": sel["p"].sum(),
                            "kerroin kirjattaessa": sel["kak_odds"].median(),
                            "kerroin lopullinen": fin.median(),
                            "EV kirjattaessa %": 100 * sel["ev"].mean(),
                            "EV lopullisella %": 100 * (sel["p"] * fin - 1).mean(),
                            "tulos €": sel["ret"].sum(), "ROI %": 100 * sel["ret"].mean()})
        print(pd.DataFrame(out).round(2).to_string(index=False) if out else "Ei pelejä vielä.")
        if out:
            print("  odotetut osumat = mallin todennäköisyyksien summa (jos selvästi yli toteutuneen,"
                  " malli yliarvioi parit);\n  kertoimet mediaaneja; EV lopullisella = sama "
                  "malli lopullisilla parikertoimilla.")
    r.to_csv(os.path.join("live", "kaksari_tulokset.csv"), index=False)


# ---------------------------------------------------------------- inspect

def cmd_inspect(a):
    """Hae yksi kaksaripooli Veikkaukselta ja näytä, mitä kertoimista saadaan."""
    seen = {}
    pools = kak_pools(a.db, types_seen=seen)
    print("Pooltyypit välimuistissa:", seen)
    if pools.empty:
        print("Ei kaksaripooleja. Aja ensin: python -m aitoto.collect ALKU LOPPU"); return
    f = Fetcher(connect(a.db))
    pid = int(pools.iloc[-1]["pool_id"])
    data = f.get(f"/pool/{pid}/odds", mutable=True)
    print(f"\n/pool/{pid}/odds ->")
    print(json.dumps(data, ensure_ascii=False)[:2000] if data else "ei vastausta")
    print("\nJos yllä näkyy parikohtaisia kertoimia (esim. '1-3', combination tms.),")
    print("lähetä tuloste, niin otan oikeat kertoimet käyttöön arvion sijaan.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backtest", "inspect"])
    ap.add_argument("--split", default="2025-07-01")
    ap.add_argument("--set", choices=list(M.FEATURE_SETS), default="ydin")
    ap.add_argument("--edge", type=float, default=C.KAK_EDGE)
    ap.add_argument("--edges", type=float, nargs="+", default=[0.0, 0.15, 0.30, 0.50])
    ap.add_argument("--max-edge", type=float, default=None,
                    help="EV:n yläraja: tätä paremmalta näyttävät parit jätetään pois (esim. 0.5)")
    ap.add_argument("--max-odds", type=float, default=C.KAK_MAX_ODDS)
    ap.add_argument("--kaikki", dest="only_real", action="store_false",
                    help="laske myös lähdöt, joille on vain arvioitu kerroin")
    ap.add_argument("--maa", default="FI", help="FI tai SE: oma malli ja kaksarit vain tälle maalle")
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    {"backtest": cmd_backtest, "inspect": cmd_inspect}[a.cmd](a)


if __name__ == "__main__":
    main()
