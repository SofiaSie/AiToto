"""Livetesti: päivän ennusteet ja pelien seuranta.

    python -m aitoto.live today              # hae päivän ravit, ennusta, kirjaa pelit
    python -m aitoto.live today --date 2026-11-02
    python -m aitoto.live results            # hae tulokset kirjatuille peleille + raportti
    python -m aitoto.live report             # raportti ilman uutta hakua

Pelisääntö on config.py:ssä (LIVE_EDGE, LIVE_MIN_P, LIVE_MAX_ODDS): korkeintaan
yksi peli per lähtö, se hevonen jolla odotusarvo on suurin, ja vain jos se ylittää
rajan. Jokainen ajo kirjataan tiedostoon live/pelit.csv. Arvioinnissa käytetään
kunkin lähdön VIIMEISINTÄ ennen lähtöaikaa tehtyä kirjausta, joten ajaminen useita
kertoja päivässä (tuoreemmat kertoimet) on hyvä.

Tuotto lasketaan 1 €:n voittajapanoksella lopullisella kertoimella, eli sillä mitä
Veikkaus oikeasti maksaa. Vertailuksi näytetään myös kerroin kirjaushetkellä.
"""

import argparse
import contextlib
import datetime as dt
import io
import os
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import doubles as KAK
from . import form as FM
from . import model as M
from . import snap as SN
from .collect import walk_day
from .common import as_bool, Fetcher, connect, items, pick, pool_stake_cap

LOG = os.path.join("live", "pelit.csv")
LOG_COLS = ["logged_at", "date", "race_id", "start_time", "track", "race_no", "runner_no",
            "horse", "odds_at_pick", "p_model", "ev", "raja_kerroin", "pick", "country", "panos", "kassa"]


def _upgrade_log():
    """Vanha pelit.csv ilman maa-saraketta -> lisätään country=FI (silloin vain Suomi)."""
    if not os.path.exists(LOG):
        return
    head = pd.read_csv(LOG, nrows=0).columns.tolist()
    if head == LOG_COLS:
        return
    old = pd.read_csv(LOG)
    if "country" not in old:
        old["country"] = "FI"
    old.reindex(columns=LOG_COLS).to_csv(LOG, index=False)    # uudet sarakkeet tyhjinä


def bank_status(maa, day, settled=None):
    """Maan pelikassa ennen päivää `day`: aloitus C.SIM_BANK, ratkenneet pelit kirjatulla
    panoksella ja lopullisella kertoimella. Alle C.SIM_RESTART_BELOW -> uusi alku."""
    bank, deposits, n = C.SIM_BANK, C.SIM_BANK, 0
    if settled is None:
        out = evaluate(quiet=True)
        settled = out[1] if out else None
    if settled is not None and len(settled) and "panos" in settled:
        b = settled[(settled["country"] == maa) & settled["pick"]
                    & (pd.to_datetime(settled["date"]) < pd.Timestamp(day))]
        b = b[pd.to_numeric(b["panos"], errors="coerce") > 0].sort_values("st")
        for stake, r in zip(b["panos"].astype(float), b["ret"]):
            bank += stake * r
            n += 1
            if bank < C.SIM_RESTART_BELOW:
                bank += C.SIM_BANK
                deposits += C.SIM_BANK
    return max(bank, 0.0), deposits, n


def bank_history(maa, settled=None):
    """Paperikassan kehitys peli peliltä (samat säännöt kuin bank_status): DataFrame st, kassa."""
    if settled is None:
        out = evaluate(quiet=True)
        settled = out[1] if out else None
    if settled is None or not len(settled) or "panos" not in settled:
        return pd.DataFrame(columns=["st", "kassa"])
    b = settled[(settled["country"] == maa) & settled["pick"]]
    b = b[pd.to_numeric(b["panos"], errors="coerce") > 0].sort_values("st")
    bank, rows = C.SIM_BANK, []
    for st, stake, r in zip(b["st"], b["panos"].astype(float), b["ret"]):
        bank += stake * r
        if bank < C.SIM_RESTART_BELOW:
            bank += C.SIM_BANK
        rows.append((st, bank))
    return pd.DataFrame(rows, columns=["st", "kassa"])


def _used_today(maa, day, exclude_races):
    """Tänään jo kirjatut panokset muissa lähdöissä (viimeisin kirjaus per lähtö)."""
    if not os.path.exists(LOG):
        return 0.0
    try:
        log = pd.read_csv(LOG)
    except Exception:
        return 0.0
    if "panos" not in log or "country" not in log:
        return 0.0
    log = log[(log["date"] == pd.Timestamp(day).date().isoformat())
              & (log["country"].fillna("FI") == maa) & ~log["race_id"].isin(exclude_races)]
    if log.empty:
        return 0.0
    last = log.drop_duplicates("race_id", keep="last")
    pk = last["pick"].astype(str).str.lower().isin(["true", "1"])
    return float(pd.to_numeric(last.loc[pk, "panos"], errors="coerce").fillna(0).sum())


def add_stakes(today, day):
    """Panosehdotus: SIM_KELLY × Kelly × kassa, enintään SIM_MAX_STAKE € ja päivässä
    yhteensä enintään SIM_DAY_MAX × kassa (kassa = tilanne ennen tätä päivää)."""
    today["panos"] = 0.0
    today["kassa"] = np.nan
    info = {}
    out = evaluate(quiet=True)
    settled = out[1] if out else None
    for maa in today["country"].unique():
        bank, dep, n = bank_status(maa, day, settled)
        budget = C.SIM_DAY_MAX * bank - _used_today(maa, day, set(today["race_id"]))
        info[maa] = (bank, dep, n, budget)
        picks = today[(today["country"] == maa) & today["pick"]].sort_values("start_time")
        for i, h in picks.iterrows():
            k = h["win_odds"]
            f = max((h["p_model"] * k - 1) / (k - 1), 0) if k > 1 else 0
            cap = pool_stake_cap(h.get("win_pool"), k, C.SIM_MAX_ODDS_DROP, C.WIN_PAYOUT)
            stake = min(C.SIM_KELLY * f * bank, C.SIM_MAX_STAKE, max(budget, 0),
                        cap if cap is not None else np.inf)
            stake = round(stake, 2)
            budget -= stake
            today.loc[i, "panos"] = stake
        today.loc[today["country"] == maa, "kassa"] = round(bank, 2)
    return info
REPORT_EDGES = [0.05, 0.10, 0.15, 0.25]

SHORT = {
    "horse_form": "hevosen taso", "horse_form5": "viime startit", "trainer_ae": "valmentaja",
    "trainer_chg": "valm.vaihdos", "trainer_chg_diff": "valm.vaihdon tasoero",
    "driver_ae": "kuski", "driver_chg": "kuskinvaihdos", "driver_chg_diff": "kuskin tasoero",
    "layoff1": "1. tauon jälkeen", "layoff2": "2. tauon jälkeen", "barefoot": "kengättä",
    "bf_all": "kengättä kaikki", "bf_front": "kengättä edestä", "bf_rear": "kengättä takaa",
    "barefoot_first": "eka kerta kengättä", "shoe_change": "kengitysmuutos",
    "cart_us": "jenkit", "cart_first": "eka kerta jenkit", "rainy": "sade",
    "rel_shoes": "oma taso kengityksellä", "rel_cart": "oma taso kärryillä",
    "rel_saa": "oma taso säässä", "rel_trackgroup": "oma taso loppusuoralla",
    "rel_track": "oma taso radalla", "rel_post": "oma taso lähtöradalta",
    "post_auto_in": "auto rata 1–2", "post_auto_out": "auto rata 7–8",
    "post_auto_back": "auto takarivi", "post_volt_back": "voltti rata 7+",
    "rest_short": "lyhyt väli", "rest_long": "pitkähkö väli", "busy30": "kova rasitus",
    "form_km": "kuntokäyrä", "form_gallop": "laukkaherkkyys", "form_trial": "koelähtö",
    "form_missing": "ei km-historiaa",
}


def quiet_build(countries=None):
    """Kevyt build vain live-maille (ei koko tietokantaa muistiin)."""
    from . import build
    old = sys.argv
    sys.argv = ["build"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            build.main(countries=countries or C.LIVE_COUNTRIES, light=True)
    finally:
        sys.argv = old


def fetch_days(days, force=True, snapshot=False, countries=None):
    """Hae päivät Veikkaukselta. snapshot=True tallentaa kertoimet kerroinliikettä varten."""
    db = connect()
    f = Fetcher(db)
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    for d in days:
        rows, n = [], 0
        for card, race, runners, win_odds in walk_day(f, d, force=force,
                                                      countries=countries or C.LIVE_COUNTRIES):
            n += 1
            if snapshot:
                rows += FM.snapshot_rows(d, card, race, runners, win_odds, ts)
        if snapshot:
            FM.save_snapshot(rows)
        print(f"  {d}: {n} lähtöä haettu")


def model_for(df, day, maa="FI"):
    feats = [f for f in M.feature_set(C.LIVE_FEATURE_SET, maa) if f in df]
    coef, nr = M.fit(df[df["date"] < pd.Timestamp(day)], feats)
    return coef, nr


def explain(today, coef):
    """Kolme suurinta tekijää kullekin hevoselle (suhteessa lähdön keskiarvoon)."""
    feats = [f for f in coef.index if f != "lp_market"]
    X = today[feats]
    centered = X - X.groupby(today["race_id"]).transform("mean")
    contrib = centered * coef.loc[feats, "b"].values
    out = []
    for _, row in contrib.iterrows():
        top = row.abs().sort_values(ascending=False).head(3)
        parts = [f"{SHORT.get(f, f)} {np.exp(row[f]) * 100 - 100:+.0f}%"
                 for f in top.index if abs(row[f]) >= 0.03]
        out.append(", ".join(parts))
    return out


def print_races(today):
    for (track, rno), r in today.sort_values(["start_time", "race_no"]).groupby(
            ["track", "race_no"], sort=False):
        r = r.sort_values("p_model", ascending=False)
        head = f"{track} lähtö {int(rno)}  klo {r['lahtoaika'].iat[0]}"
        if r["alkanut"].iat[0]:
            head += "  (alkanut)"
        if r.get("puuttuu", pd.Series([0])).iat[0] > 0:
            head += (f"  !! kerroin puuttuu {int(r['puuttuu'].iat[0])} hevoselta – osuudet "
                     "ja EV:t vääriä, ei peliä")
        print(head)
        for _, h in r.iterrows():
            mark = (f">> PELI {h['panos']:.2f} €" if h["panos"] > 0 else (">> PELI (panos 0: päivän raja täynnä)" if h["ev"] > 0 else ">> PELI (panos 0)")) \
                if h["pick"] else ("(heikko valmentaja, ei pelata)"
                                                if h["heikko_valm"] and h["ev"] >= C.LIVE_EDGE else "")
            print(f"  {int(h['runner_no']):>2} {str(h['horse'])[:22]:<22} kerroin {h['win_odds']:>6.2f}"
                  f" | markkina {100 * h['p_market']:4.1f}% malli {100 * h['p_model']:4.1f}%"
                  f" | raja {h['raja_kerroin']:6.2f} | EV {100 * h['ev']:+5.0f}% {mark}")
            dtxt = ""
            if abs(h.get("drift_adj", 1.0) - 1) >= 0.005:
                dtxt = (f"{C.DRIFT_LOOKBACK_MIN:g} min liike: rahaosuus "
                        f"{100 * (np.exp(h['drift']) - 1):+.0f}% -> p ×{h['drift_adj']:.3f}")
            notes = ", ".join(x for x in (h["tekijat"], h["liike"], dtxt) if x)
            if notes:
                print(f"       {notes}")
        print()


def _cache_path(maa, day):
    return os.path.join("live", f"valimuisti_{maa}_{day}.pkl")


def _save_cache(maa, day, t, coef, excl, nr):
    """Päivän hevosrivit tekijöineen + malli: --next käyttää näitä ilman raskasta laskentaa."""
    os.makedirs("live", exist_ok=True)
    pd.to_pickle({"t": t, "coef": coef, "excl": excl, "nr": nr}, _cache_path(maa, day))


def _log_rows(today, day, now):
    ok = (today["p_model"] >= C.LIVE_MIN_P) & (today["win_odds"] <= C.LIVE_MAX_ODDS) & \
        ~today["heikko_valm"]
    if "puuttuu" in today:                  # vajaat kertoimet -> ei ehdokasta seurantaan
        ok &= today["puuttuu"].fillna(0) == 0
    best = set(today[ok].sort_values("ev", ascending=False).drop_duplicates("race_id").index)
    log = []
    for rid, r in today[~today["alkanut"]].groupby("race_id"):
        p = r[r.index.isin(best)]
        base = {"logged_at": now.isoformat(), "date": day.isoformat(), "race_id": rid,
                "start_time": r["start_time"].iat[0], "track": r["track"].iat[0],
                "race_no": r["race_no"].iat[0], "country": r["country"].iat[0]}
        if len(p):
            h = p.iloc[0]
            base.update({"runner_no": h["runner_no"], "horse": h["horse"],
                         "odds_at_pick": h["win_odds"], "p_model": h["p_model"],
                         "ev": h["ev"], "raja_kerroin": h["raja_kerroin"],
                         "pick": bool(h["pick"]),
                         "panos": h["panos"] if h["pick"] else 0.0, "kassa": h["kassa"]})
        log.append(base)
    if log:
        _upgrade_log()
        pd.DataFrame(log).reindex(columns=LOG_COLS).to_csv(
            LOG, mode="a", index=False, header=not os.path.exists(LOG))
    return log


def next_races(maat, day, n=1, log=True):
    """Seuraava(t) alkamaton lähtö tuoreilla kertoimilla. Palauttaa sanakirjan:
    today (hevosrivit), info (kassa per maa), kak (kaksariparit), notes (huomautukset),
    n_log, n_kak. Jos lähtöjä ei ole, sanakirjassa on vain 'msg'.
    Käyttävät sekä komentorivi (--next) että käyttöliittymä."""
    notes = []
    missing = [m for m in maat if not os.path.exists(_cache_path(m, day))]
    if missing:
        notes.append(f"Päivän välimuisti puuttui ({', '.join(missing)}) -> tehtiin ensin täysi ajo.")
        with contextlib.redirect_stdout(io.StringIO()):
            run_today(maat, day)
    caches = {m: pd.read_pickle(_cache_path(m, day)) for m in maat
              if os.path.exists(_cache_path(m, day))}
    if not caches:
        return {"msg": "Ei raveja tänään valituissa maissa.", "notes": notes}
    now = dt.datetime.now(dt.timezone.utc)
    now_ms = now.timestamp() * 1000
    races = []
    for m, c in caches.items():
        t = c["t"]
        up = t[pd.to_numeric(t["start_time"], errors="coerce") > now_ms] \
            .drop_duplicates("race_id")[["race_id", "start_time"]]
        races += [(st, m, rid) for rid, st in zip(up["race_id"], up["start_time"])]
    if not races:
        return {"msg": "Päivän kaikki lähdöt ovat alkaneet.", "notes": notes}
    races = sorted(races)[: max(int(n), 1)]
    f = Fetcher(connect())
    parts = []
    from .collect import _fetch_kak, _odds_list
    for st, m, rid in races:
        c = caches[m]
        t = c["t"][c["t"]["race_id"] == rid].copy()
        runners = items(f.get(f"/race/{rid}/runners", mutable=True, min_age_s=60))
        pools = items(f.get(f"/race/{rid}/pools", mutable=True, min_age_s=60))
        odds_raw, pool_eur = {}, np.nan
        if m in C.KAK_COUNTRIES:                # kaksarin parikertoimet tuoreina
            for pl in pools:
                if str(pick(pl, "pool_type", "")).upper() == "KAK":
                    pid = pick(pl, "pool_id")
                    if (f.age_s(f"/pool/{pid}/odds") or 999) >= 60:
                        _fetch_kak(f, pl, True, set())
        kak = {}
        for r in runners:
            try:
                kak[int(pick(r, "runner_no"))] = float(
                    ((r.get("betPercentages") or {}).get("KAK") or {}).get("percentage")) / 10000
            except (TypeError, ValueError):
                pass
        for pl in pools:
            if str(pick(pl, "pool_type", "")).upper() in C.WIN_POOL_TYPES:
                opath = f"/pool/{pick(pl, 'pool_id')}/odds"
                age = f.age_s(opath)
                if age is not None and age < 60:
                    notes.append(f"Kertoimet haettu {age:.0f} s sitten – Veikkaus sallii haun "
                                 "kerran minuutissa, käytetään niitä.")
                data = f.get(opath, mutable=True, min_age_s=60)
                for o in (items(data) or _odds_list(data)):
                    try:
                        odds_raw[int(pick(o, "odds_runner"))] = float(pick(o, "odds_value"))
                    except (TypeError, ValueError):
                        pass
                if pl.get("netSales"):
                    pool_eur = float(pl["netSales"]) / C.WIN_POOL_DIVISOR
                break
        FM.save_snapshot(FM.snapshot_rows(day, {}, {"raceId": rid, "startTime": st},
                                          runners, [{"runnerNumber": k, "probable": v}
                                                    for k, v in odds_raw.items()],
                                          now.isoformat()))
        scr = {int(pick(r, "runner_no")): bool(pick(r, "scratched", False)) for r in runners
               if pick(r, "runner_no") is not None}
        n_active = sum(1 for v in scr.values() if not v) or len(t)
        div = (t["win_odds_raw"] / t["win_odds"]).median()
        t["win_odds_raw"] = t["runner_no"].astype(int).map(odds_raw).astype(float)
        t["win_odds"] = t["win_odds_raw"] / (div if div and div == div else 1)
        t = t[~t["runner_no"].astype(int).map(scr).fillna(False).astype(bool)
              & t["win_odds"].notna()].copy()
        if t.empty:
            notes.append(f"{t_name(c, rid)}: ei vielä kertoimia.")
            continue
        if np.isfinite(pool_eur):
            t["win_pool"] = pool_eur
        if kak:
            t["kak_pct"] = t["runner_no"].astype(int).map(kak)
        parts.append(mark_incomplete(_score(t, c["coef"], c["excl"], day),
                                     pd.Series({rid: n_active})))
    if not parts:
        return {"msg": "Seuraavalle lähdölle ei vielä ole kertoimia.", "notes": notes}
    today = pd.concat(parts)
    today["reilu_kerroin"] = 1 / today["p_model"]
    today["liike"] = ""
    stt = pd.to_datetime(today["start_time"], unit="ms", utc=True, errors="coerce")
    today["alkanut"] = stt <= now
    today["lahtoaika"] = stt.dt.tz_convert("Europe/Helsinki").dt.strftime("%H:%M")
    info = add_stakes(today, day)
    excl = set().union(*[c["excl"] for c in caches.values()])
    kak = KAK.live_suggestions(today[today.get("puuttuu", 0) == 0] if "puuttuu" in today else today,
                               C.DB_PATH, now, exclude=excl)
    n_log = n_kak = 0
    if log:
        n_log = len(_log_rows(today, day, now))
        n_kak = KAK.log_live(kak, lambda c: pd.to_datetime(
            c["start_time"], unit="ms", utc=True, errors="coerce") <= now)
    return {"today": today, "info": info, "kak": kak, "notes": notes,
            "n_log": n_log, "n_kak": n_kak, "now": now}


def mark_incomplete(t, n_expected):
    """Lähtö, jonka kaikilla mukana olevilla hevosilla ei ole kerrointa: markkinaosuudet ja
    EV:t olisivat vääriä (esim. aamulla poolissa vasta muutaman hevosen kertoimet) ->
    ei pelimerkintää. n_expected: race_id -> hevosia lähdössä (poisjääneet pois)."""
    have = t.groupby("race_id").size()
    exp = n_expected.reindex(have.index).fillna(have)
    miss = (exp - have).clip(lower=0)
    t["puuttuu"] = t["race_id"].map(miss).fillna(0).astype(int)
    t.loc[t["puuttuu"] > 0, "pick"] = False
    return t


def t_name(c, rid):
    r = c["t"][c["t"]["race_id"] == rid]
    return f"{r['track'].iat[0]} lähtö {int(r['race_no'].iat[0])}" if len(r) else str(rid)


def _score(t, coef, excl, day):
    """Markkinaosuus, malli, kerroinliike ja pelimerkinnät yhden maan hevosriveille."""
    inv = 1 / t["win_odds"]
    t["p_market"] = inv / inv.groupby(t["race_id"]).transform("sum")
    t["lp_market"] = np.log(t["p_market"].clip(lower=1e-4))
    t["p_model"] = M.predict(t, coef)
    t = SN.apply_drift(t, connect(), day)
    t = M.pick_bets(t, C.LIVE_EDGE, C.LIVE_MIN_P, C.LIVE_MAX_ODDS, excl)
    t["heikko_valm"] = t["trainer"].isin(excl)
    t["tekijat"] = explain(t, coef)
    return t


def print_stakes_short(info):
    for m, (bank, dep, n, budget) in info.items():
        print(f"KASSA {m}: {bank:.2f} € | tänään panoksia vielä jäljellä {max(budget, 0):.2f} € "
              f"(EV ≥ {C.LIVE_EDGE:.0%}, Kelly {C.SIM_KELLY:g}, enint. {C.SIM_MAX_STAKE:g} €)")


def cmd_next(a, maat, day):
    """Nopea: vain seuraava(t) alkamaton lähtö. Hakee sen tuoreet kertoimet ja laskee
    päivän välimuistiin tallennetulla mallilla (täysi ajo tehdään vain, jos välimuistia ei ole)."""
    r = next_races(maat, day, a.next)
    for x in r["notes"]:
        print(f"({x})")
    if "msg" in r:
        print(r["msg"]); return
    print_stakes_short(r["info"])
    print()
    print_races(r["today"])
    KAK.print_live(r["kak"])
    if r["kak"] is None or len(r["kak"]) == 0:
        print("Kaksari: tälle lähdölle ei löytynyt kaksaripoolia tai kertoimia.")
    print(f"Kirjattu {r['n_log']} lähtöä: {LOG}" + (f", kaksaripelejä {r['n_kak']}" if r["n_kak"] else ""))


def run_today(maat, day, log=True):
    """Päivän täysi ajo: haku, build, malli maittain, panokset, kirjaus. Palauttaa sanakirjan
    (today, info, worst_by, nr_info, kak, n_log, n_kak, n_pick, csv) tai {'msg': ...}."""
    fetch_days([day], snapshot=True, countries=maat)
    quiet_build(maat)
    df = M.features(M.load(C.DB_PATH, countries=maat), C.DB_PATH)
    df["country"] = df["country"].fillna("FI").replace("", "FI") if "country" in df else "FI"
    parts, worst_by, nr_info, excl = [], {}, [], set()
    for maa in maat:                       # erillinen malli jokaiselle maalle
        d = df[df["country"] == maa]
        t_all = d[d["date"] == pd.Timestamp(day)].copy()     # kaikki hevoset, myös ilman kerrointa
        t = t_all[t_all["p_market"].notna()].copy()
        if t.empty:
            continue
        coef, nr = model_for(d, day, maa)
        w = M.worst_trainers(d, day)
        _save_cache(maa, day, t_all, coef, set(w.index), nr)
        t["p_model"] = M.predict(t, coef)
        t = SN.apply_drift(t, connect(), day)       # kerroinliike (varovainen paino)
        ex = set(w.index)
        t = M.pick_bets(t, C.LIVE_EDGE, C.LIVE_MIN_P, C.LIVE_MAX_ODDS, ex)
        t["heikko_valm"] = t["trainer"].isin(ex)
        t["tekijat"] = explain(t, coef)
        t = mark_incomplete(t, t_all.groupby("race_id").size())
        parts.append(t)
        worst_by[maa] = w
        excl |= ex
        nr_info.append(f"{maa} {nr} lähtöä")
    if not parts:
        return {"msg": f"Ei raveja tai kertoimia vielä tälle päivälle maissa {', '.join(maat)}."}
    today = pd.concat(parts)
    today["reilu_kerroin"] = 1 / today["p_model"]
    # kerroinliike: päivän ensimmäinen tallennettu kerroin vs. nyt
    dr = FM.drift_for_today(connect(), day)
    today["liike"] = ""
    if dr is not None:
        today = today.merge(dr, on=["race_id", "runner_no"], how="left")
        first = today["odds_first"] * today["win_odds"] / today["win_odds_raw"]
        moved = (today["n_snap"].fillna(0) > 1) & \
            (np.log(first / today["win_odds"]).abs() >= 0.05)
        today.loc[moved, "liike"] = [f"kerroin {a:.2f}→{b:.2f}" for a, b in
                                     zip(first[moved], today.loc[moved, "win_odds"])]
    now = dt.datetime.now(dt.timezone.utc)
    st = pd.to_datetime(today["start_time"], unit="ms", utc=True, errors="coerce")
    today["alkanut"] = st <= now
    today["lahtoaika"] = st.dt.tz_convert("Europe/Helsinki").dt.strftime("%H:%M")
    info = add_stakes(today, day)

    os.makedirs("live", exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    cols = ["date", "lahtoaika", "track", "race_no", "runner_no", "horse", "trainer", "driver",
            "win_odds", "p_market", "p_model", "reilu_kerroin", "raja_kerroin", "ev", "pick",
            "panos", "kassa", "drift", "drift_adj", "tekijat", "liike"]
    csv = os.path.join("live", f"ennuste_{stamp}.csv")
    today.reindex(columns=cols).to_csv(csv, index=False)
    # Kirjaa vain alkamattomat lähdöt: yksi rivi per lähtö. Kirjataan paras EV-hevonen
    # (p- ja kerroinrajojen sisällä) silloinkin, kun se ei ylitä edge-rajaa, jotta
    # raportti voi näyttää tuloksen eri edge-rajoilla. pick = ylittääkö LIVE_EDGE.
    kak = KAK.live_suggestions(today[today.get("puuttuu", 0) == 0] if "puuttuu" in today else today,
                               C.DB_PATH, now, exclude=excl)
    n_log = n_kak = 0
    if log:
        n_log = len(_log_rows(today, day, now))
        n_kak = KAK.log_live(kak, lambda c: pd.to_datetime(
            c["start_time"], unit="ms", utc=True, errors="coerce") <= now)
    return {"today": today, "info": info, "worst_by": worst_by, "nr_info": nr_info,
            "kak": kak, "n_log": n_log, "n_kak": n_kak, "csv": csv, "now": now,
            "n_pick": int(today.loc[~today["alkanut"], "pick"].sum())}


def cmd_today(a):
    day = dt.date.fromisoformat(a.date) if a.date else dt.date.today()
    maat = [m.strip().upper() for m in a.maa.split(",")] if a.maa else C.LIVE_COUNTRIES
    if getattr(a, "next", None):
        return cmd_next(a, maat, day)
    print(f"Haetaan {day} ravit Veikkaukselta ({', '.join(maat)}) ja päivitetään analyysitaulu…")
    r = run_today(maat, day)
    if "msg" in r:
        print(r["msg"]); return
    today, info = r["today"], r["info"]
    print()
    for maa, (bank, dep, n, budget) in info.items():
        print(f"KASSA {maa}: {bank:.2f} € (talletukset {dep:.0f} €, nettotulos {bank - dep:+.2f} €, "
              f"ratkenneita pelejä {n}) | tämän päivän panokset enintään {C.SIM_DAY_MAX:.0%} "
              f"= {C.SIM_DAY_MAX * bank:.2f} €, yksi panos enintään {C.SIM_MAX_STAKE:g} €, "
              f"Kelly {C.SIM_KELLY:g}")
    for maa, w in r["worst_by"].items():
        if len(w):
            print(f"\n{maa}: ei pelejä {len(w)} heikoimman valmentajan hevosille: "
                  + ", ".join(w.index))
    w_drift, est = SN.drift_weight(connect())
    print(f"\nKerroinliike: kerroin nyt vs. {C.DRIFT_LOOKBACK_MIN:g} min sitten, paino {w_drift:+.2f} "
          f"(alkupaino {C.DRIFT_PRIOR:+.2f}" + (f", data {est[2]} lähtöä)" if est else ", ei vielä dataa)")
          + f", muutos enintään ±{C.DRIFT_MAX_ADJ:.0%}.")
    print(f"\nMalli ({C.LIVE_FEATURE_SET}) maittain ({', '.join(r['nr_info'])}) ennen {day}. "
          f"Pelisääntö: EV ≥ {C.LIVE_EDGE:.0%}, p ≥ {C.LIVE_MIN_P:.0%}, kerroin ≤ {C.LIVE_MAX_ODDS:g}. "
          f"Raja-kerroin = pienin kerroin, jolla peli kannattaa.\n")
    print_races(today)
    KAK.print_live(r["kak"])
    if r["n_kak"]:
        print(f"Kaksaripelejä kirjattu {r['n_kak']}: {KAK.KAK_LOG}")
    print(f"Kirjattu {r['n_log']} alkamatonta lähtöä, joista pelejä {r['n_pick']}: {LOG}")
    print(f"Kaikki hevoset: {r['csv']}")


def evaluate(quiet=False):
    if not os.path.exists(LOG):
        if not quiet:
            print("Ei kirjattuja pelejä vielä. Aja ensin: python -m aitoto.live today")
        return None
    _upgrade_log()
    log = pd.read_csv(LOG)
    log["country"] = log["country"].fillna("FI")
    log["logged_at"] = pd.to_datetime(log["logged_at"], utc=True, format="ISO8601")
    log["st"] = pd.to_datetime(log["start_time"], unit="ms", utc=True, errors="coerce")
    log = log[log["logged_at"] < log["st"]]
    last = log.sort_values("logged_at").drop_duplicates("race_id", keep="last")
    s = pd.read_sql("SELECT race_id, runner_no, position, win_odds, scratched FROM starts",
                    connect())
    res = s.groupby("race_id")["position"].apply(lambda x: x.notna().any())
    last = last[as_bool(last["race_id"].map(res)).values]
    if "pick" not in last:
        last["pick"] = last["runner_no"].notna()
    last["pick"] = last["pick"].astype(str).str.lower().isin(["true", "1"])
    bets = last[last["runner_no"].notna()].merge(
        s, on=["race_id", "runner_no"], how="left")
    bets["poistettu"] = bets["scratched"].fillna(0).astype(bool)
    bets = bets[~bets["poistettu"]]         # poisjäänyt hevonen: panos palautetaan
    bets["win"] = bets["position"] == 1
    bets["ret"] = bets["win"] * bets["win_odds"] - 1
    bets["ret_pick_odds"] = bets["win"] * bets["odds_at_pick"] - 1
    return last, bets


def report():
    out = evaluate()
    if out is None:
        return
    races, cands = out
    maat = sorted(races["country"].dropna().unique()) or ["FI"]
    for maa in maat:
        _report_country(maa, races[races["country"] == maa], cands[cands["country"] == maa],
                        many=len(maat) > 1)
    bets = cands[cands["pick"]]
    if len(bets):
        bets[["country", "date", "track", "race_no", "runner_no", "horse", "odds_at_pick",
              "win_odds", "p_model", "ev", "position", "ret"]].to_csv(
            os.path.join("live", "tulokset.csv"), index=False)
        print("\nPelikohtaiset tulokset (kaikki maat, sarake country): live/tulokset.csv")
    KAK.live_report(C.DB_PATH)


def _report_country(maa, races, cands, many):
    if many:
        print(f"\n{'=' * 25} {maa} {'=' * 25}")
    print("\nTULOS ERI EDGE-RAJOILLA (ensisijainen, etukäteen lukittu raja: "
          f"{C.LIVE_EDGE}):")
    rows = []
    for e in REPORT_EDGES:
        b = cands[cands["ev"] >= e]
        r = b["ret"]
        rows.append({"edge": e, "pelejä": len(b), "osumia": int(b["win"].sum()),
                     "tulos €": r.sum(), "ROI %": 100 * r.mean() if len(b) else np.nan,
                     "±95%": 100 * 1.96 * r.std() / np.sqrt(len(b)) if len(b) > 1 else np.nan})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    bets = cands[cands["pick"]].copy()
    print(f"\nLIVETESTI {maa}: {len(races)} lähtöä tuloksineen, pelejä {len(bets)} "
          f"(0–1 per lähtö, 1 € panos, lopullinen kerroin)\n")
    if bets.empty:
        print("Ei vielä ratkenneita pelejä.")
        return

    def agg(g):
        return pd.Series({"pelejä": len(g), "osumia": int(g["win"].sum()),
                          "keskikerroin": g["win_odds"].mean(),
                          "tulos €": g["ret"].sum(), "ROI %": 100 * g["ret"].mean(),
                          "ROI % kirjauskertoimella": 100 * g["ret_pick_odds"].mean()})
    bets["kk"] = pd.to_datetime(bets["date"]).dt.to_period("M")
    print("Kuukausittain:")
    print(bets.groupby("kk").apply(agg, include_groups=False).round(2).to_string())
    tot = agg(bets)
    ci = 100 * 1.96 * bets["ret"].std() / np.sqrt(len(bets)) if len(bets) > 1 else np.nan
    print(f"\nYhteensä {maa}: {int(tot['pelejä'])} peliä, {int(tot['osumia'])} osumaa, "
          f"tulos {tot['tulos €']:+.2f} €, ROI {tot['ROI %']:+.1f} % (±{ci:.1f})  (1 € per peli)")
    bank, dep, n = bank_status(maa, pd.Timestamp.max.normalize(), cands)
    if n:
        st = pd.to_numeric(bets["panos"], errors="coerce").fillna(0)
        print(f"KASSA {maa} Kelly-panoksilla: {bank:.2f} € (talletukset {dep:.0f} €, nettotulos "
              f"{bank - dep:+.2f} €, {n} peliä, panokset {st.sum():.2f} €)")
    print("\nPäivittäin:")
    print(bets.groupby("date").apply(agg, include_groups=False).round(2).to_string())
    if len(bets) < 300:
        print(f"Huom: {len(bets)} peliä on vielä vähän. Luotettava arvio vaatii satoja pelejä.")


def cmd_results(a):
    if not os.path.exists(LOG):
        print("Ei kirjattuja pelejä vielä."); return
    log = pd.read_csv(LOG)
    days = sorted({dt.date.fromisoformat(d) for d in log["date"]})
    s = pd.read_sql("SELECT race_id, position FROM starts", connect())
    done = set(s.loc[s["position"].notna(), "race_id"])
    need = sorted({dt.date.fromisoformat(d) for d, rid in zip(log["date"], log["race_id"])
                   if rid not in done and dt.date.fromisoformat(d) <= dt.date.today()})
    if need:
        print("Haetaan tulokset päiville:", ", ".join(map(str, need)))
        fetch_days(need)
        quiet_build()
    report()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["today", "results", "report"])
    ap.add_argument("--date")
    ap.add_argument("--next", nargs="?", const=1, type=int,
                    help="nopea: vain seuraava alkamaton lähtö (tai N seuraavaa: --next 3)")
    ap.add_argument("--maa", help="näytä vain nämä maat, esim. FI tai FI,SE (oletus LIVE_COUNTRIES)")
    a = ap.parse_args()
    {"today": cmd_today, "results": cmd_results, "report": lambda a: report()}[a.cmd](a)


if __name__ == "__main__":
    main()
