"""Tiheä kerroinseuranta lähtöjen alla + kerroinliikkeen (trendin) vaikutus.

    python -m aitoto.snap                      # yksi tallennus: lähdöt, jotka alkavat pian
    python -m aitoto.snap --loop               # toistaa SNAP_EVERY_MIN välein, kunnes päivän
                                               # viimeinen lähtö on alkanut
    python -m aitoto.snap --loop --joka 3 --ennen 30
    python -m aitoto.snap analyysi             # liikkeen vaikutus tuloksiin + painon arvio

Asetukset (config.py tai omat_asetukset.py):
  SNAP_EVERY_MIN     kuinka usein haetaan (min)
  SNAP_AHEAD_MIN     haetaan lähdöt, jotka alkavat tämän ajan sisällä (min)
  DRIFT_LOOKBACK_MIN liike = kerroin nyt vs. kerroin näin monta minuuttia sitten
  DRIFT_PRIOR        alkupaino (varovainen), DRIFT_PRIOR_SD sen epävarmuus
  DRIFT_MAX_ADJ      todennäköisyyden muutos enintään ±tämä (0.10 = ±10 %)

Liike = log(hevosen osuus rahasta nyt / osuus silloin), lähdön sisällä normalisoituna:
+ = kerroin laskenut suhteessa muihin (rahaa tullut).
Mallin todennäköisyys kerrotaan exp(paino × liike), rajataan ±DRIFT_MAX_ADJ ja
normalisoidaan lähdön sisällä. Paino = alkupaino, jota data korjaa sitä mukaa kuin
tuloksia kertyy (Bayes: alkupaino ja datan arvio painotettuna epävarmuuksillaan).
"""

import argparse
import datetime as dt
import time

import numpy as np
import pandas as pd

from . import config as C
from . import form as FM
from .common import Fetcher, connect, items, pick


# ---------------------------------------------------------------- tallennus

def snap_once(ahead_min, countries=None, quiet=False):
    """Tallenna kertoimet lähdöistä, jotka alkavat ahead_min minuutin sisällä.
    Palauttaa (tallennetut lähdöt, seuraavan alkamattoman lähdön aika tai None)."""
    db = connect()
    f = Fetcher(db)
    now = dt.datetime.now(dt.timezone.utc)
    now_ms = now.timestamp() * 1000
    day = dt.datetime.now().date()
    countries = countries or C.LIVE_COUNTRIES
    rows, n, next_start = [], 0, None
    for card in items(f.get(f"/cards/date/{day.isoformat()}", mutable=True)):
        if str(pick(card, "country", "") or "").upper() not in countries:
            continue
        name = str(pick(card, "track", "") or "").strip().lower()
        if any(name.startswith(x) for x in C.SKIP_CARD_PREFIXES):
            continue
        if str(pick(card, "card_race_type", "") or "").upper() not in ("TROT", ""):
            continue
        races = items(f.get(f"/card/{pick(card, 'card_id')}/races", mutable=True))
        for race in races:
            st = race.get("startTime")
            if not st or st <= now_ms:
                continue
            next_start = st if next_start is None else min(next_start, st)
            if st - now_ms > ahead_min * 60_000:
                continue
            rid = pick(race, "race_id")
            runners = items(f.get(f"/race/{rid}/runners", mutable=True))
            win_odds = []
            for pool in items(f.get(f"/race/{rid}/pools", mutable=True)):
                if str(pick(pool, "pool_type", "")).upper() in C.WIN_POOL_TYPES:
                    data = f.get(f"/pool/{pick(pool, 'pool_id')}/odds", mutable=True)
                    from .collect import _odds_list
                    win_odds = items(data) or _odds_list(data)
                    break
            rows += FM.snapshot_rows(day, card, race, runners, win_odds, now.isoformat())
            n += 1
    FM.save_snapshot(rows)
    if not quiet:
        print(f"{dt.datetime.now():%H:%M} tallennettu {n} lähtöä (alkaa {ahead_min} min sisällä)")
    return n, next_start


def loop(every_min, ahead_min):
    print(f"Kerroinseuranta: {every_min} min välein, lähdöt {ahead_min} min ennen alkua. "
          "Pysäytä Ctrl+C.")
    while True:
        try:
            _, nxt = snap_once(ahead_min)
        except Exception as e:                      # verkko ym. -> yritetään uudelleen
            print(f"  virhe: {e}")
            nxt = 1
        if nxt is None:
            print("Päivän kaikki lähdöt ovat alkaneet. Lopetetaan.")
            return
        time.sleep(max(every_min * 60, 60))         # Veikkaus: kertoimet enintään 1/min


# ---------------------------------------------------------------- liike ja paino

def drift_now(con, day, lookback_min, now=None):
    """Kerroin DRIFT_LOOKBACK_MIN minuuttia sitten (viimeisin tallennus ennen sitä) hevosittain."""
    if not FM._table_exists(con, "odds_snap"):
        return None
    s = pd.read_sql("SELECT ts, race_id, runner_no, odds_raw FROM odds_snap WHERE date=?",
                    con, params=(day.isoformat(),))
    if s.empty:
        return None
    s["ts"] = pd.to_datetime(s["ts"], utc=True, format="ISO8601")
    now = now or pd.Timestamp.now(tz="UTC")
    s = s[s["ts"] <= now - pd.Timedelta(minutes=lookback_min)].dropna(subset=["odds_raw"])
    if s.empty:
        return None
    last = s.sort_values("ts").groupby(["race_id", "runner_no"]).tail(1)
    return last.rename(columns={"odds_raw": "odds_then", "ts": "ts_then"})[
        ["race_id", "runner_no", "odds_then", "ts_then"]]


def drift_table(con, lookback_min):
    """Ratkenneet lähdöt: viimeisin kerroin ennen lähtöä ja kerroin lookback_min aiemmin."""
    if not FM._table_exists(con, "odds_snap"):
        return pd.DataFrame()
    s = pd.read_sql("SELECT ts, race_id, runner_no, odds_raw, start_time, scratched "
                    "FROM odds_snap", con)
    s["ts"] = pd.to_datetime(s["ts"], utc=True, format="ISO8601")
    s["st"] = pd.to_datetime(s["start_time"], unit="ms", utc=True, errors="coerce")
    s = s[(s["ts"] < s["st"]) & s["odds_raw"].notna()].sort_values("ts")
    last = s.groupby(["race_id", "runner_no"]).tail(1).rename(
        columns={"odds_raw": "odds_last", "ts": "ts_last"})
    s = s.merge(last[["race_id", "runner_no", "ts_last"]], on=["race_id", "runner_no"])
    then = s[s["ts"] <= s["ts_last"] - pd.Timedelta(minutes=lookback_min)] \
        .groupby(["race_id", "runner_no"]).tail(1)[["race_id", "runner_no", "odds_raw"]] \
        .rename(columns={"odds_raw": "odds_then"})
    d = last.merge(then, on=["race_id", "runner_no"])
    st = pd.read_sql("SELECT race_id, runner_no, position, win_odds, scratched AS scr FROM starts",
                     con)
    d = d.merge(st, on=["race_id", "runner_no"])
    d = d[~d["scr"].astype(bool) & d.groupby("race_id")["position"].transform(
        lambda x: x.notna().any())]
    if d.empty:
        return d
    d["win"] = d["position"] == 1
    d["known"] = True
    inv = 1 / d["odds_last"]
    d["p_market"] = inv / inv.groupby(d["race_id"]).transform("sum")
    d["lp_market"] = np.log(d["p_market"].clip(lower=1e-4))
    p_then = (1 / d["odds_then"]) / (1 / d["odds_then"]).groupby(d["race_id"]).transform("sum")
    d["drift"] = np.log(d["p_market"] / p_then)       # + = osuus rahasta kasvanut
    return d


def drift_weight(con=None, lookback_min=None, verbose=False):
    """Liikkeen paino: alkupaino, jota datan arvio korjaa (normaalijakaumien yhdistäminen)."""
    from . import model as M
    lookback_min = lookback_min or C.DRIFT_LOOKBACK_MIN
    prior, sd0 = C.DRIFT_PRIOR, C.DRIFT_PRIOR_SD
    con = con or connect()
    d = drift_table(con, lookback_min)
    if d.empty or d["race_id"].nunique() < 30:
        if verbose:
            print(f"Dataa {d['race_id'].nunique() if len(d) else 0} lähtöä -> käytetään alkupainoa "
                  f"{prior:+.2f}.")
        return prior, None
    coef, nr = M.fit(d, ["lp_market", "drift"], l2=0.0)
    b, se = coef.loc["drift", "b"], coef.loc["drift", "se"]
    if not np.isfinite(se) or se <= 0:
        return prior, (b, se, nr)
    w = (prior / sd0 ** 2 + b / se ** 2) / (1 / sd0 ** 2 + 1 / se ** 2)
    if verbose:
        print(f"Data: {nr} lähtöä, liikkeen kerroin {b:+.3f} ± {se:.3f} (z {b / se:+.1f}). "
              f"Alkupaino {prior:+.2f} ± {sd0:.2f} -> käytettävä paino {w:+.3f}.")
    return w, (b, se, nr)


def apply_drift(t, con, day, weight=None):
    """Korjaa t['p_model'] kerroinliikkeellä. Lisää sarakkeet drift ja drift_adj."""
    t["drift"] = 0.0
    t["drift_adj"] = 1.0
    then = drift_now(con, day, C.DRIFT_LOOKBACK_MIN)
    if then is None or "win_odds_raw" not in t:
        return t
    w = drift_weight(con)[0] if weight is None else weight
    m = t[["race_id", "runner_no"]].merge(then, on=["race_id", "runner_no"], how="left")
    # liike lähdön sisällä: hevosen osuus rahasta nyt vs. silloin (normalisoitu)
    with np.errstate(divide="ignore", invalid="ignore"):
        now_o = pd.to_numeric(t["win_odds_raw"], errors="coerce").where(lambda x: x > 0)
        then_o = pd.to_numeric(m["odds_then"], errors="coerce").where(lambda x: x > 0)
        inv_now = pd.Series(1 / now_o.values, index=t.index)
        inv_then = pd.Series(1 / then_o.values, index=t.index)
    ok = inv_then.notna() & inv_now.notna()
    rid = t["race_id"]
    p_now = inv_now / inv_now.where(ok).groupby(rid).transform("sum")
    p_then = inv_then / inv_then.where(ok).groupby(rid).transform("sum")
    with np.errstate(divide="ignore", invalid="ignore"):
        dr = np.log((p_now / p_then).values.astype(float))
    dr = np.where(np.isfinite(dr), dr, 0.0)
    adj = np.clip(np.exp(w * dr), 1 - C.DRIFT_MAX_ADJ, 1 + C.DRIFT_MAX_ADJ)
    p = t["p_model"].values * adj
    p = p / pd.Series(p, index=t.index).groupby(t["race_id"]).transform("sum").values
    t["drift"] = dr
    t["drift_adj"] = adj
    t["p_model"] = p
    return t


def cmd_analysis(a):
    con = connect()
    for lb in a.vertailu:
        d = drift_table(con, lb)
        print(f"\n===== liike: viimeisin kerroin ennen lähtöä vs. {lb} min aiemmin =====")
        if d.empty:
            print("Ei vielä tallennuksia ratkenneista lähdöistä."); continue
        d["ryhmä"] = pd.cut(d["drift"], [-9, -0.2, -0.05, 0.05, 0.2, 9],
                            labels=["iso nousu", "nousu", "vakaa", "lasku", "iso lasku"])
        d["ret"] = d["win"] * d["win_odds"] - 1
        g = d.groupby("ryhmä", observed=True)
        t = pd.DataFrame({"hevosia": g.size(), "voittoja": g["win"].sum(),
                          "odotetut": g["p_market"].sum(), "ROI %": 100 * g["ret"].mean()})
        t["A/E"] = t["voittoja"] / t["odotetut"]
        t["±95%"] = 1.96 * np.sqrt(t["odotetut"]) / t["odotetut"]
        print(f"{d['race_id'].nunique()} lähtöä. A/E viimeisimpään kertoimeen nähden "
              "(> 1 = liike ennustaa enemmän kuin kerroin jo kertoo). 'lasku' = kerroin laski.")
        print(t.round(2).to_string())
        drift_weight(con, lb, verbose=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="snap", choices=["snap", "analyysi"])
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--joka", type=float, default=C.SNAP_EVERY_MIN, help="hakuväli min")
    ap.add_argument("--ennen", type=float, default=C.SNAP_AHEAD_MIN,
                    help="haetaan lähdöt, jotka alkavat näin monen min sisällä")
    ap.add_argument("--vertailu", type=float, nargs="+", default=[C.DRIFT_LOOKBACK_MIN, 30, 60],
                    help="analyysi: vertailuajat taaksepäin (min)")
    a = ap.parse_args()
    if a.cmd == "analyysi":
        cmd_analysis(a)
    elif a.loop:
        loop(a.joka, a.ennen)
    else:
        snap_once(a.ennen)


if __name__ == "__main__":
    main()
