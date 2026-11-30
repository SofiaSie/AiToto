"""Hakee Ilmatieteen laitoksen avoimesta datasta sään ravipäiville.

    python -m aitoto.build      # ensin, jotta ravipäivät ja radat tiedetään
    python -m aitoto.weather    # hakee sademäärän ja lämpötilan
    python -m aitoto.build      # uudelleen -> sarake `saa`

Haku tehdään kuukausi kerrallaan vain niille rata–kuukausi-pareille, joilla on
ravit. Vastaukset tallennetaan välimuistiin, joten keskeytetyn haun voi jatkaa.
Ei vaadi API-avainta.
"""

import argparse
import datetime as dt
import re
import sqlite3
import time

import pandas as pd

from . import config as C
from .common import connect as _dbconnect
from . import tracks

FMI_URL = "https://opendata.fmi.fi/wfs"
QUERY = "fmi::observations::weather::daily::simple"

ELEM_RE = re.compile(r"<BsWfs:BsWfsElement.*?</BsWfs:BsWfsElement>", re.S)
TAG_RE = {k: re.compile(rf"<BsWfs:{k}>(.*?)</BsWfs:{k}>", re.S)
          for k in ("Time", "ParameterName", "ParameterValue")}


def parse_fmi(xml: str) -> pd.DataFrame:
    """FMI:n 'simple'-vastaus -> rivit (date, rrday, tday)."""
    rows = []
    for el in ELEM_RE.findall(xml):
        vals = {k: (r.search(el).group(1).strip() if r.search(el) else None)
                for k, r in TAG_RE.items()}
        try:
            v = float(vals["ParameterValue"])
        except (TypeError, ValueError):
            v = float("nan")
        rows.append({"date": vals["Time"][:10], "param": vals["ParameterName"], "value": v})
    if not rows:
        return pd.DataFrame(columns=["date", "rrday", "tday"])
    df = pd.DataFrame(rows).pivot_table(index="date", columns="param", values="value",
                                        aggfunc="first").reset_index()
    if "rrday" in df:
        df["rrday"] = df["rrday"].clip(lower=0)      # FMI: -1 = ei sadetta
    return df


def places_for(track_canon: str):
    p = tracks.WEATHER_PLACE.get(track_canon, track_canon.title())
    if p is None:
        return []
    return [p] if isinstance(p, str) else list(p)


def fetch_month(db, session, place, year, month):
    start = dt.date(year, month, 1) - dt.timedelta(days=1)   # edellinen päivä sadesummaan
    end = (dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1))
    params = {
        "service": "WFS", "version": "2.0.0", "request": "getFeature",
        "storedquery_id": QUERY, "place": place, "parameters": "rrday,tday",
        "starttime": f"{start}T00:00:00Z", "endtime": f"{end}T00:00:00Z",
    }
    key = f"{place}|{year}-{month:02d}"
    row = db.execute("SELECT status, body FROM weather_raw WHERE key=? AND status=200",
                     (key,)).fetchone()
    if row:
        return row
    for attempt in range(3):
        try:
            r = session.get(FMI_URL, params=params, timeout=60)
            break
        except Exception as e:  # verkko
            print(f"  verkkovirhe {key}: {e}")
            time.sleep(5 * (attempt + 1))
    else:
        return None
    if r.status_code == 200:      # virheitä ei tallenneta -> uusi ajo yrittää uudelleen
        db.execute("INSERT OR REPLACE INTO weather_raw VALUES (?,?,?)", (key, r.status_code, r.text))
        db.commit()
    time.sleep(0.5)
    return r.status_code, r.text


def main():
    import requests

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    db = _dbconnect(a.db)
    db.execute("CREATE TABLE IF NOT EXISTS weather_raw (key TEXT PRIMARY KEY, status INT, body TEXT)")
    cols = [r[1] for r in db.execute("PRAGMA table_info(starts)")]
    where = " WHERE country='FI'" if "country" in cols else ""
    days = pd.read_sql(f"SELECT DISTINCT track_canon, date FROM starts{where}", db,
                       parse_dates=["date"])   # Ilmatieteen laitos: vain Suomi
    days["ym"] = days["date"].dt.to_period("M")
    pairs = days[["track_canon", "ym"]].drop_duplicates()
    print(f"{len(pairs)} rata–kuukausi-paria haettavana")

    s = requests.Session()
    out, failed, errors = [], set(), {}
    for i, (tc, ym) in enumerate(pairs.itertuples(index=False), 1):
        cands = places_for(tc)
        if not cands:
            continue
        got = False
        for place in cands:
            res = fetch_month(db, s, place, ym.year, ym.month)
            if res and res[0] == 200:
                w = parse_fmi(res[1])
                if not w.empty and w.get("rrday", pd.Series(dtype=float)).notna().any():
                    w["track_canon"] = tc
                    out.append(w)
                    got = True
                    break
            elif res:
                m = re.search(r"<ExceptionText>(.*?)</ExceptionText>", res[1] or "", re.S)
                errors.setdefault(place, (m.group(1).strip() if m else f"HTTP {res[0]}")[:150])
        if not got:
            failed.add(f"{tc} ({ym})")
        if i % 50 == 0:
            print(f"  {i}/{len(pairs)}")

    if not out:
        print("Säädataa ei saatu."); return
    w = pd.concat(out).drop_duplicates(["track_canon", "date"])
    w["date"] = pd.to_datetime(w["date"])
    w = w.sort_values(["track_canon", "date"])
    for c in ("rrday", "tday"):
        if c not in w:
            w[c] = float("nan")
    prev_rain = w.groupby("track_canon")["rrday"].shift()
    prev_ok = w.groupby("track_canon")["date"].shift() == w["date"] - pd.Timedelta(days=1)
    w["sade_2pv"] = w["rrday"] + prev_rain.where(prev_ok).fillna(0)
    w = w.rename(columns={"rrday": "sade", "tday": "lampo"})
    w[["track_canon", "date", "sade", "sade_2pv", "lampo"]].to_sql(
        "weather", db, if_exists="replace", index=False)
    print(f"Tallennettu {len(w)} päivän sää.")
    if failed:
        tracks_failed = sorted({f.split(" (")[0] for f in failed})
        print(f"Ei säätä {len(failed)} rata–kuukaudelle. Radat:", ", ".join(tracks_failed))
        print("Lisää varapaikkakunta tracks.WEATHER_PLACE-listaan ja aja uudelleen.")
    if errors:
        print("Ilmatieteen laitoksen virheilmoitukset:")
        for p, e in errors.items():
            print(f"  {p}: {e}")


if __name__ == "__main__":
    main()
