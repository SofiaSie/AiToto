"""Kerää Veikkauksen ravidata päivä kerrallaan SQLite-välimuistiin.

    python -m aitoto.collect 2024-01-01 2025-10-22

Keräys on jatkettavissa: jo haetut menneet päivät luetaan välimuistista,
joten keskeytetyn ajon voi käynnistää uudelleen samoilla päivillä.
"""

import argparse
import datetime as dt

from . import config as C
from .common import Fetcher, connect, items, pick


def walk_day(f: Fetcher, day: dt.date, force=False, countries=None):
    """Käy läpi päivän ravit. Tuottaa (card, race, runners, win_odds).

    Viimeisimmät päivät (config.REFRESH_DAYS) haetaan aina uudelleen, jotta
    tulokset ja lopulliset kertoimet päivittyvät. force=True hakee aina.
    """
    today = dt.date.today()
    mutable = force or day >= today - dt.timedelta(days=C.REFRESH_DAYS)
    cards = items(f.get(f"/cards/date/{day.isoformat()}", mutable=mutable))
    for card in cards:
        country = pick(card, "country")
        allowed = countries if countries is not None else C.COUNTRIES
        if allowed and str(country or "").upper() not in allowed:
            continue
        tname = str(pick(card, "track", "") or "").strip().lower()
        if any(tname.startswith(x) for x in C.SKIP_CARD_PREFIXES):
            continue
        rtype = pick(card, "card_race_type")
        if rtype and str(rtype).upper() != "TROT":   # ei laukkaa
            continue
        card_id = pick(card, "card_id")
        if card_id is None:
            continue
        races = items(f.get(f"/card/{card_id}/races", mutable=mutable))
        kak_done = set()
        want_kak = str(country or "").upper() in C.KAK_COUNTRIES
        # ravipäivän poolit (kaksari ym.) ja kaksarin parikohtaiset kertoimet
        if want_kak:
            for p in items(f.get(f"/card/{card_id}/pools", mutable=mutable)):
                _fetch_kak(f, p, mutable, kak_done)
        for race in races:
            race_id = pick(race, "race_id")
            if race_id is None:
                continue
            runners = items(f.get(f"/race/{race_id}/runners", mutable=mutable))
            pools = items(f.get(f"/race/{race_id}/pools", mutable=mutable))
            if want_kak:
                for p in pools:
                    _fetch_kak(f, p, mutable, kak_done)
            win_odds = []
            for pool in pools:
                ptype = str(pick(pool, "pool_type", "")).upper()
                if ptype in C.WIN_POOL_TYPES:
                    pid = pick(pool, "pool_id")
                    if pid is not None:
                        data = f.get(f"/pool/{pid}/odds", mutable=mutable)
                        win_odds = items(data) or _odds_list(data)
                    break
            yield card, race, runners, win_odds


def _fetch_kak(f, pool, mutable, done):
    """Hae kaksaripoolin parikohtaiset kertoimet (kerran per ajo)."""
    if str(pick(pool, "pool_type", "")).upper() != "KAK":
        return
    pid = pick(pool, "pool_id")
    if pid is None or pid in done:
        return
    done.add(pid)
    f.get(f"/pool/{pid}/odds", mutable=mutable)


def _odds_list(data):
    if isinstance(data, dict):
        for k in ("odds", "runners"):
            if isinstance(data.get(k), list):
                return data[k]
    return []


def daterange(a: dt.date, b: dt.date):
    d = a
    while d <= b:
        yield d
        d += dt.timedelta(days=1)


def main():
    ap = argparse.ArgumentParser(description="Kerää Veikkauksen toto-data")
    ap.add_argument("start", type=dt.date.fromisoformat)
    ap.add_argument("end", type=dt.date.fromisoformat)
    ap.add_argument("--db", default=C.DB_PATH)
    ap.add_argument("--force", action="store_true", help="hae uudelleen, vaikka välimuistissa")
    ap.add_argument("--maat", help="pilkulla erotettu maalista, esim. FI,SE,FR (oletus config.COUNTRIES)")
    ap.add_argument("--viive", type=float, help="sekunteja pyyntöjen välillä (oletus config.MIN_INTERVAL_S)")
    a = ap.parse_args()

    if a.viive is not None:
        C.MIN_INTERVAL_S = max(0.25, a.viive)
    db = connect(a.db)
    f = Fetcher(db)
    total_races = 0
    for day in daterange(a.start, a.end):
        maat = [m.strip().upper() for m in a.maat.split(",")] if a.maat else None
        n = sum(1 for _ in walk_day(f, day, force=a.force, countries=maat))
        total_races += n
        print(f"{day}: {n} lähtöä")
    print(f"Valmis. {total_races} lähtöä tallennettu tiedostoon {a.db}")


if __name__ == "__main__":
    main()
