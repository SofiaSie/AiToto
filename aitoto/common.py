"""Yhteiset apufunktiot: välimuisti, HTTP-haku ja kenttien poiminta."""

import json
import sqlite3
import time
import datetime as dt

from . import config as C


def pick(obj, key, default=None):
    """Palauta ensimmäinen löytyvä kenttä config.F[key]-listasta."""
    if not isinstance(obj, dict):
        return default
    for name in C.F[key]:
        if name in obj and obj[name] is not None:
            return obj[name]
    return default


def items(data):
    """Veikkaus palauttaa yleensä {"collection": [...]}."""
    if data is None:
        return []
    if isinstance(data, list):
        return data
    for k in ("collection", "items", "results", "data"):
        if isinstance(data.get(k), list):
            return data[k]
    return []


def as_bool(s):
    """Sarake totuusarvoiksi: True/1/'true' -> True, puuttuva/False/0 -> False
    (ilman pandasin fillna(False)-varoitusta float-sarakkeille)."""
    import pandas as pd
    return pd.Series(s).astype(object).map(
        lambda v: str(v).strip().lower() in ("true", "1", "1.0"), na_action=None).astype(bool)


def pool_stake_cap(pool, odds, max_drop, payout=0.85):
    """Suurin panos, jolla oma panos laskee totokerrointa enintään max_drop (0.02 = 2 %).
    pool = voittajapoolin vaihto €, odds = kerroin ennen omaa panosta. None, jos pooli ei tiedossa."""
    try:
        pool, odds = float(pool), float(odds)
    except (TypeError, ValueError):
        return None
    if not pool or pool != pool or odds <= payout or not max_drop:
        return None
    den = (1 - max_drop) * odds - payout
    return max(max_drop * payout * pool / den, 0.0) if den > 0 else None


def odds_after_stake(pool, odds, stake, payout=0.85):
    """Kerroin oman panoksen jälkeen (toto): payout × (pooli + panos) / (hevosen raha + panos)."""
    try:
        pool, odds = float(pool), float(odds)
    except (TypeError, ValueError):
        return odds
    if not pool or pool != pool or not stake:
        return odds
    on_horse = payout * pool / odds
    return payout * (pool + stake) / (on_horse + stake)


DB_TIMEOUT_S = 900   # odota toista kirjoittajaa (esim. build tai live) enintään 15 min


def connect(path=None):
    """Yhteys tietokantaan. WAL-tila: lukijat eivät estä kirjoittajaa eivätkä päinvastoin,
    ja samanaikainen kirjoittaja odottaa vuoroaan kaatumisen sijaan."""
    db = sqlite3.connect(path or C.DB_PATH, timeout=DB_TIMEOUT_S)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(f"PRAGMA busy_timeout={DB_TIMEOUT_S * 1000}")
    except sqlite3.OperationalError:
        pass
    db.execute(
        "CREATE TABLE IF NOT EXISTS raw (path TEXT PRIMARY KEY, status INT, body TEXT, fetched_at TEXT)"
    )
    return db


class Fetcher:
    """Hakee Veikkauksen rajapinnasta ja tallentaa vastaukset SQLiteen.

    offline=True lukee vain välimuistista (käytetään build-vaiheessa).
    """

    def __init__(self, db, offline=False, refresh_today=True):
        self.db = db
        self.offline = offline
        self.refresh_today = refresh_today
        self._last = 0.0
        self._session = None

    def _cached(self, path):
        row = self.db.execute("SELECT status, body FROM raw WHERE path=?", (path,)).fetchone()
        return row

    def age_s(self, path):
        """Montako sekuntia sitten polku haettiin (None, jos ei koskaan)."""
        import datetime as _dt
        r = self.db.execute("SELECT fetched_at FROM raw WHERE path=?", (path,)).fetchone()
        if not r or not r[0]:
            return None
        try:
            t = _dt.datetime.fromisoformat(str(r[0]))
            now = _dt.datetime.now(t.tzinfo) if t.tzinfo else _dt.datetime.now()  # tallennettu paikallisaikana
            return (now - t).total_seconds()
        except ValueError:
            return None

    def get(self, path, mutable=False, min_age_s=0):
        """mutable=True hakee uudelleen; min_age_s > 0: ei uudelleen, jos edellisestä
        hausta on alle min_age_s sekuntia (Veikkaus: kertoimet enintään kerran minuutissa)."""
        if mutable and min_age_s:
            age = self.age_s(path)
            if age is not None and age < min_age_s:
                mutable = False
        row = self._cached(path)
        if row and not (mutable and not self.offline):
            status, body = row
            return json.loads(body) if status == 200 and body else None
        if self.offline:
            return None
        return self._fetch(path)

    def _fetch(self, path):
        import requests  # vain keräysvaiheessa

        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update(C.HEADERS)
        for attempt in range(5):
            wait = C.MIN_INTERVAL_S - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self._session.get(C.BASE_URL + path, timeout=30)
            except requests.RequestException as e:
                print(f"  verkkovirhe {path}: {e}; yritän uudelleen")
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
                continue
            body = r.text if r.status_code == 200 else ""
            self.db.execute(
                "INSERT OR REPLACE INTO raw VALUES (?,?,?,?)",
                (path, r.status_code, body, dt.datetime.now().isoformat(timespec="seconds")),
            )
            self.db.commit()
            return r.json() if r.status_code == 200 else None
        print(f"  luovutin: {path}")
        return None
