"""Pelibotti: pelaa mallin voittajapelit automaattisesti juuri ennen lähtöä
Veikkauksen virallisen robottirajapinnan kautta (github.com/veikkaus/sport-games-robot:
toto-pelien ohjelmallinen pelaaminen on lisenssin mukaan sallittu omalla pelitilillä).

Tilat (BOT_MODE asetuksissa):
  "testi"  – tekee peliehdotuksen ja antaa Veikkauksen tarkastaa sen, mutta EI vahvista
             peliä. Rahaa ei liiku. Kirjaa, mitä olisi pelattu.
  "oikea"  – vahvistaa pelin. Vasta kun testitila on toiminut.

Tunnukset ympäristömuuttujista (ei koskaan tiedostoihin repossa):
  setx VEIKKAUS_TUNNUS "tunnus"      setx VEIKKAUS_SALASANA "salasana"
  (avaa uusi PowerShell-ikkuna setx:n jälkeen)

Hätäpysäytys: luo tiedosto live\\BOTTI_SEIS (botti ei pelaa, kunnes poistat sen).

    python -m aitoto.bot --kirjaudu        # testaa kirjautuminen ja näytä saldo
    python -m aitoto.bot --loop            # pyöri koko päivän (aja_botti.bat)
    python -m aitoto.bot --kerran          # käsittele nyt pelattavat lähdöt kerran
"""

import argparse
import datetime as dt
import math
import os
import time

import pandas as pd

from . import config as C
from . import live as L
from . import omat as O
from .common import Fetcher, connect, items, pick

HOST = "https://www.veikkaus.fi"
HEADERS = {"Content-Type": "application/json", "Accept": "application/json",
           "X-ESA-API-Key": "ROBOT"}
LOG = os.path.join("live", "botti.csv")
STOP = os.path.join("live", "BOTTI_SEIS")
LOG_COLS = ["ts", "tila", "laji", "maa", "race_id", "start_time", "track", "race_no",
            "runner_no", "no_b", "horse", "kerroin", "raja_kerroin", "ev", "panos", "tulos", "viesti",
            "proposal_id", "ticket_id"]


def cfg(name, default):
    return getattr(C, name, default)


# ---------------------------------------------------------------- Veikkaus-asiakas

class VeikkausError(Exception):
    pass


class Veikkaus:
    """Kirjautunut istunto. Kirjautuu kerran ja uudelleen vain, jos istunto vanhenee."""

    def __init__(self, login=None, password=None):
        import requests
        self.login_name = login or os.environ.get("VEIKKAUS_TUNNUS")
        self.password = password or os.environ.get("VEIKKAUS_SALASANA")
        if not self.login_name or not self.password:
            raise VeikkausError("Tunnukset puuttuvat: aseta ympäristömuuttujat VEIKKAUS_TUNNUS "
                                "ja VEIKKAUS_SALASANA (setx) ja avaa uusi ikkuna.")
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.logged = False

    def _req(self, method, path, retry=True, **kw):
        r = self.s.request(method, HOST + path, timeout=30, **kw)
        if r.status_code in (401, 403) and retry:
            self.logged = False
            self.do_login()
            return self._req(method, path, retry=False, **kw)
        return r

    def do_login(self):
        r = self.s.post(HOST + "/api/bff/v1/sessions", timeout=30,
                        json={"type": "STANDARD_LOGIN", "login": self.login_name,
                              "password": self.password})
        if r.status_code != 200:
            raise VeikkausError(f"Kirjautuminen epäonnistui ({r.status_code}): {r.text[:200]}")
        self.logged = True

    def ensure(self):
        if not self.logged:
            self.do_login()

    def balance(self):
        """Käytettävissä oleva saldo euroina."""
        self.ensure()
        r = self._req("GET", "/api/v1/players/self/account")
        if r.status_code != 200:
            raise VeikkausError(f"Saldokysely epäonnistui ({r.status_code}): {r.text[:200]}")
        return r.json()["balances"]["CASH"]["usableBalance"] / 100.0

    def propose_win(self, pool_id, runner_no, stake_eur):
        """Vaiheet 1–2: lähetä voittajapelin ehdotus ja odota tarkastus. Palauttaa
        (proposal_id, vastaus). Ei vielä pelaa mitään."""
        return self.propose(pool_id, "VOI", [[[int(runner_no)]]], stake_eur)

    def propose_kak(self, pool_id, pairs, stake_eur):
        """Kaksari: yksi peli per pari (a, b), kukin panoksella stake_eur, samassa ehdotuksessa."""
        return self.propose(pool_id, "KAK", [[[int(a)], [int(b)]] for a, b in pairs], stake_eur)

    def propose(self, pool_id, bet_type, selections_list, stake_eur):
        self.ensure()
        cents = int(round(stake_eur * 100))
        props = [{"gameName": "TOTO", "composed": False, "cost": cents, "selections": sel,
                  "stake": cents, "type": bet_type} for sel in selections_list]
        body = {"totalCost": cents * len(props), "proposals": props}
        r = self._req("POST", f"/api/toto-wager/v1/bet/{pool_id}", json=body)
        if r.status_code not in (200, 201):
            raise VeikkausError(f"Peliehdotus hylättiin ({r.status_code}): {r.text[:300]}")
        pid = r.json().get("proposalId")
        if pid is None:
            raise VeikkausError(f"Peliehdotuksen tunniste puuttuu: {r.text[:300]}")
        for _ in range(30):                      # tarkastus kestää yleensä muutaman sekunnin
            c = self._req("GET", "/api/toto-wager/v1/bet", params={"proposalId": pid})
            if c.status_code == 201:
                j = c.json()
                if j.get("valid") is False:
                    raise VeikkausError(f"Veikkaus merkitsi ehdotuksen virheelliseksi: {c.text[:300]}")
                return pid, j
            if c.status_code != 200:
                raise VeikkausError(f"Tarkastus epäonnistui ({c.status_code}): {c.text[:300]}")
            time.sleep(1)
        raise VeikkausError("Peliehdotuksen tarkastus ei valmistunut 30 sekunnissa.")

    def confirm(self, pid):
        """Vaiheet 3–4: pelaa tarkastettu ehdotus ja odota hyväksyntä. Palauttaa ticket-id:n."""
        r = self._req("PUT", "/api/toto-wager/v1/bet", params={"proposalId": pid})
        if r.status_code not in (200, 201):
            raise VeikkausError(f"Pelin vahvistus epäonnistui ({r.status_code}): {r.text[:300]}")
        j = r.json() if r.text else {}
        tid = j.get("ticketId") or j.get("id")
        if tid is None:
            return None                         # pelattu, mutta tunnistetta ei palautettu
        for _ in range(30):
            t = self._req("GET", f"/api/toto-wager/v1/ticket/{tid}")
            if t.status_code == 201:
                return tid
            if t.status_code != 200:
                raise VeikkausError(f"Pelin hyväksyntä epäonnistui ({t.status_code}): {t.text[:300]}")
            time.sleep(1)
        raise VeikkausError(f"Pelin {tid} hyväksyntä ei valmistunut 30 sekunnissa – tarkista "
                            "Omat pelit Veikkauksella.")


# ---------------------------------------------------------------- kirjaus ja ilmoitukset

def log(row):
    os.makedirs("live", exist_ok=True)
    r = {k: row.get(k) for k in LOG_COLS}
    r["ts"] = dt.datetime.now(dt.timezone.utc).isoformat()
    pd.DataFrame([r], columns=LOG_COLS).to_csv(LOG, mode="a", index=False,
                                              header=not os.path.exists(LOG))
    nro = f"{r['runner_no']}-{r['no_b']}" if r.get("no_b") else (r["runner_no"] or "")
    print(f"[{dt.datetime.now():%H:%M:%S}] {r['tila']:6} {r['laji'] or 'voittaja':8} "
          f"{r['track']} L{r['race_no']} {nro} {r['horse'] or ''} {r['tulos']}: "
          f"{r['viesti'] or ''}")


def load_log():
    if not os.path.exists(LOG):
        return pd.DataFrame(columns=LOG_COLS)
    return pd.read_csv(LOG).reindex(columns=LOG_COLS)


def handled_races(day):
    d = load_log()
    if d.empty:
        return set()
    st = pd.to_datetime(pd.to_numeric(d["start_time"], errors="coerce"), unit="ms", utc=True)
    today = st.dt.tz_convert("Europe/Helsinki").dt.date == day
    return set(pd.to_numeric(d.loc[today, "race_id"], errors="coerce").dropna().astype(int))


def played_today(day):
    """Oikeasti pelatut panokset tänään (€)."""
    d = load_log()
    if d.empty:
        return 0.0
    st = pd.to_datetime(pd.to_numeric(d["start_time"], errors="coerce"), unit="ms", utc=True)
    m = (st.dt.tz_convert("Europe/Helsinki").dt.date == day) & (d["tila"] == "oikea") & \
        (d["tulos"] == "pelattu")      # voittaja- ja kaksaripanokset yhteensä
    return float(pd.to_numeric(d.loc[m, "panos"], errors="coerce").sum())


def notify(text):
    topic = cfg("BOT_NTFY_TOPIC", "")
    if not topic:
        return
    try:
        import requests
        requests.post(f"https://ntfy.sh/{topic}", data=text.encode("utf-8"), timeout=10)
    except Exception as e:                      # ilmoitus ei saa kaataa bottia
        print(f"  (ilmoitus epäonnistui: {e})")


# ---------------------------------------------------------------- päätös yhdestä lähdöstä

def win_pool_id(rid):
    f = Fetcher(connect())
    for pl in items(f.get(f"/race/{rid}/pools", mutable=True, min_age_s=60)):
        if str(pick(pl, "pool_type", "")).upper() in C.WIN_POOL_TYPES:
            return pick(pl, "pool_id")
    return None


def decide(r, day):
    """Turvatarkistukset. Palauttaa (hevosrivi, panos) tai (rivi/None, syy-teksti)."""
    picks = r[r["pick"]]
    if "puuttuu" in r and int(r["puuttuu"].max()) > 0:
        return None, f"kerroin puuttuu {int(r['puuttuu'].max())} hevoselta"
    if picks.empty:
        return None, "ei peliä (EV-raja ei ylity)"
    h = picks.sort_values("ev", ascending=False).iloc[0]
    if h["ev"] > cfg("BOT_MAX_EV", 1.0):
        return h, f"EV {h['ev']:+.0%} epäuskottavan suuri – tarkista data"
    if h["win_odds"] < h["raja_kerroin"]:
        return h, f"kerroin {h['win_odds']:.2f} alle rajan {h['raja_kerroin']:.2f}"
    left = cfg("BOT_DAY_MAX", 30.0) - played_today(day)
    stake = min(float(h.get("panos", 0) or 0), cfg("BOT_MAX_STAKE", 10.0), left)
    stake = math.floor(stake * 10) / 10            # 10 sentin tarkkuus
    if stake < cfg("BOT_MIN_STAKE", 1.0):
        why = "päivän botti-raja täynnä" if left < cfg("BOT_MIN_STAKE", 1.0) else \
            f"panos {stake:.2f} € alle minimin"
        return h, why
    return h, stake


def handle_race(r, day, client, mode):
    r0 = r.iloc[0]
    base = {"tila": mode, "laji": "voittaja", "maa": r0["country"], "race_id": int(r0["race_id"]),
            "start_time": int(r0["start_time"]), "track": r0["track"],
            "race_no": int(r0["race_no"])}
    h, res = decide(r, day)
    if h is not None:
        base.update({"runner_no": int(h["runner_no"]), "horse": h["horse"],
                     "kerroin": round(float(h["win_odds"]), 2),
                     "raja_kerroin": round(float(h["raja_kerroin"]), 2),
                     "ev": round(float(h["ev"]), 3)})
    if not isinstance(res, float):
        log({**base, "tulos": "ohitettu", "viesti": res})
        return
    stake = res
    base["panos"] = stake
    if os.path.exists(STOP):
        log({**base, "tulos": "ohitettu", "viesti": "hätäpysäytys (live\\BOTTI_SEIS)"})
        return
    try:
        pool = win_pool_id(int(r0["race_id"]))
        if pool is None:
            raise VeikkausError("voittajapoolia ei löytynyt")
        if mode == "oikea":
            bal = client.balance()
            if bal < stake:
                raise VeikkausError(f"saldo {bal:.2f} € ei riitä panokseen {stake:.2f} €")
        pid, _ = client.propose_win(pool, int(h["runner_no"]), stake)
        base["proposal_id"] = pid
        if mode != "oikea":
            log({**base, "tulos": "testattu",
                 "viesti": "Veikkaus hyväksyi peliehdotuksen (ei pelattu, testitila)"})
            notify(f"[testi] {r0['track']} L{int(r0['race_no'])}: {int(h['runner_no'])} "
                   f"{h['horse']} {stake:.2f} € @ {h['win_odds']:.2f}")
            return
        tid = client.confirm(pid)
        base["ticket_id"] = tid
        log({**base, "tulos": "pelattu", "viesti": "ok"})
        O.add({"date": str(day), "country": r0["country"], "race_id": int(r0["race_id"]),
               "start_time": int(r0["start_time"]), "track": r0["track"],
               "race_no": int(r0["race_no"]), "laji": "voittaja", "no_a": int(h["runner_no"]),
               "hevoset": h["horse"], "panos": stake, "kerroin_peli": float(h["win_odds"]),
               "p_malli": float(h["p_model"]), "ev_peli": float(h["ev"]),
               "muistiinpano": f"botti {tid or ''}".strip()})
        notify(f"PELATTU {r0['track']} L{int(r0['race_no'])}: {int(h['runner_no'])} "
               f"{h['horse']} {stake:.2f} € @ {h['win_odds']:.2f}")
    except Exception as e:
        log({**base, "tulos": "virhe", "viesti": str(e)[:300]})
        notify(f"BOTTI VIRHE {r0['track']} L{int(r0['race_no'])}: {str(e)[:200]}")


def handle_kak(kak, rid, day, client, mode):
    """Kaksariparit (KAK_RULES-merkityt) samassa ikkunassa. Tila BOT_KAK_MODE: pois/testi/oikea.
    Testi tarkastuttaa ehdotuksen Veikkauksella pelaamatta sitä."""
    if mode == "pois" or kak is None or len(kak) == 0:
        return
    k = kak[(kak["race_id"] == rid) & (kak["pelaa"].fillna("") != "")]
    if k.empty:
        return
    k0 = k.iloc[0]
    base = {"tila": mode, "laji": "kaksari", "maa": k0["country"], "race_id": int(rid),
            "start_time": int(k0["start_time"]), "track": k0["track"],
            "race_no": int(k0["race_no"])}
    real = k[k["kerroin"] == "oikea"]
    if real.empty:
        log({**base, "tulos": "ohitettu", "viesti": "vain arvioidut parikertoimet"})
        return
    stake = float(C.KAK_STAKE or 1.0)
    pairs = [(int(a), int(b)) for a, b in zip(real["no_a"], real["no_b"])]
    total = stake * len(pairs)
    desc = ", ".join(f"{a}-{b} @{o:.1f}" for (a, b), o in zip(pairs, real["kak_odds"]))
    rowb = {**base, "runner_no": pairs[0][0], "no_b": pairs[0][1], "horse": desc,
            "kerroin": round(float(real["kak_odds"].iat[0]), 2),
            "ev": round(float(real["ev"].mean()), 3), "panos": total}
    if mode == "oikea":
        left = cfg("BOT_DAY_MAX", 30.0) - played_today(day)
        if total > left:
            log({**rowb, "tulos": "ohitettu", "viesti": "päivän botti-raja täynnä"}); return
        if os.path.exists(STOP):
            log({**rowb, "tulos": "ohitettu", "viesti": "hätäpysäytys (live\\BOTTI_SEIS)"}); return
    try:
        if mode == "oikea" and client.balance() < total:
            raise VeikkausError(f"saldo ei riitä kaksaripanokseen {total:.2f} €")
        pid, _ = client.propose_kak(k0["pool_id"], pairs, stake)
        rowb["proposal_id"] = pid
        if mode != "oikea":
            log({**rowb, "tulos": "testattu",
                 "viesti": f"Veikkaus hyväksyi {len(pairs)} parin ehdotuksen (ei pelattu, testitila)"})
            return
        tid = client.confirm(pid)
        log({**rowb, "tulos": "pelattu", "viesti": "ok", "ticket_id": tid})
        for (a, b), (_, p) in zip(pairs, real.iterrows()):
            O.add({"date": str(day), "country": k0["country"], "race_id": int(rid),
                   "start_time": int(k0["start_time"]), "track": k0["track"],
                   "race_no": int(k0["race_no"]), "laji": "kaksari", "pool_id": k0["pool_id"],
                   "no_a": a, "no_b": b, "hevoset": f"{p['horse_a']} + {p['horse_b']}",
                   "panos": stake, "kerroin_peli": float(p["kak_odds"]), "p_malli": float(p["p"]),
                   "ev_peli": float(p["ev"]), "muistiinpano": f"botti {tid or ''}".strip()})
        notify(f"PELATTU kaksari {k0['track']} L{int(k0['race_no'])}: {desc}, {total:.2f} €")
    except Exception as e:
        log({**rowb, "tulos": "virhe", "viesti": str(e)[:300]})


# ---------------------------------------------------------------- silmukka

def upcoming_starts(maat, day):
    """Alkamattomien lähtöjen (race_id, start_ms) päivän välimuisteista."""
    now_ms = time.time() * 1000
    out = []
    for m in maat:
        p = L._cache_path(m, day)
        if os.path.exists(p):
            t = pd.read_pickle(p)["t"]
            u = t.drop_duplicates("race_id")[["race_id", "start_time"]]
            u = u[pd.to_numeric(u["start_time"], errors="coerce") > now_ms]
            out += [(int(a), float(b)) for a, b in zip(u["race_id"], u["start_time"])]
    return sorted(out, key=lambda x: x[1])


def run_once(maat, day, client, mode):
    """Käsittele lähdöt, joiden alkuun on BOT_LEAD_S…BOT_CUTOFF_S sekuntia."""
    lead, cut = cfg("BOT_LEAD_S", 150), cfg("BOT_CUTOFF_S", 40)
    now_ms = time.time() * 1000
    done = handled_races(day)
    due = [rid for rid, st in upcoming_starts(maat, day)
           if cut * 1000 <= st - now_ms <= lead * 1000 and rid not in done]
    if not due:
        return 0
    res = L.next_races(maat, day, n=len(due) + 2)   # tuoreet kertoimet + livekirjaus
    if "msg" in res:
        print(res["msg"]); return 0
    for rid, r in res["today"].groupby("race_id"):
        if int(rid) in due:
            handle_race(r, day, client, mode)
            handle_kak(res.get("kak"), rid, day, client, cfg("BOT_KAK_MODE", "testi"))
    return len(due)


def loop(maat):
    from . import uiasetukset as U
    client = None
    day = None
    print(f"Botti käynnissä ({', '.join(maat)}). Pysäytys: Ctrl+C. "
          f"Hätäpysäytys: luo tiedosto {STOP}.")
    while True:
        U.reload()                                   # asetusmuutokset käyttöön lennossa
        mode = cfg("BOT_MODE", "testi")
        if day != dt.date.today():
            day = dt.date.today()
            print(f"\n== {day} – tila: {mode}, enint. {cfg('BOT_MAX_STAKE', 10.0):g} €/peli, "
                  f"{cfg('BOT_DAY_MAX', 30.0):g} €/päivä")
            L.next_races(maat, day, n=1, log=False)  # päivän välimuisti (täysi ajo tarvittaessa)
        if client is None:
            try:
                client = Veikkaus()
                client.do_login()
                print(f"Kirjauduttu. Saldo {client.balance():.2f} €")
            except Exception as e:
                print(f"Kirjautuminen ei onnistunut: {e}. Yritän uudelleen 10 min päästä.")
                client = None
                time.sleep(600)
                continue
        try:
            run_once(maat, day, client, mode)
        except Exception as e:
            print(f"[{dt.datetime.now():%H:%M:%S}] virhe silmukassa: {e}")
        ups = [st for rid, st in upcoming_starts(maat, day) if rid not in handled_races(day)]
        if not ups:
            tomorrow = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(9, 0))
            wait = max((tomorrow - dt.datetime.now()).total_seconds(), 60)
            print(f"Päivän lähdöt käsitelty. Jatketaan {tomorrow:%d.%m. klo %H:%M}.")
            time.sleep(min(wait, 3600))
            continue
        secs = (ups[0] - time.time() * 1000) / 1000 - cfg("BOT_LEAD_S", 150)
        time.sleep(min(max(secs, 15), 300))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m aitoto.bot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kirjaudu", action="store_true", help="testaa kirjautuminen ja saldo")
    p.add_argument("--loop", action="store_true", help="pyöri koko päivän")
    p.add_argument("--kerran", action="store_true", help="käsittele nyt pelattavat lähdöt")
    p.add_argument("--maa", default=None, help="esim. FI tai FI,SE (oletus BOT_COUNTRIES)")
    a = p.parse_args(argv)
    maat = [m.strip().upper() for m in a.maa.split(",")] if a.maa else \
        list(cfg("BOT_COUNTRIES", C.LIVE_COUNTRIES))
    if a.kirjaudu:
        v = Veikkaus()
        v.do_login()
        print(f"Kirjautuminen onnistui. Käytettävissä oleva saldo {v.balance():.2f} €")
    elif a.kerran:
        v = Veikkaus()
        v.do_login()
        n = run_once(maat, dt.date.today(), v, cfg("BOT_MODE", "testi"))
        print(f"Käsiteltiin {n} lähtöä." if n else
              f"Ei lähtöjä {cfg('BOT_CUTOFF_S', 40)}–{cfg('BOT_LEAD_S', 150)} s ennen alkua.")
    elif a.loop:
        loop(maat)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
