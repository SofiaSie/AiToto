"""Omat, oikeasti pelatut pelit (käyttöliittymän Pelasin-nappi).

Kirjaus: live/omat_pelit.csv, yksi rivi per pelattu voittaja tai kaksaripari.
Tilitys käyttää lopullista kerrointa (sen Veikkaus maksaa), kun tulos on haettu
(python -m aitoto.live results tai käyttöliittymän Hae tulokset). Jos lopullinen
kerroin puuttuu, käytetään pelattaessa näkynyttä ja rivi merkitään.

    python -m aitoto.omat            # yhteenveto komentoriviltä
"""

import datetime as dt
import os

import numpy as np
import pandas as pd

from . import config as C
from .common import connect

OMAT = os.path.join("live", "omat_pelit.csv")
COLS = ["kirjattu", "date", "country", "race_id", "start_time", "track", "race_no", "laji",
        "pool_id", "no_a", "no_b", "hevoset", "panos", "kerroin_peli", "p_malli", "ev_peli",
        "muistiinpano"]


def load():
    if not os.path.exists(OMAT):
        return pd.DataFrame(columns=COLS)
    d = pd.read_csv(OMAT)
    return d.reindex(columns=COLS)


def add(row):
    """Lisää yksi pelattu peli. row: dict COLS-avaimilla (puuttuvat tyhjinä)."""
    os.makedirs("live", exist_ok=True)
    r = {k: row.get(k) for k in COLS}
    r["kirjattu"] = r["kirjattu"] or dt.datetime.now(dt.timezone.utc).isoformat()
    pd.DataFrame([r], columns=COLS).to_csv(OMAT, mode="a", index=False,
                                          header=not os.path.exists(OMAT))


def remove(index):
    d = load()
    d.drop(index=index).to_csv(OMAT, index=False)


def already(race_id, laji, no_a, no_b=None):
    d = load()
    if d.empty:
        return False
    m = (_rid(d["race_id"]) == str(int(race_id))) & (d["laji"] == laji) & \
        (pd.to_numeric(d["no_a"], errors="coerce") == no_a)
    if no_b is not None:
        m &= pd.to_numeric(d["no_b"], errors="coerce") == no_b
    return bool(m.any())


def _rid(x):
    return pd.to_numeric(x, errors="coerce").astype("Int64").astype(str)


def settle(db_path=None):
    """Omat pelit tuloksineen. Sarakkeet lisäksi: tila, kerroin_lopullinen, voitto, tulos."""
    d = load()
    if d.empty:
        return d.assign(tila=[], kerroin_lopullinen=[], voitto=[], tulos=[])
    d["panos"] = pd.to_numeric(d["panos"], errors="coerce").fillna(0.0)
    d["kerroin_peli"] = pd.to_numeric(d["kerroin_peli"], errors="coerce")
    d["no_a"] = pd.to_numeric(d["no_a"], errors="coerce")
    d["no_b"] = pd.to_numeric(d["no_b"], errors="coerce")
    con = connect()
    try:
        s = pd.read_sql("SELECT race_id, runner_no, position, win_odds, scratched FROM starts", con)
    except Exception:
        s = pd.DataFrame(columns=["race_id", "runner_no", "position", "win_odds", "scratched"])
    s["race_id"] = _rid(s["race_id"])
    d["race_id"] = _rid(d["race_id"])
    s["runner_no"] = pd.to_numeric(s["runner_no"], errors="coerce")
    s["position"] = pd.to_numeric(s["position"], errors="coerce")
    done = set(s.loc[s["position"].notna(), "race_id"])
    by_race = {rid: g for rid, g in s.groupby("race_id")}
    real = {}
    if (d["laji"] == "kaksari").any():
        try:
            from . import doubles as KAK
            real = KAK.real_pair_odds(db_path or C.DB_PATH)
        except Exception:
            real = {}
    tila, fin, voitto = [], [], []
    for _, r in d.iterrows():
        rid = str(r["race_id"])
        g = by_race.get(rid)
        if rid not in done or g is None:
            tila.append("odottaa"); fin.append(np.nan); voitto.append(np.nan)
            continue
        nums = [r["no_a"]] + ([r["no_b"]] if r["laji"] == "kaksari" else [])
        sc = g[g["runner_no"].isin(nums)]["scratched"].fillna(0).astype(bool)
        if sc.any():
            tila.append("poisjäänyt, panos palautetaan"); fin.append(np.nan); voitto.append(r["panos"])
            continue
        if r["laji"] == "kaksari":
            top2 = set(g.loc[g["position"].isin([1, 2]), "runner_no"].dropna().astype(int))
            hit = top2 == {int(r["no_a"]), int(r["no_b"])}
            a, b = sorted([int(r["no_a"]), int(r["no_b"])])
            k = (real.get(r["pool_id"]) or real.get(str(r["pool_id"])) or {}).get((a, b), np.nan)
        else:
            row = g[g["runner_no"] == r["no_a"]]
            hit = bool(len(row) and row["position"].iat[0] == 1)
            k = float(row["win_odds"].iat[0]) if len(row) else np.nan
        note = ""
        if not np.isfinite(k):
            k, note = r["kerroin_peli"], " (lopullinen kerroin puuttuu, käytetty pelikerrointa)"
        tila.append(("osui" if hit else "ei osunut") + (note if hit else ""))
        fin.append(k)
        voitto.append(r["panos"] * k if hit else 0.0)
    d["tila"], d["kerroin_lopullinen"], d["voitto"] = tila, fin, voitto
    d["tulos"] = d["voitto"] - d["panos"]
    d.loc[d["tila"] == "odottaa", "tulos"] = np.nan
    return d


def summary(d=None, start=None):
    """Kassa ja tulos maittain: {maa: dict}. start = aloituskassa (C.OMA_KASSA_ALKU)."""
    d = settle() if d is None else d
    start = getattr(C, "OMA_KASSA_ALKU", C.SIM_BANK) if start is None else start
    out = {}
    if d.empty:
        return out
    for maa, g in d.groupby(d["country"].fillna("FI")):
        ok = g[g["tila"] != "odottaa"]
        out[maa] = {"pelejä": len(ok), "avoimia": int((g["tila"] == "odottaa").sum()),
                    "avoimet panokset": float(g.loc[g["tila"] == "odottaa", "panos"].sum()),
                    "panokset": float(ok["panos"].sum()), "voitot": float(ok["voitto"].sum()),
                    "tulos": float(ok["tulos"].sum()),
                    "ROI %": 100 * ok["tulos"].sum() / ok["panos"].sum() if ok["panos"].sum() else np.nan,
                    "kassa": start + float(ok["tulos"].sum())
                    - float(g.loc[g["tila"] == "odottaa", "panos"].sum())}
    return out


def main():
    d = settle()
    if d.empty:
        print("Ei omia pelejä vielä."); return
    for maa, s in summary(d).items():
        print(f"{maa}: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                     for k, v in s.items()))
    print(d[["date", "track", "race_no", "laji", "no_a", "no_b", "panos", "kerroin_peli",
             "kerroin_lopullinen", "tila", "tulos"]].to_string(index=False))


if __name__ == "__main__":
    main()
