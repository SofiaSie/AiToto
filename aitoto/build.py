"""Rakentaa välimuistista analyysitaulun `starts` (yksi rivi = yksi hevosen startti).

    python -m aitoto.build            # rakentaa taulun + starts.csv
    python -m aitoto.build inspect    # näyttää Veikkauksen kenttien nimet
    python -m aitoto.build values SE  # kenttien arvot ja täyttöaste maittain
"""

import json
import re
import sys
import datetime as dt

import numpy as np
import pandas as pd

from . import config as C
from . import entities as E
from . import tracks
from .collect import walk_day
from .common import as_bool, Fetcher, connect, items, pick


def _dates(db):
    for (path,) in db.execute("SELECT path FROM raw WHERE path LIKE '/cards/date/%' ORDER BY path"):
        yield dt.date.fromisoformat(path.rsplit("/", 1)[1])


def _num(v):
    try:
        return float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _flag(v, true_values):
    if v is None:
        return None
    key = v.upper() if isinstance(v, str) else v
    if isinstance(key, (dict, list)):
        return None
    if key in ("UNKNOWN", ""):
        return None
    return key in true_values


# maalikamera-osoitteessa on Hippoksen oikea ratakoodi: .../camera/2026-10-18/Y/1
PHOTO_RE = re.compile(r"/camera/\d{4}-\d{2}-\d{2}/([^/]+)/")

KM_RE = re.compile(r"^\s*(\d{1,2}),(\d)\s*([a-zå-ö]*)", re.I)


def parse_km(s):
    """'15,2a' -> (15.2, auto=True, laukka=False). Minuuttiosa jätetään pois."""
    m = KM_RE.match(str(s or ""))
    if not m:
        return None, None, None
    letters = m.group(3).lower()
    return int(m.group(1)) + int(m.group(2)) / 10, "a" in letters, "x" in letters


def _runner_bodies(db, race_ids=None):
    if race_ids is None:
        yield from db.execute("SELECT body FROM raw WHERE path LIKE '/race/%/runners' AND status=200")
        return
    for rid in race_ids:
        row = db.execute("SELECT body FROM raw WHERE path=? AND status=200",
                         (f"/race/{rid}/runners",)).fetchone()
        if row:
            yield row


def prev_rows(db, race_ids=None):
    """Hevosten aiemmat startit (prevStarts) – historia myös keräysjakson ulkopuolelta.
    Poikkeava rivi (esim. puuttuva päivämäärä tai outo kenttä) ohitetaan, ei kaada ajoa."""
    rows, skipped = [], 0
    for (body,) in _runner_bodies(db, race_ids):
        try:
            runners = items(json.loads(body))
        except (TypeError, ValueError, AttributeError):
            skipped += 1; continue
        for r in runners:
            if not isinstance(r, dict):
                continue
            try:
                hid = pick(r, "horse_id") or E.horse_key(pick(r, "horse"), pick(r, "birth_date"),
                                                         r.get("sire"))
            except Exception:
                skipped += 1; continue
            for p in r.get("prevStarts") or []:
                if not isinstance(p, dict):
                    continue
                try:
                    d = dt.datetime.strptime(str(p.get("shortMeetDate") or ""), "%d.%m.%y").date()
                    km, auto, gallop = parse_km(p.get("kmTime"))
                    rows.append({
                        "horse_id": hid, "date": d.isoformat(), "track_abbr": p.get("trackCode"),
                        "prior_id": p.get("priorStartId"), "result": p.get("result"),
                        "distance": _num(p.get("distance")), "km": km, "auto": auto,
                        "gallop": gallop,
                        "barefoot_any": bool(_flag(p.get("frontShoes"), C.BAREFOOT_VALUES)
                                             or _flag(p.get("rearShoes"), C.BAREFOOT_VALUES)),
                        "american_cart": _flag(p.get("specialCart"), C.AMERICAN_CART_VALUES),
                        "driver": p.get("driver"),
                    })
                except Exception:
                    skipped += 1
    if skipped:
        print(f"  (ohitettiin {skipped} poikkeavaa aiempaa starttia)")
    return rows


def _result_positions(s):
    """'5-3-1' -> {5: 1, 3: 2, 1: 3}"""
    if not s:
        return {}
    nums = [int(x) for x in re.findall(r"\d+", str(s))]
    return {n: i + 1 for i, n in enumerate(nums)}


def season(d: dt.date) -> str:
    if d.month in (5, 6, 7, 8, 9):
        return "kesä"
    if d.month in (12, 1, 2, 3):
        return "talvi"
    return "välikausi"


def raw_rows(db, countries=None):
    f = Fetcher(db, offline=True)
    for day in _dates(db):
        for card, race, runners, win_odds in walk_day(f, day, countries=countries or []):
            track = pick(card, "track", "")
            race_id = pick(race, "race_id")
            res_pos = _result_positions(pick(race, "race_result"))
            status = str(pick(race, "race_status", "")).upper()
            finished = bool(res_pos) and status in ("OFFICIAL", "")
            odds = {}
            for o in win_odds:
                n, v = pick(o, "odds_runner"), _num(pick(o, "odds_value"))
                if n is not None and v:
                    odds[int(n)] = v
            race_dist = _num(pick(race, "distance"))
            m = PHOTO_RE.search(str(race.get("photoFinishUrl") or ""))
            photo_code = m.group(1) if m else None
            for r in runners:
                no = pick(r, "runner_no")
                no = int(no) if no is not None else None
                scratched = bool(pick(r, "scratched", False))
                pos = _num(pick(r, "position"))
                if pos is None and finished and not scratched:
                    pos = res_pos.get(no, 99)      # 99 = ei kolmen joukossa
                fs, rs = pick(r, "front_shoes"), pick(r, "rear_shoes")
                bf_front = _flag(fs, C.BAREFOOT_VALUES)
                bf_rear = _flag(rs, C.BAREFOOT_VALUES)
                yield {
                    "date": day.isoformat(),
                    "track": track,
                    "country": str(pick(card, "country", "") or "").upper(),
                    "track_abbr": pick(card, "track_abbr"),
                    "photo_code": photo_code,
                    "track_number": card.get("trackNumber"),
                    "race_id": race_id,
                    "race_no": pick(race, "race_no"),
                    "start_time": race.get("startTime"),
                    "breed": pick(race, "breed"),
                    "start_type": pick(race, "start_type"),
                    "track_condition": pick(race, "track_condition"),
                    "race_distance": race_dist,
                    "runner_no": no,
                    "horse": pick(r, "horse"),
                    "horse_id": pick(r, "horse_id") or
                        E.horse_key(pick(r, "horse"), pick(r, "birth_date"), r.get("sire")),
                    "birth_date": pick(r, "birth_date"),
                    "sire": E.norm_person(r.get("sire")),
                    "dam": E.norm_person(r.get("dam")),
                    "dam_sire": E.norm_person(r.get("damSire")),
                    "trainer_initials": r.get("coachNameInitials"),
                    "driver_initials": r.get("driverNameInitials"),
                    "horse_age": pick(r, "horse_age"),
                    "gender": pick(r, "gender"),
                    "shoe_change": bool(pick(r, "front_changed", False) or
                                        pick(r, "rear_changed", False)),
                    "series": pick(race, "series"),
                    "monte": bool(pick(race, "monte", False)),
                    "race_rider": pick(race, "race_rider"),
                    "driver": E.norm_person(pick(r, "driver")),
                    "trainer": E.norm_person(pick(r, "trainer")),
                    "start_track": pick(r, "start_track"),
                    "runner_distance": _num(pick(r, "runner_distance")) or race_dist,
                    "barefoot_front": bf_front,
                    "barefoot_rear": bf_rear,
                    "american_cart": _flag(pick(r, "cart"), C.AMERICAN_CART_VALUES),
                    "scratched": scratched,
                    "position": pos,
                    "win_odds_raw": odds.get(no),
                    # Veikkaus: 2755 = 27,55 % -> tallennetaan prosentteina
                    "kak_pct": (_num(((r.get("betPercentages") or {}).get("KAK") or {})
                                     .get("percentage")) or np.nan) / 100,
                    "vk_condition": _num(r.get("condition")),
                    "vk_expected": _num(r.get("expectedValue")),
                }


def drop_duplicate_events(df):
    """Tapahtumakortit (Magic Monday, Superlauantai, Toto75 ...), joiden lähdöt ovat samana
    päivänä myös oikean radan kortilla (kuten Ruotsin Xpress/V86): pudotetaan, ettei
    sama lähtö ole datassa kahdesti. Palauttaa (df, pudotetut lähdöt per tapahtumapäivä)."""
    ev = df["track"].map(tracks.canonical).isin(tracks.EVENT_NAMES)
    if not ev.any():
        return df, pd.DataFrame()
    # tupla = sama hevonen samana päivänä myös tavallisella kortilla JA lähes samaan aikaan
    # (Kunkkareissa samat hevoset ajavat erän ja finaalin samana päivänä -> eri lähtöjä)
    e = df.loc[ev, ["race_id", "date", "horse_id", "start_time"]].reset_index()
    n = df.loc[~ev, ["date", "horse_id", "start_time"]].rename(columns={"start_time": "st_n"})
    m = e.merge(n, on=["date", "horse_id"], how="inner")
    st_e = pd.to_numeric(m["start_time"], errors="coerce")
    st_n = pd.to_numeric(m["st_n"], errors="coerce")
    same = (st_e - st_n).abs() <= 10 * 60 * 1000          # enintään 10 min ero
    same |= st_e.isna() | st_n.isna()                      # ei lähtöaikaa -> hevonen ratkaisee
    dup_idx = set(m.loc[same, "index"])
    dup = pd.Series(df.index.isin(dup_idx), index=df.index)
    share = dup[ev].groupby(df.loc[ev, "race_id"]).mean()
    drop_races = set(share[share >= 0.5].index) & set(df.loc[ev, "race_id"])
    gone = (df[df["race_id"].isin(drop_races)].drop_duplicates("race_id")
            .groupby(["date", "track"]).size().rename("lähtöjä").reset_index())
    return df[~df["race_id"].isin(drop_races)].copy(), gone


def resolve_by_prev(df, prev_tracks):
    """Tapahtumapäivän rata hevosten myöhempien starttien prevStarts-tiedoista:
    sama hevonen ja päivä -> ratakoodi (trackCode) -> radan nimi."""
    if prev_tracks is None or prev_tracks.empty:
        return df
    ev = (df["track"] == df["meeting_name"]) & \
        df["meeting_name"].map(tracks.canonical).isin(tracks.EVENT_NAMES)
    if not ev.any():
        return df
    normal = df[~df["meeting_name"].map(tracks.canonical).isin(tracks.EVENT_NAMES)]
    abbr2name = normal.dropna(subset=["track_abbr"]).groupby("track_abbr")["track"].agg(
        lambda s: s.mode().iat[0])
    p = prev_tracks.copy()
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p["rata"] = p["track_abbr"].map(abbr2name)
    m = df.loc[ev, ["date", "meeting_name", "horse_id"]].merge(
        p.dropna(subset=["rata"]), on=["horse_id", "date"], how="inner")
    if m.empty:
        return df
    best = m.groupby(["date", "meeting_name"])["rata"].agg(lambda s: s.mode().iat[0])
    for (d, name), rata in best.items():
        sel = ev & (df["date"] == d) & (df["meeting_name"] == name)
        df.loc[sel, "track"] = rata
    return df


def add_features(df: pd.DataFrame, prev=None, weather=None, prev_tracks=None) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    d = df["date"].dt.date
    df["season"] = d.map(season)
    df["month"] = df["date"].dt.month
    # Tapahtuman nimi (Kunkkarit, Toto75, ...) -> oikea rata.
    # 1) Hippoksen ratakoodi maalikameran osoitteesta, 2) Veikkauksen lyhenne.
    # Koodin yleisin nimi on radan nimi, koska tavallisia ravipäiviä on eniten.
    df["meeting_name"] = df["track"]
    meet = df.drop_duplicates(["date", "meeting_name", "photo_code"])
    # tapahtumanimet eivät kelpaa radan nimeksi (muuten Cityravit -> "Kunkkarit")
    meet = meet[~meet["meeting_name"].map(tracks.canonical).isin(tracks.EVENT_NAMES)]
    for key in ("photo_code", "track_number", "track_abbr"):
        if df[key].notna().any():
            real = meet.dropna(subset=[key]).groupby(key)["meeting_name"].agg(
                lambda s: s.mode().iat[0])
            mapped = df[key].map(real)
            # vain tapahtumanimet (Kunkkarit, Toto75, ...) muunnetaan radaksi
            unresolved = ((df["track"] == df["meeting_name"])
                          & df["meeting_name"].map(tracks.canonical).isin(tracks.EVENT_NAMES))
            df.loc[unresolved & mapped.notna(), "track"] = mapped
    df = resolve_by_prev(df, prev_tracks)
    df["track"] = [tracks.MEETING_OVERRIDES.get((m, d.year), t)
                   for m, d, t in zip(df["meeting_name"], df["date"], df["track"])]
    df["special_meeting"] = (df["meeting_name"].map(tracks.canonical)
                             != df["track"].map(tracks.canonical))
    df["track_canon"] = df["track"].map(tracks.canonical)
    df["track_group"] = df["track"].map(tracks.track_group)
    df["open_stretch"] = df["track"].map(tracks.open_stretch)

    # Kertoimien yksikkö
    div = C.ODDS_DIVISOR
    if div == "auto":
        med = df["win_odds_raw"].dropna().median()
        div = 100 if med and med > 30 else 1
    df["win_odds"] = df["win_odds_raw"] / div

    # Tasoitusajo = lähdössä eri matkoja
    spread = df.groupby("race_id")["runner_distance"].transform(lambda s: s.max() - s.min())
    by_text = df["series"].fillna("").str.lower().str.contains("tasoitus")
    df["race_type"] = (by_text | (spread > 0)).map({True: "tasoitus", False: "ryhmä"})
    df["handicap_m"] = df["runner_distance"] - df.groupby("race_id")["runner_distance"].transform("min")

    # Kengät
    def shoes(row):
        f, r = row["barefoot_front"], row["barefoot_rear"]
        if f is None and r is None:
            return None
        return {(True, True): "kengättä", (True, False): "edestä", (False, True): "takaa"}.get(
            (bool(f), bool(r)), "kengät")
    df["shoes"] = df.apply(shoes, axis=1)
    df["barefoot_any"] = df["shoes"].isin(["kengättä", "edestä", "takaa"])

    # Hevoskohtainen historia: omat startit + Veikkauksen prevStarts
    df = df.sort_values(["horse_id", "date", "race_no"]).reset_index(drop=True)
    g = df.groupby("horse_id", sort=False)
    df["prior_starts"] = g.cumcount()
    hist = pd.concat([
        prev[["horse_id", "date", "barefoot_any", "american_cart"]] if prev is not None else None,
        df[["horse_id", "date", "barefoot_any", "american_cart"]],
    ]).drop_duplicates(["horse_id", "date"], keep="last")
    hist["american_cart"] = as_bool(hist["american_cart"])
    hist["barefoot_any"] = as_bool(hist["barefoot_any"])
    hist = hist.sort_values(["horse_id", "date"])
    hg = hist.groupby("horse_id", sort=False)
    hist["h_n"] = hg.cumcount() + 1
    hist["h_bf"] = hg["barefoot_any"].cummax()
    hist["h_cart"] = hg["american_cart"].cummax()
    m = pd.merge_asof(
        df[["date", "horse_id"]].reset_index().sort_values("date"),
        hist[["date", "horse_id", "h_n", "h_bf", "h_cart"]].sort_values("date"),
        on="date", by="horse_id", allow_exact_matches=False,
    ).set_index("index").sort_index()
    df["history_starts"] = m["h_n"].fillna(0).astype(int)
    prev_bf = as_bool(m["h_bf"])
    prev_cart = as_bool(m["h_cart"])
    enough = df["history_starts"] >= 3   # "eka kerta" vain kun historiaa tiedetään
    df["barefoot_status"] = None
    df.loc[enough & df["barefoot_any"] & ~prev_bf, "barefoot_status"] = "eka kerta"
    df.loc[df["barefoot_any"] & prev_bf, "barefoot_status"] = "aiemminkin"
    df.loc[~df["barefoot_any"] & df["shoes"].notna(), "barefoot_status"] = "kengät"
    df["cart_status"] = None
    ac = as_bool(df["american_cart"])
    df.loc[enough & ac & ~prev_cart, "cart_status"] = "eka kerta"
    df.loc[ac & prev_cart, "cart_status"] = "aiemminkin"
    df.loc[df["american_cart"].notna() & ~ac, "cart_status"] = "tavalliset"

    # Keli-arvio km-ajoista (vain lähdöt, joille Veikkaus antaa prevStarts-tiedot)
    df = df.merge(keli_index(prev), on=["date", "track_abbr"], how="left")
    # Sää (Ilmatieteen laitos), jos `python -m aitoto.weather` on ajettu
    if weather is not None and not weather.empty:
        df = df.merge(weather, on=["track_canon", "date"], how="left")
        df["saa"] = df.apply(saa_class, axis=1)
    # Valmentajavaihdos ja tauot: vain ajetut startit (ei poisjääneitä)
    run = df[~df["scratched"]].sort_values(["horse_id", "date", "race_no"])
    g = run.groupby("horse_id", sort=False)
    prev_tr = g["trainer"].shift()
    df["prev_trainer"] = prev_tr
    df["trainer_change"] = df["prev_trainer"].notna() & (df["prev_trainer"] != df["trainer"])
    df["trainer_from"] = df["prev_trainer"].where(df["trainer_change"])
    df["trainer_to"] = df["trainer"].where(df["trainer_change"])
    run = df[~df["scratched"]].sort_values(["horse_id", "date", "race_no"])
    block = run["trainer_change"].astype(int).groupby(run["horse_id"]).cumsum()
    df["starts_with_trainer"] = run.groupby([run["horse_id"], block]).cumcount() + 1

    # Tauko: päivät edellisestä startista (myös prevStarts-historiasta)
    dates = pd.concat([
        prev[["horse_id", "date"]] if prev is not None else None,
        run[["horse_id", "date"]],
    ]).drop_duplicates().sort_values("date")
    dates["prev_date"] = dates["date"]
    m = pd.merge_asof(
        run[["date", "horse_id"]].reset_index().sort_values("date"),
        dates[["date", "horse_id", "prev_date"]], on="date", by="horse_id",
        allow_exact_matches=False,
    ).set_index("index")
    df["days_off"] = (m["date"] - m["prev_date"]).dt.days
    df["prev_date"] = m["prev_date"]
    lay = df["days_off"] > C.LAYOFF_DAYS
    df["layoff_type"] = None
    df.loc[lay, "layoff_type"] = [layoff_type(a, b) for a, b in
                                  zip(df.loc[lay, "prev_date"], df.loc[lay, "date"])]
    # startti numero tauon jälkeen: 1 = ensimmäinen startti tauon jälkeen
    run = df[~df["scratched"]].sort_values(["horse_id", "date", "race_no"])
    lay_r = (run["days_off"] > C.LAYOFF_DAYS)
    lblock = lay_r.astype(int).groupby(run["horse_id"]).cumsum()
    n_after = run.groupby([run["horse_id"], lblock]).cumcount() + 1
    df["start_after_layoff"] = n_after.where(lblock > 0)
    df["layoff_phase"] = None
    df.loc[df["start_after_layoff"] == 1, "layoff_phase"] = "1. tauon jälkeen"
    df.loc[df["start_after_layoff"] == 2, "layoff_phase"] = "2. tauon jälkeen"
    df.loc[df["start_after_layoff"] == 3, "layoff_phase"] = "3. tauon jälkeen"
    df.loc[df["days_off"].notna() & (df["start_after_layoff"].isna()
                                     | (df["start_after_layoff"] > 3)), "layoff_phase"] = "normaali"

    # Tulos ja tuotto 1 € voittajapanoksella
    df["win"] = df["position"] == 1
    playable = ~df["scratched"] & df["win_odds"].notna() & df["position"].notna()
    df["playable"] = playable
    df["ret"] = (df["win"] * df["win_odds"]) - 1.0
    df.loc[~playable, "ret"] = None

    # Markkinan arvio voittotodennäköisyydestä (kertoimista, lähdön sisällä normalisoitu)
    inv = (1 / df["win_odds"]).where(playable)
    df["p_market"] = inv / inv.groupby(df["race_id"]).transform("sum")

    # Valmentajan tilastot ENNEN kyseistä päivää (ei kurkistusta tulevaan)
    t = df[playable].groupby(["trainer", "date"]).agg(
        n=("win", "size"), w=("win", "sum"), e=("p_market", "sum"),
        r=("ret", "sum")).reset_index().sort_values(["trainer", "date"])
    tg = t.groupby("trainer")
    for c in ("n", "w", "e", "r"):
        t["t_" + c] = tg[c].cumsum() - t[c]
    t["t_ae"] = t["t_w"] / t["t_e"].where(t["t_e"] > 0)
    t["t_roi"] = t["t_r"] / t["t_n"].where(t["t_n"] > 0)
    t["t_pop"] = t["t_e"] / t["t_n"].where(t["t_n"] > 0)   # hevosten keskim. markkinatod.
    df = df.merge(t[["trainer", "date", "t_n", "t_ae", "t_roi", "t_pop"]],
                  on=["trainer", "date"], how="left")
    # Edellisen valmentajan tilastot vaihtohetkellä
    prevt = t.rename(columns={"trainer": "trainer_from", "t_n": "from_n", "t_ae": "from_ae",
                              "t_roi": "from_roi"})[["trainer_from", "date", "from_n", "from_ae",
                                                     "from_roi"]].sort_values("date")
    ch = df[df["trainer_change"]][["trainer_from", "date"]].reset_index().sort_values("date")
    ch = pd.merge_asof(ch, prevt, on="date", by="trainer_from").set_index("index")
    for c in ("from_n", "from_ae", "from_roi"):
        df[c] = ch[c]
    return df


def layoff_type(prev_date, date):
    """Kesätauko (heinäkuu tauon aikana), talvitauko (tammikuu), muu."""
    months = set(pd.period_range(prev_date + pd.Timedelta(days=1), date, freq="M").month)
    if 1 in months:
        return "talvitauko"
    if 7 in months:
        return "kesätauko"
    return "muu tauko"


def saa_class(r):
    """Sääluokka ravipäivälle: sade ravipäivänä + edellisenä päivänä, lämpötila."""
    rain, t = r.get("sade_2pv"), r.get("lampo")
    if pd.isna(rain) and pd.isna(t):
        return None
    winter = r["date"].month in (11, 12, 1, 2, 3)
    if winter and not pd.isna(t) and t > 0 and not pd.isna(rain) and rain >= 1:
        return "suojasää"
    if pd.isna(rain):
        return None
    if rain >= 5:
        return "märkä"
    if rain < 0.5:
        return "kuiva"
    return "kostea"


def keli_index(prev, min_horses=12):
    """Arvioi radan kelin päivän km-ajoista.

    Jokaisen hevosen km-aikaa verrataan sen omaan tasoon (mediaani, sama lähtötapa,
    matka huomioiden). Jos saman ravipäivän hevoset ajoivat selvästi omaa tasoaan
    hitaammin, rata oli raskas. Veikkauksen data ei kerro keliä suoraan.
    """
    cols = ["date", "track_abbr", "keli_index", "keli"]
    if prev is None or prev.empty:
        return pd.DataFrame(columns=cols)
    p = prev.dropna(subset=["km"]).copy()
    p = p[~p["gallop"].astype(bool) & (p["result"].astype(str).str.lower() != "kl")]
    p = p.drop_duplicates(["horse_id", "date"])
    p["km_adj"] = p["km"] - 0.002 * (p["distance"].fillna(2100) - 2100)  # ~1 s/km per 500 m
    grp = p.groupby(["horse_id", "auto"])["km_adj"]
    p["n_h"] = grp.transform("size")
    p["resid"] = p["km_adj"] - grp.transform("median")
    p = p[p["n_h"] >= 3]
    day = p.groupby(["date", "track_abbr"]).agg(keli_index=("resid", "median"), n=("resid", "size"))
    day = day[day["n"] >= min_horses].reset_index()
    if day.empty:
        return pd.DataFrame(columns=cols)
    pct = day["keli_index"].rank(pct=True, method="average")
    day["keli"] = "normaali"
    day.loc[pct >= 0.85, "keli"] = "raskas"   # hitain 15 % ravipäivistä
    day.loc[pct <= 0.15, "keli"] = "nopea"    # nopein 15 %
    day["date"] = pd.to_datetime(day["date"])
    return day[cols]


def inspect(db):
    print("Esimerkkikentät välimuistista:\n")
    for label, like in [("ravipäivä", "/cards/date/%"), ("lähdöt", "/card/%/races"),
                        ("hevoset", "/race/%/runners"), ("poolit", "/race/%/pools"),
                        ("kertoimet", "/pool/%/odds")]:
        row = db.execute("SELECT body FROM raw WHERE path LIKE ? AND status=200 LIMIT 1",
                         (like,)).fetchone()
        if not row:
            print(f"{label}: ei dataa"); continue
        data = json.loads(row[0])
        first = (items(data) or [data])[0]
        print(f"{label}: {sorted(first.keys()) if isinstance(first, dict) else first}")
        print(json.dumps(first, ensure_ascii=False)[:600], "\n")


def win_pool_sales(db):
    """Voittajapoolin vaihto lähdöittäin (€): {race_id: netSales}."""
    out = {}
    for path, body in db.execute("SELECT path, body FROM raw WHERE path LIKE '/race/%/pools' "
                                 "AND status=200"):
        rid = path.split("/")[2]
        for p in items(json.loads(body)):
            if str(p.get("poolType", "")).upper() in C.WIN_POOL_TYPES:
                v = _num(p.get("netSales"))
                if v:
                    out[rid] = v / C.WIN_POOL_DIVISOR
                break
    return out


def runner_keys(db, n=3000):
    """Mitä kenttiä hevosriveillä on JÄLKIKÄTEEN haetuissa (ratkenneissa) lähdöissä:
    löytyykö km-aika, laukka- tai hylkäysmerkintä myös historiasta?

    python -m aitoto.build runnerkeys
    """
    from collections import Counter
    keys, samples, n_rows, n_prev = Counter(), {}, 0, 0
    for (body,) in db.execute("SELECT body FROM raw WHERE path LIKE '/race/%/runners' "
                              "AND status=200 ORDER BY rowid DESC LIMIT ?", (n,)):
        for r in items(json.loads(body)):
            if not isinstance(r, dict):
                continue
            n_rows += 1
            n_prev += bool(r.get("prevStarts"))
            for k, v in r.items():
                if v not in (None, "", [], {}):
                    keys[k] += 1
                    if k not in samples and not isinstance(v, (list, dict)):
                        samples[k] = v
    print(f"{n_rows} hevosriviä viimeisimmistä {n} lähdöstä, prevStarts mukana {n_prev / max(n_rows, 1):.0%}:lla\n")
    hint = ("km", "time", "result", "gallop", "break", "disq", "place", "finish", "position",
            "aika", "tulos", "laukka", "status", "code")
    for k, c in keys.most_common():
        mark = "  <--" if any(h in k.lower() for h in hint) else ""
        print(f"  {k:28s} {100 * c / max(n_rows, 1):5.0f} %   esim. {str(samples.get(k, '[lista/olio]'))[:40]}{mark}")
    print("\nJos <-- merkityissä on km-aika tai laukka/hylkäys (esim. 'kmTime', 'resultCode'),")
    print("historian voi rakentaa kaikista lähdöistä eikä vain prevStarts-tiedoista.")


def values(db, country="FI", n_races=300):
    """Näytä, mitä arvoja kentissä oikeasti esiintyy yhden maan lähdöissä.

    python -m aitoto.build values SE
    """
    from collections import Counter
    country = (country or "FI").upper()
    # maan ravipäivät -> lähdöt (uusimmat ensin)
    cards = []
    for path, body in db.execute(
            "SELECT path, body FROM raw WHERE path LIKE '/cards/date/%' AND status=200 "
            "ORDER BY path DESC"):
        for c in items(json.loads(body)):
            if str(pick(c, "country", "") or "").upper() == country:
                cards.append(pick(c, "card_id"))
    race_ids, races = [], []
    for cid in cards:
        row = db.execute("SELECT body FROM raw WHERE path=? AND status=200",
                         (f"/card/{cid}/races",)).fetchone()
        if row:
            for r in items(json.loads(row[0])):
                races.append(r)
                race_ids.append(pick(r, "race_id"))
        if len(race_ids) >= n_races:
            break
    if not race_ids:
        print(f"Maalle {country} ei löydy haettuja lähtöjä. Hae ensin: "
              f"python -m aitoto.collect ALKU LOPPU --maat {country}")
        return
    run_f = ["frontShoes", "rearShoes", "frontShoesChanged", "specialCart", "gender",
             "condition", "coachName", "driverName", "sire"]
    race_f = ["startType", "breed", "raceRider", "monte", "raceStatus", "trackProfile",
              "distance"]
    cnt = {k: Counter() for k in run_f + race_f}
    filled = Counter()
    results, prev, n_run = [], None, 0
    for rid in race_ids:
        row = db.execute("SELECT body FROM raw WHERE path=? AND status=200",
                         (f"/race/{rid}/runners",)).fetchone()
        if not row:
            continue
        for r in items(json.loads(row[0])):
            n_run += 1
            for k in run_f:
                v = r.get(k)
                if v not in (None, "", "UNKNOWN"):
                    filled[k] += 1
                if k not in ("coachName", "driverName", "sire"):
                    cnt[k][json.dumps(v, ensure_ascii=False)[:60]] += 1
            if prev is None and r.get("prevStarts"):
                prev = r["prevStarts"]
    for r in races:
        for k in race_f:
            cnt[k][json.dumps(r.get(k), ensure_ascii=False)[:60]] += 1
        if len(results) < 8:
            results.append(r.get("toteResultString"))
    print(f"Maa {country}: {len(race_ids)} lähtöä, {n_run} hevosta (uusimmat)\n")
    print("Täyttöaste (ei tyhjä / UNKNOWN):")
    for k in run_f:
        print(f"  {k}: {100 * filled[k] / max(n_run, 1):.0f} %")
    print()
    for k, c in cnt.items():
        if c:
            print(f"{k}: {dict(c.most_common(8))}")
    print("\ntoteResultString esimerkit:", results)
    print("\nprevStarts (yhden hevosen kaksi viimeisintä):")
    print(json.dumps(prev[:2] if isinstance(prev, list) else prev, ensure_ascii=False,
                     indent=1)[:2500])


def _safe_replace(db, table, df):
    """Kirjoita taulu ensin väliaikaisena ja vaihda vasta onnistuneen kirjoituksen jälkeen:
    jos kirjoitus kaatuu, vanha taulu jää ehjäksi. Näyttää kaatumisen todellisen syyn."""
    tmp = f"{table}__uusi"
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:          # sekatyypit (esim. Timestamp + teksti) tekstiksi
            kinds = out[c].dropna().map(type).unique()
            if len(kinds) > 1 or (len(kinds) == 1 and kinds[0] not in (str, int, float, bool)):
                out[c] = out[c].map(lambda v: None if v is None or v != v else str(v))
    try:
        db.execute(f"DROP TABLE IF EXISTS {tmp}")
        out.to_sql(tmp, db, if_exists="replace", index=False, chunksize=20_000)
    except Exception as e:
        cause = e.__cause__ or e
        db.execute(f"DROP TABLE IF EXISTS {tmp}")
        raise SystemExit(f"\nTaulun {table} kirjoitus epäonnistui: {cause}\n"
                         "Vanha taulu on tallessa. Jos syy on 'database is locked', odota että "
                         "toinen ajo (live/seuranta) päättyy ja yritä uudelleen. Jos 'disk is full', "
                         "vapauta levytilaa.")
    db.execute(f"DROP TABLE IF EXISTS {table}")
    db.execute(f"ALTER TABLE {tmp} RENAME TO {table}")
    db.commit()


def _replace_rows(db, table, df, key, values):
    """Korvaa taulusta vain rivit, joiden `key` on `values`-joukossa (kevyt päivitys)."""
    if not db.execute("SELECT name FROM sqlite_master WHERE name=?", (table,)).fetchone():
        df.to_sql(table, db, if_exists="replace", index=False); return
    cols = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
    if set(df.columns) - set(cols):     # sarakkeet muuttuneet -> koko taulu uudelleen
        old = pd.read_sql(f"SELECT * FROM {table}", db)
        old = old[~old[key].isin(values)]
        df = df.copy()
        for c in df.columns:                 # päivämäärät tekstiksi kuten taulussa
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        pd.concat([old, df], ignore_index=True).to_sql(table, db, if_exists="replace", index=False)
        return
    db.execute("DROP TABLE IF EXISTS _keys")
    db.execute("CREATE TEMP TABLE _keys (k TEXT PRIMARY KEY)")
    db.executemany("INSERT OR IGNORE INTO _keys VALUES (?)", [(str(v),) for v in values])
    db.execute(f"DELETE FROM {table} WHERE CAST({key} AS TEXT) IN (SELECT k FROM _keys)")
    db.execute("DROP TABLE _keys")
    db.commit()
    df.to_sql(table, db, if_exists="append", index=False)


def main(countries=None, light=False):
    """light=True (live): rakennetaan vain annetut maat ja päivitetään vain niiden rivit.
    Ei entiteettitauluja eikä starts.csv:tä -> nopea ja vähän muistia."""
    db = connect()
    if len(sys.argv) > 1 and sys.argv[1] == "inspect":
        inspect(db); return
    if len(sys.argv) > 1 and sys.argv[1] == "runnerkeys":
        runner_keys(db); return
    if len(sys.argv) > 1 and sys.argv[1] == "values":
        values(db, sys.argv[2] if len(sys.argv) > 2 else "FI"); return
    df = pd.DataFrame(raw_rows(db, countries))
    if df.empty:
        print("Ei dataa. Aja ensin: python -m aitoto.collect ALKU LOPPU"); return
    df, gone = drop_duplicate_events(df)
    wp = win_pool_sales(db)
    df["win_pool"] = df["race_id"].astype(str).map(wp)
    prev = pd.DataFrame(prev_rows(db, df["race_id"].unique() if light else None))
    if not prev.empty:
        prev = prev.drop_duplicates(["horse_id", "prior_id"])
        prev["date"] = pd.to_datetime(prev["date"])
        if light:
            _replace_rows(db, "prev_starts", prev, "horse_id", prev["horse_id"].unique())
        else:
            _safe_replace(db, "prev_starts", prev)
    weather = None
    if db.execute("SELECT name FROM sqlite_master WHERE name='weather'").fetchone():
        weather = pd.read_sql("SELECT track_canon, date, sade_2pv, lampo FROM weather", db,
                              parse_dates=["date"])
    # tapahtumapäivien radat prevStarts-tiedoista (kevyessä buildissa tallennetusta taulusta)
    prev_tracks = None
    if not light and not prev.empty:
        prev_tracks = prev[["horse_id", "date", "track_abbr"]]
    elif db.execute("SELECT name FROM sqlite_master WHERE name='prev_starts'").fetchone():
        evd = sorted({str(x)[:10] for x in df.loc[df["track"].map(tracks.canonical)
                                                   .isin(tracks.EVENT_NAMES), "date"]})
        if evd:
            prev_tracks = pd.read_sql(
                "SELECT horse_id, date, track_abbr FROM prev_starts WHERE substr(date,1,10) IN "
                f"({','.join('?' * len(evd))})", db, params=evd)
    df = add_features(df, prev if not prev.empty else None, weather, prev_tracks)
    if light:
        _replace_rows(db, "starts", df, "country", df["country"].unique())
        return
    _safe_replace(db, "starts", df)
    horses, trs, drs = E.build_tables(df, db)
    print(f"Tunnistus: {len(horses)} hevosta, {len(trs)} valmentajaa, {len(drs)} kuskia "
          f"(python -m aitoto.entities)")
    df.to_csv("starts.csv", index=False)
    print("Lähtöjä tuloksella:", df.loc[df["position"].notna(), "race_id"].nunique(),
          "/", df["race_id"].nunique())
    print(f"Aiempia startteja (prevStarts): {len(prev)}")
    fi = df[df["country"] == "FI"] if "country" in df else df
    print(f"Keli-arvio saatu {fi['keli'].notna().mean():.0%}:lle Suomen starteista:",
          fi["keli"].value_counts().to_dict())
    if "saa" in df:
        print(f"Sää saatu {fi['saa'].notna().mean():.0%}:lle Suomen starteista:",
              fi["saa"].value_counts().to_dict())
    else:
        print("Säädataa ei vielä ole: aja 'python -m aitoto.weather' ja sitten build uudelleen")
    bf = df[df["shoes"].notna()].groupby(df["date"].dt.month)["barefoot_any"].mean()
    print("Kengättä-osuus kuukausittain (%):", (100 * bf).round(1).to_dict())
    empty = [c for c in ["driver", "trainer", "start_track", "shoes", "american_cart",
                         "keli", "win_odds", "position"] if df[c].isna().all()]
    print(f"{len(df)} starttia, {df['playable'].sum()} pelattavaa (kerroin + tulos).")
    if "win_pool" in df and df["win_pool"].notna().any():
        wpc = df.drop_duplicates("race_id").groupby("country")["win_pool"]
        print("Voittajapoolin vaihto per lähtö (mediaani €, osuus lähdöistä jolla tieto): "
              + ", ".join(f"{k} {v.median():,.0f} € ({v.notna().mean():.0%})"
                          for k, v in wpc if v.notna().any())
              + "  <- tarkista Veikkauksen sivulta, että suuruusluokka on oikea")
    if empty:
        print("HUOM: tyhjät sarakkeet:", ", ".join(empty),
              "-> aja 'python -m aitoto.build inspect' ja korjaa nimet config.py:hin")
    for maa, g in (df.groupby("country") if "country" in df else [("", df)]):
        unknown = sorted(set(g.loc[g["track_group"] == "keski", "track_canon"].dropna()))
        if maa == "FI" or len(unknown) <= 15:
            print(f"Keskikastiin luokitellut radat {maa}:", ", ".join(t.title() for t in unknown))
        else:
            print(f"Keskikastiin luokitellut radat {maa}: {len(unknown)} rataa "
                  f"(lisää tracks.GROUPS, jos haluat jaon pitkä/lyhyt)")
    if len(gone):
        print("\nTapahtumakortit, joiden lähdöt ovat jo oikean radan kortilla (pudotettu "
              "tuplina, kuten Ruotsin Xpress):")
        gone["date"] = pd.to_datetime(gone["date"]).dt.date
        print(gone.sort_values("date").to_string(index=False))
    sp = (df[df["special_meeting"]].drop_duplicates(["date", "meeting_name"])
            [["date", "meeting_name", "track_abbr", "track"]])
    if not sp.empty:
        print("\nTapahtumapäivät ja niille päätelty rata (korjaa tarvittaessa "
              "tracks.MEETING_OVERRIDES):")
        sp["date"] = sp["date"].dt.date
        print(sp.sort_values("date").to_string(index=False))
    mc = df["meeting_name"].map(tracks.canonical)
    # Cityravit ja Jääravit ovat itse tilapäisiä ratoja -> ei tarvitse oikeaa rataa
    ev = df[mc.isin(tracks.EVENT_NAMES) & ~mc.isin(tracks.SPECIAL_TRACKS - {"kunkkarit", "toto75"})
            & ~df["special_meeting"]]
    if not ev.empty:
        ev = (ev.drop_duplicates(["date", "meeting_name"])
                [["date", "meeting_name", "track_abbr", "photo_code", "track_number"]])
        ev["date"] = ev["date"].dt.date
        print("\nTapahtumapäivät, joille rataa EI löytynyt (lisää tracks.MEETING_OVERRIDES):")
        print(ev.sort_values("date").to_string(index=False))


if __name__ == "__main__":
    main()
