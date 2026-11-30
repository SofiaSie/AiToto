"""Malli: kaikki tekijät yhdessä kertoimien rinnalla.

    python -m aitoto.model backtest            # opetus < split, testi sen jälkeen
    python -m aitoto.model backtest --split 2025-07-01 --edge 0.15

Malli on ehdollinen logit-malli (Benter-tyyppinen): jokaiselle hevoselle lasketaan
voimaluku = a·log(markkinan todennäköisyys) + muiden tekijöiden vaikutus, ja voitto-
todennäköisyys on voimaluvun osuus lähdön kaikkien hevosten voimaluvuista.
Mukana kertoimet siksi, että malli arvioi vain sen, mitä kertoimet EIVÄT jo kerro.

Kaikki tekijät lasketaan vain kyseistä päivää edeltävästä datasta (ei kurkistusta
tulevaan), joten samoja tekijöitä voi käyttää suoraan live-ennusteissa.

Pelisääntö (0–1 peliä per lähtö): valitaan lähdön hevonen, jolla odotusarvo
EV = p_malli × kerroin − 1 on suurin, ja pelataan vain jos EV ≥ --edge.
Raja-kerroin = (1 + edge) / p_malli: pelaa vain, jos kerroin on vähintään tämä.
Toto-kertoimista on jo vähennetty Veikkauksen osuus, joten raja-kerroin vertautuu
suoraan näytettyyn kertoimeen.
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .common import connect as _dbconnect
from .form import add_form_features
from .horses import harville_top3

K_HORSE = 2.0      # hevosen top3-tasojen tasoitus (odotettuja top3-sijoja)
K_PERSON = 3.0     # valmentajan/kuskin A/E-tasoitus (odotettuja voittoja)

FEATURES = {
    "lp_market": "Markkina: log(kertoimien todennäköisyys)",
    "horse_form": "Hevonen: aiempi top3 vs. kertoimet (kaikki)",
    "horse_form5": "Hevonen: 5 viim. starttia top3 vs. kertoimet",
    "trainer_ae": "Valmentaja: taso (A/E)",
    "trainer_chg": "Valmentajavaihdos (3 ens. starttia)",
    "trainer_chg_diff": "Valmentajavaihdos: uuden ja vanhan tasoero",
    "driver_ae": "Kuski: taso (A/E)",
    "driver_chg": "Kuskinvaihdos",
    "driver_chg_diff": "Kuskinvaihdos: uuden ja vanhan tasoero",
    "layoff1": "1. startti tauon jälkeen",
    "layoff2": "2. startti tauon jälkeen",
    "barefoot": "Kengättä (osittain tai kokonaan)",
    "bf_all": "Kengät: kengättä kaikki jalat",
    "bf_front": "Kengät: kengättä vain edestä",
    "bf_rear": "Kengät: kengättä vain takaa",
    "barefoot_first": "Kengättä ensimmäistä kertaa",
    "shoe_change": "Kengitys muuttunut (Veikkauksen merkintä)",
    "cart_us": "Jenkkikärryt",
    "cart_first": "Jenkkikärryt ensimmäistä kertaa",
    "rainy": "Sateinen sää",
    "rel_shoes": "Hevonen: oma taso tällä kengityksellä",
    "rel_cart": "Hevonen: oma taso näillä kärryillä",
    "rel_saa": "Hevonen: oma taso tässä säässä",
    "rel_trackgroup": "Hevonen: oma taso tällä loppusuoratyypillä",
    "rel_track": "Hevonen: oma taso tällä radalla",
    "rel_post": "Hevonen: oma taso tältä lähtöradalta (auto/voltti)",
    "post_auto_in": "Autolähtö, rata 1–2",
    "post_auto_out": "Autolähtö, rata 7–8",
    "post_auto_back": "Autolähtö, takarivi 9+",
    "post_volt_back": "Volttilähtö, rata 7+",
    "rest_short": "Kunto: lyhyt väli (≤ 10 pv edellisestä startista)",
    "rest_long": "Kunto: pitkähkö väli (21–60 pv)",
    "busy30": "Kunto: vähintään 3 starttia 30 pv aikana",
    "form_km": "Kuntokäyrä: viime km-ajat vs. oma taso (+ = hitaampi)",
    "form_gallop": "Kunto: laukkaherkkyys viime starteissa",
    "form_trial": "Kunto: koelähtö viimeisen 45 pv aikana",
    "form_missing": "Ei km-historiaa (kuntokäyrää ei voitu laskea)",
    "travel_home": "Matka: kotiradalla (valmentajan yleisin rata)",
    "travel_far": "Matka: yli 300 km kotiradalta",
    "tight_gallop": "Hevonen: kaarrelaukkaherkkyys jyrkällä radalla (oma laukka-% ero)",
    "shoes_back": "Kengät takaisin (edellinen startti kengättä, nyt kengillä)",
    "shoe_change_own": "Kengitys muuttunut edellisestä startista (laskettu itse)",
    "pair_occasional": "Valmentaja–kuski: satunnainen pari (alle 5 yhteistä starttia)",
    "pair_regular": "Valmentaja–kuski: vakiopari (20+ yhteistä starttia)",
    "driver_is_trainer": "Kuski on itse valmentaja",
}


# Karsittu malli: tekijät, jotka toistuivat kahdella eri opetusjaksolla (7/2025 ja 1/2025)
CORE = ["lp_market", "trainer_chg", "driver_ae", "bf_all", "bf_front", "bf_rear",
        "cart_us", "rest_short",
        "rest_long", "post_auto_in", "post_auto_back", "post_volt_back"]
# "barefoot" = bf_all + bf_front + bf_rear -> ei samaan malliin niiden kanssa (täysi päällekkäisyys
# tekee keskivirheistä valtavia ja z-arvoista nollan näköisiä)
FEATURE_SETS = {"kaikki": [f for f in FEATURES if f != "barefoot"], "ydin": CORE}


def _core_file(maa):
    return f"ydin_{maa}.json"


def feature_set(name, maa="FI"):
    """Tekijäjoukko. "ydin" = maakohtainen ydin (ydin_XX.json, tehty komennolla
    `model ydin --maa XX`), muuten Suomen ydin."""
    import json, os
    if name == "ydin" and os.path.exists(_core_file(maa)):
        with open(_core_file(maa), encoding="utf-8") as fh:
            feats = json.load(fh)["tekijat"]
        return ["lp_market"] + [f for f in feats if f in FEATURES and f != "lp_market"]
    return FEATURE_SETS[name]


# ---------------------------------------------------------------- data

def load(db, include_future=True, countries=None):
    q, args = "SELECT * FROM starts", ()
    if countries:
        q += f" WHERE country IN ({','.join('?' * len(countries))})"
        args = tuple(countries)
    df = pd.read_sql(q, _dbconnect(db), params=args, parse_dates=["date"])
    df = df[~df["scratched"].astype(bool)]
    if "monte" in df:
        df = df[~df["monte"].fillna(0).astype(bool)]
    df = df[df["breed"].isin(["L", "K"])].copy()
    inv = 1 / df["win_odds"]
    df["p_market"] = inv / inv.groupby(df["race_id"]).transform("sum")
    df["known"] = df["position"].notna() & df["p_market"].notna()
    df["win"] = (df["position"] == 1) & df["known"]
    df["top3"] = (df["position"] <= 3) & df["known"]
    df["e3"] = 0.0
    k = df[df["known"]]
    e3 = pd.Series(0.0, index=k.index)
    for _, idx in k.groupby("race_id").indices.items():
        e3.iloc[idx] = harville_top3(k["p_market"].values[idx])
    df.loc[e3.index, "e3"] = e3
    return df.sort_values(["date", "race_id", "runner_no"]).reset_index(drop=True)


def _asof_window(left, g, keys, cols, window_days):
    """Summat ajalta (päivä − ikkuna, päivä): kumulatiivinen ennen päivää miinus
    kumulatiivinen ikkunan alkuun mennessä. window_days=None = koko historia."""
    g = g.sort_values("date")
    m = pd.merge_asof(left.sort_values("date"), g, on="date", by=keys,
                      allow_exact_matches=False).set_index("index")
    if window_days:
        l2 = left.assign(date=left["date"] - pd.Timedelta(days=window_days))
        m2 = pd.merge_asof(l2.sort_values("date"), g, on="date", by=keys,
                           allow_exact_matches=True).set_index("index")
        m[cols] = m[cols].fillna(0) - m2[cols].reindex(m.index).fillna(0)
    return m


def prior(df, keys, cols, name, window_days=None):
    """Summat avaimittain ENNEN kunkin rivin päivää, valinnaisesti aikaikkunassa."""
    keys = [keys] if isinstance(keys, str) else keys
    d = df[df[keys].notna().all(axis=1)]
    g = d.groupby(keys + ["date"])[cols].sum().reset_index().sort_values("date")
    g[cols] = g.groupby(keys)[cols].cumsum()
    left = df[keys + ["date"]].reset_index().dropna(subset=keys)
    m = _asof_window(left, g, keys, cols, window_days).reindex(df.index)
    return m[cols].fillna(0).clip(lower=0).add_prefix(name + "_")


def person_ae(df, col):
    """log A/E (voitot / markkinan odottamat) henkilölle päivää ennen (C.PERSON_WINDOW_DAYS)."""
    v = df.assign(W=df["win"].astype(float), PW=df["p_market"].where(df["known"], 0.0))
    p = prior(v, col, ["W", "PW"], "x", C.PERSON_WINDOW_DAYS)
    return np.log((p["x_W"] + K_PERSON) / (p["x_PW"] + K_PERSON))


def person_ae_for(df, col_person, col_lookup):
    """Henkilön (col_lookup, esim. edellinen kuski) A/E saman päivän tilanteessa."""
    v = df.assign(W=df["win"].astype(float), PW=df["p_market"].where(df["known"], 0.0))
    d = v[v[col_person].notna()]
    g = d.groupby([col_person, "date"])[["W", "PW"]].sum().reset_index().sort_values("date")
    g[["W", "PW"]] = g.groupby(col_person)[["W", "PW"]].cumsum()
    g = g.rename(columns={col_person: col_lookup})
    left = df[[col_lookup, "date"]].reset_index().dropna(subset=[col_lookup])
    m = _asof_window(left, g, [col_lookup], ["W", "PW"], C.PERSON_WINDOW_DAYS)
    m = m.reindex(df.index)
    return np.log((m["W"].fillna(0).clip(lower=0) + K_PERSON) /
                  (m["PW"].fillna(0).clip(lower=0) + K_PERSON))


def post_bucket(st, n):
    try:
        n = int(n)
    except (TypeError, ValueError):
        return None
    if st == "CAR_START":
        return "auto 1-2" if n <= 2 else "auto 3-6" if n <= 6 else "auto 7-8" if n <= 8 \
            else "auto 9+"
    return "voltti 1-3" if n <= 3 else "voltti 4-6" if n <= 6 else "voltti 7+"


def features(df, db=None):
    df = add_form_features(df, db)
    v = df.assign(T=df["top3"].astype(float), E=df["e3"])
    # hevosen oma taso
    hp = prior(v, "horse_id", ["T", "E"], "h", C.HORSE_WINDOW_DAYS)
    base = (hp["h_T"] + K_HORSE) / (hp["h_E"] + K_HORSE)
    df["horse_form"] = np.log(base)
    df["horse_starts"] = hp["h_E"]
    # 5 viimeistä tulosstarttia ennen päivää
    s2 = v[v["known"]].sort_values(["horse_id", "date"]).copy()
    s2["T5i"] = s2.groupby("horse_id")["T"].transform(lambda x: x.rolling(5, 1).sum())
    s2["E5i"] = s2.groupby("horse_id")["E"].transform(lambda x: x.rolling(5, 1).sum())
    m = pd.merge_asof(df[["horse_id", "date"]].reset_index().sort_values("date"),
                      s2[["horse_id", "date", "T5i", "E5i"]].sort_values("date"),
                      on="date", by="horse_id", allow_exact_matches=False
                      ).set_index("index").reindex(df.index)
    df["horse_form5"] = np.log((m["T5i"].fillna(0) + K_HORSE) / (m["E5i"].fillna(0) + K_HORSE))


    # valmentaja ja vaihdos
    df["trainer_ae"] = person_ae(df, "trainer")
    df = df.sort_values(["horse_id", "date", "race_no"])
    df["prev_trainer_m"] = df.groupby("horse_id")["trainer"].shift()
    df["prev_driver"] = df.groupby("horse_id")["driver"].shift()
    df = df.sort_values(["date", "race_id", "runner_no"])
    chg = df["prev_trainer_m"].notna() & (df["prev_trainer_m"] != df["trainer"])
    blk = chg.astype(int).groupby(df["horse_id"]).cumsum()
    nwith = df.groupby([df["horse_id"], blk]).cumcount() + 1
    recent_chg = (blk > 0) & (nwith <= 3)
    df["trainer_chg"] = recent_chg.astype(float)
    # tasoero: uusi valmentaja vs. edellinen (vaihtohetken edellinen valmentaja)
    df["chg_from"] = df["prev_trainer_m"].where(chg)
    df["chg_from"] = df.groupby([df["horse_id"], blk])["chg_from"].transform("first")
    old_ae = person_ae_for(df, "trainer", "chg_from")
    df["trainer_chg_diff"] = np.where(recent_chg, df["trainer_ae"] - old_ae.fillna(0), 0.0)

    # kuski ja vaihdos
    df["driver_ae"] = person_ae(df, "driver")
    dchg = df["prev_driver"].notna() & (df["prev_driver"] != df["driver"])
    df["driver_chg"] = dchg.astype(float)
    prev_d_ae = person_ae_for(df, "driver", "prev_driver")
    df["driver_chg_diff"] = np.where(dchg, df["driver_ae"] - prev_d_ae.fillna(0), 0.0)

    # tauko
    sal = pd.to_numeric(df.get("start_after_layoff"), errors="coerce")
    df["layoff1"] = (sal == 1).astype(float)
    df["layoff2"] = (sal == 2).astype(float)

    # varusteet
    bf = df["barefoot_any"].fillna(0).astype(bool)
    df["barefoot"] = bf.astype(float)
    df["bf_all"] = (df["shoes"] == "kengättä").astype(float)
    df["bf_front"] = (df["shoes"] == "edestä").astype(float)
    df["bf_rear"] = (df["shoes"] == "takaa").astype(float)
    df["barefoot_first"] = (df.get("barefoot_status") == "eka kerta").astype(float)
    df["shoe_change"] = df.get("shoe_change", 0).fillna(0).astype(float)
    ac = pd.to_numeric(df["american_cart"], errors="coerce")
    df["cart_us"] = (ac == 1).astype(float)
    df["cart_first"] = (df.get("cart_status") == "eka kerta").astype(float)
    saa = df["saa"] if "saa" in df else pd.Series(None, index=df.index)
    df["c_saa"] = saa.map({"kuiva": "kuiva", "kostea": "sateinen", "märkä": "sateinen",
                           "suojasää": "sateinen"})
    df["rainy"] = (df["c_saa"] == "sateinen").astype(float)
    df["c_shoes"] = np.where(df["shoes"].isna(), None, np.where(bf, "kengättä", "kengät"))
    df["c_cart"] = np.where(ac.isna(), None, np.where(ac == 1, "jenkit", "normi"))
    df["c_post"] = [post_bucket(a, b) for a, b in zip(df["start_type"], df["start_track"])]
    df["post_auto_in"] = (df["c_post"] == "auto 1-2").astype(float)
    df["post_auto_out"] = (df["c_post"] == "auto 7-8").astype(float)
    df["post_auto_back"] = (df["c_post"] == "auto 9+").astype(float)
    df["post_volt_back"] = (df["c_post"] == "voltti 7+").astype(float)

    # hevosen oma taso olosuhteittain (suhteessa omaan kokonaistasoon)
    v = df.assign(T=df["top3"].astype(float), E=df["e3"])
    for feat, col in (("rel_shoes", "c_shoes"), ("rel_cart", "c_cart"), ("rel_saa", "c_saa"),
                      ("rel_trackgroup", "track_group"), ("rel_track", "track_canon"),
                      ("rel_post", "c_post")):
        p = prior(v, ["horse_id", col], ["T", "E"], "c", C.HORSE_WINDOW_DAYS)
        lvl = (p["c_T"] + K_HORSE * base) / (p["c_E"] + K_HORSE)
        df[feat] = np.where(df[col].notna(), np.log(lvl / base), 0.0)

    # matka valmentajan päätellystä kotiradasta (vain radat, joilla koordinaatit)
    from . import travel as TR
    homes = TR.home_tracks(df)
    yr = df["date"].dt.year
    h = pd.DataFrame({"trainer": df["trainer"], "year": yr}).merge(
        homes, on=["trainer", "year"], how="left")
    ok = (h["osuus"] >= 0.25).values
    dist = np.array([TR.km(a, b) if o else np.nan
                     for a, b, o in zip(h["kotirata"], df["track_canon"], ok)])
    df["travel_km"] = dist
    df["travel_home"] = (dist < 0.5).astype(float)
    df["travel_far"] = (dist > 300).astype(float)

    from . import gallop as GL
    df["tight_gallop"] = GL.tight_feature(df, db)

    # Kengät takaisin: hevosen edellinen startti kengättä (osittain/kokonaan), nyt kengillä
    o = df.sort_values(["horse_id", "date"])
    prev_bf = o.groupby("horse_id")["barefoot_any"].shift()
    prev_sh = o.groupby("horse_id")["shoes"].shift().reindex(df.index)
    df["shoe_change_own"] = (df["shoes"].notna() & prev_sh.notna()
                             & (df["shoes"] != prev_sh)).astype(float)
    df["shoes_back"] = ((df["shoes"] == "kengät") & (prev_bf.reindex(df.index) == True)) \
        .astype(float)

    # Valmentaja–kuski-pari: yhteiset startit ennen tätä starttia (Ranskan tutkimus: satunnainen
    # tähtikuski yliarvostettu, vakiopari aliarvostettu)
    tr = df["trainer"].fillna("").astype(str).str.strip().str.lower()
    dv = df["driver"].fillna("").astype(str).str.strip().str.lower()
    o = df.assign(_pair=tr + "|" + dv).sort_values(["date", "race_id"])
    n_pair = o.groupby("_pair").cumcount().reindex(df.index)
    same = (tr == dv) & (tr != "")
    known = (tr != "") & (dv != "")
    df["driver_is_trainer"] = same.astype(float)
    df["pair_occasional"] = (known & ~same & (n_pair < 5)).astype(float)
    df["pair_regular"] = (known & ~same & (n_pair >= 20)).astype(float)

    df["lp_market"] = np.log(df["p_market"].clip(lower=1e-4))
    for f in FEATURES:
        df[f] = df[f].replace([np.inf, -np.inf], 0).fillna(0)
    return df


# ---------------------------------------------------------------- malli

def _groups(df):
    rid = df["race_id"].values
    starts = np.r_[0, np.flatnonzero(rid[1:] != rid[:-1]) + 1]
    return starts


def valid_races(df):
    k = df[df["known"]]
    g = k.groupby("race_id").agg(n=("win", "size"), w=("win", "sum"))
    allk = df.groupby("race_id")["known"].all()
    ok = g[(g["n"] >= 4) & (g["w"] == 1)].index.intersection(allk[allk].index)
    return df[df["race_id"].isin(ok)].sort_values(["race_id", "runner_no"])


def fit(df, feats, l2=1.0):
    from scipy.optimize import minimize
    d = valid_races(df)
    X = np.nan_to_num(d[feats].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["win"].values.astype(float)
    st = _groups(d)
    pen = np.array([0.0 if f == "lp_market" else l2 for f in feats])

    def nll(b):
        with np.errstate(all="ignore"):       # numpy 2 / Windows: aiheettomia matmul-varoituksia
            s = np.nan_to_num(X @ b)
        mx = np.maximum.reduceat(s, st)
        e = np.exp(s - np.repeat(mx, np.diff(np.r_[st, len(s)])))
        den = np.add.reduceat(e, st)
        p = e / np.repeat(den, np.diff(np.r_[st, len(s)]))
        ll = (s * y).sum() - (mx + np.log(den)).sum()
        grad = X.T @ (y - p)
        return -(ll - 0.5 * (pen * b * b).sum()), -(grad - pen * b)

    b0 = np.zeros(len(feats))
    b0[feats.index("lp_market")] = 1.0
    res = minimize(nll, b0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    # keskivirheet tarkasta Hessen matriisista
    with np.errstate(all="ignore"):
        s = np.nan_to_num(X @ res.x)
    lens = np.diff(np.r_[st, len(s)])
    mx = np.repeat(np.maximum.reduceat(s, st), lens)
    e = np.exp(s - mx)
    p = e / np.repeat(np.add.reduceat(e, st), lens)
    M = np.add.reduceat(p[:, None] * X, st)
    H = X.T @ (p[:, None] * X) - M.T @ M + np.diag(pen)
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(feats), np.nan)
    return pd.DataFrame({"b": res.x, "se": se}, index=feats), len(st)


def predict(df, coef):
    X = np.nan_to_num(df[coef.index].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    with np.errstate(all="ignore"):
        s = np.nan_to_num(X @ coef["b"].values)
    s = pd.Series(s, index=df.index)
    e = np.exp(s - s.groupby(df["race_id"]).transform("max"))
    return e / e.groupby(df["race_id"]).transform("sum")


def race_ll(df, p):
    d = df.assign(p=p)
    d = d[d["race_id"].isin(valid_races(df)["race_id"].unique())]
    w = d[d["win"]]
    return np.log(w["p"].clip(lower=1e-9)).mean(), len(w)


def worst_trainers(df, asof, n=None, min_starts=None):
    """Heikoimmat valmentajat ennen päivää `asof` (A/E kertoimiin nähden, PERSON-ikkuna).

    Vain valmentajat, joilla on ikkunassa vähintään min_starts tulosstarttia.
    Palauttaa DataFramen (valmentaja, startit, voitot, odotetut, A/E), heikoin ensin.
    """
    n = C.EXCLUDE_WORST_TRAINERS if n is None else n
    min_starts = C.WORST_TRAINER_MIN_STARTS if min_starts is None else min_starts
    if not n:
        return pd.DataFrame(columns=["startit", "voitot", "odotetut", "A/E"])
    asof = pd.Timestamp(asof)
    d = df[df["known"] & (df["date"] < asof)]
    if C.PERSON_WINDOW_DAYS:
        d = d[d["date"] >= asof - pd.Timedelta(days=C.PERSON_WINDOW_DAYS)]
    t = d.groupby("trainer").agg(startit=("win", "size"), voitot=("win", "sum"),
                                 odotetut=("p_market", "sum"))
    t = t[t["startit"] >= min_starts]
    t["A/E"] = (t["voitot"] + K_PERSON) / (t["odotetut"] + K_PERSON)
    return t.sort_values("A/E").head(n)


def pick_bets(df, edge, min_p, max_odds, exclude_trainers=None):
    d = df.copy()
    d["ev"] = d["p_model"] * d["win_odds"] - 1
    d["raja_kerroin"] = (1 + edge) / d["p_model"]
    ok = (d["ev"] >= edge) & (d["p_model"] >= min_p) & (d["win_odds"] <= max_odds)
    if exclude_trainers:
        ok &= ~d["trainer"].isin(exclude_trainers)
    cand = d[ok]
    best = cand.sort_values("ev", ascending=False).drop_duplicates("race_id")
    d["pick"] = d.index.isin(best.index)
    return d


def effect_table(coef, df):
    t = coef.copy()
    t["z"] = t["b"] / t["se"].replace(0, np.nan)
    sd = df[t.index].std()
    t["vaikutus"] = [
        (np.exp(b) - 1) * 100 if set(df[f].dropna().unique()) <= {0.0, 1.0}
        else (np.exp(b * sd[f]) - 1) * 100
        for f, b in zip(t.index, t["b"])]
    t.index = [FEATURES[f] for f in t.index]
    t = t.rename(columns={"b": "kerroin", "se": "keskivirhe"})
    return t


def cmd_backtest(df, a):
    sp = pd.Timestamp(a.split)
    feats = feature_set(a.set, a.maa)
    print(f"Tekijäjoukko: {a.set} ({len(feats)} tekijää)"
          + (f" – maakohtainen {_core_file(a.maa)}" if feats is not FEATURE_SETS.get(a.set) else ""))
    if "country" in df:
        df = df[df["country"].fillna("FI").replace("", "FI") == a.maa]
        print(f"Maa: {a.maa}")
    tr, te = df[df["date"] < sp], df[(df["date"] >= sp) & df["known"]]
    if tr.empty or te.empty:
        print("Ei dataa tälle maalle. Kerää ensin: python -m aitoto.collect ALKU LOPPU --maat "
              + a.maa); return
    coef, nr = fit(tr, feats, a.l2)
    cm, _ = fit(tr, ["lp_market"], a.l2)
    print(f"Opetus < {sp.date()} ({nr} lähtöä) | testi {sp.date()} – {te['date'].max().date()}\n")
    t = effect_table(coef, tr)
    print("TEKIJÖIDEN VAIKUTUS (kertoimien lisäksi), opetusjakso:")
    print("  vaikutus = muutos voittomahdollisuuteen %: 0/1-tekijöillä kun tekijä on päällä,")
    print("  jatkuvilla yhden keskihajonnan muutoksella. |z| > 2 = tilastollisesti selvä.\n")
    print(t.round({"kerroin": 3, "keskivirhe": 3, "z": 1, "vaikutus": 1}).to_string())

    te = te.copy()
    te["p_model"] = predict(te, coef)
    te["p_mkt_fit"] = predict(te, cm)
    ll_m, n = race_ll(te, te["p_mkt_fit"])
    ll_f, _ = race_ll(te, te["p_model"])
    ll_raw, _ = race_ll(te, te["p_market"])
    print(f"\nTESTIJAKSON ENNUSTETARKKUUS ({n} lähtöä, keskim. log-todennäköisyys voittajalle):")
    print(f"  pelkät kertoimet:            {ll_raw:.4f}")
    print(f"  kertoimet korjattuna:        {ll_m:.4f}")
    print(f"  koko malli:                  {ll_f:.4f}   (parannus {ll_f - ll_m:+.4f})")
    print("  Positiivinen parannus = malli ennustaa voittajia paremmin kuin kertoimet.")

    te["dec"] = pd.qcut(te["p_model"], 10, labels=False, duplicates="drop")
    cal = te.groupby("dec").agg(ennuste=("p_model", "mean"), toteutui=("win", "mean"),
                                n=("win", "size"))
    print("\nKALIBROINTI (ennustettu vs. toteutunut voitto-%):")
    print((cal.assign(ennuste=100 * cal["ennuste"], toteutui=100 * cal["toteutui"]))
          .round(1).to_string())

    worst = worst_trainers(tr, sp)
    excl = set(worst.index)
    if excl:
        print(f"\nPOISSULJETUT VALMENTAJAT: {len(excl)} heikointa ennen {sp.date()} "
              f"(A/E, väh. {C.WORST_TRAINER_MIN_STARTS} starttia):")
        print("  " + ", ".join(f"{t} ({v:.2f})" for t, v in worst["A/E"].items()))
        nt = te[te["trainer"].isin(excl)]
        if len(nt):
            print(f"  Näiden testijakso: {len(nt)} starttia, A/E "
                  f"{nt['win'].sum() / nt['p_market'].sum():.2f}")
    print("\nPELISÄÄNTÖ: korkeintaan 1 peli per lähtö (paras EV), 1 € panos, lopulliset kertoimet"
          + (", heikoimmat valmentajat pois" if excl else ""))
    rows = []
    for e in a.edges:
        b = pick_bets(te, e, a.min_p, a.max_odds, excl)
        p = b[b["pick"]]
        if p.empty:
            rows.append({"edge": e, "pelejä": 0}); continue
        r = p["win"] * p["win_odds"] - 1
        rows.append({"edge": e, "pelejä": len(p), "lähtöjä": te["race_id"].nunique(),
                     "osumia": int(p["win"].sum()), "keskikerroin": p["win_odds"].mean(),
                     "ROI %": 100 * r.mean(), "±95%": 100 * 1.96 * r.std() / np.sqrt(len(p)),
                     "tulos €": r.sum()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    # Vertailu: sama pelisääntö pelkillä korjatuilla kertoimilla (ilman muita tekijöitä)
    rows = []
    for e in a.edges:
        b = pick_bets(te.assign(p_model=te["p_mkt_fit"]), e, a.min_p, a.max_odds)
        p = b[b["pick"]]
        if p.empty:
            rows.append({"edge": e, "pelejä": 0}); continue
        r = p["win"] * p["win_odds"] - 1
        rows.append({"edge": e, "pelejä": len(p), "osumia": int(p["win"].sum()),
                     "keskikerroin": p["win_odds"].mean(), "ROI %": 100 * r.mean(),
                     "±95%": 100 * 1.96 * r.std() / np.sqrt(len(p)), "tulos €": r.sum()})
    print("\nVERTAILU: sama sääntö pelkillä korjatuilla kertoimilla (ei muita tekijöitä).")
    print("Ero yllä olevaan = muiden tekijöiden (valmentaja, kengät, kunto jne.) osuus:")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    if excl and len(pick_bets(te, a.edge, a.min_p, a.max_odds).query("pick")):
        b0 = pick_bets(te, a.edge, a.min_p, a.max_odds)
        p0 = b0[b0["pick"]]
        r0 = p0["win"] * p0["win_odds"] - 1
        print(f"\nVertailu edge {a.edge} ILMAN valmentajarajausta: {len(p0)} peliä, "
              f"ROI {100 * r0.mean():+.1f} % (±{100 * 1.96 * r0.std() / np.sqrt(len(p0)):.1f})")
    b = pick_bets(te, a.edge, a.min_p, a.max_odds, excl)
    p = b[b["pick"]].copy()
    p["ret"] = p["win"] * p["win_odds"] - 1
    if len(p):
        print(f"\nKuukausittain (edge {a.edge}):")
        m = p.groupby(p["date"].dt.to_period("M")).agg(
            pelejä=("ret", "size"), osumia=("win", "sum"), tulos=("ret", "sum"))
        m["ROI %"] = 100 * m["tulos"] / m["pelejä"]
        print(m.round(1).to_string())
        g = p.groupby(p["track_canon"].str.title() if "track_canon" in p else p["track"])
        rt = pd.DataFrame({"pelejä": g.size(), "osumia": g["win"].sum(), "tulos €": g["ret"].sum(),
                           "ROI %": 100 * g["ret"].mean(),
                           "±95%": 100 * 1.96 * g["ret"].std() / np.sqrt(g.size())})
        print(f"\nRadoittain (edge {a.edge}). Radalla on vähän pelejä -> ±95% on leveä:")
        print(rt.sort_values("ROI %").round(1).to_string())
        p[["date", "track", "race_no", "horse", "trainer", "driver", "win_odds", "p_market",
           "p_model", "ev", "raja_kerroin", "position", "ret"]] \
            .to_csv("malli_pelit.csv", index=False)
        print("\nPelit: malli_pelit.csv")
    t.to_csv("malli_tekijat.csv")
    print("Tekijät: malli_tekijat.csv")
    print("\nHUOM: edge-raja kannattaa lyödä lukkoon ENNEN livetestiä. Testijakson parhaan")
    print("rivin valitseminen jälkikäteen tekee tuloksesta liian hyvän näköisen.")


def _roi_rows(te, edges, min_p, max_odds, excl):
    rows = []
    for e in edges:
        p = pick_bets(te, e, min_p, max_odds, excl).query("pick")
        if p.empty:
            rows.append({"edge": e, "pelejä": 0}); continue
        r = p["win"] * p["win_odds"] - 1
        rows.append({"edge": e, "pelejä": len(p), "ROI %": 100 * r.mean(),
                     "±95%": 100 * 1.96 * r.std() / np.sqrt(len(p))})
    return pd.DataFrame(rows)


def cmd_core(df, a):
    """Etsi maalle ydintekijät: tekijä otetaan mukaan, jos se on samansuuntainen kaikilla
    valintajaoilla ja selvä (|z| ≥ raja). Viimeinen jako jätetään sivuun rehelliseksi testiksi."""
    import json
    df = df[df["country"].fillna("FI").replace("", "FI") == a.maa]
    splits = sorted(pd.Timestamp(x) for x in a.splits)
    if len(splits) < 2:
        print("Anna vähintään 2 jakoa, esim. --splits 2025-07-01 2026-01-01 2026-05-01"); return
    sel, hold = splits[:-1], splits[-1]
    print(f"Maa {a.maa}. Valintajaot: {', '.join(str(x.date()) for x in sel)} | "
          f"sivuun jätetty testi: {hold.date()} –\n")
    feats = [f for f in FEATURE_SETS["kaikki"] if f in df and df[f].std() > 0]
    zs = {}
    for sp in sel:
        tr = df[df["date"] < sp]
        coef, nr = fit(tr, feats, a.l2)
        zs[f"z {sp.date()}"] = coef["b"] / coef["se"].replace(0, np.nan)
        print(f"  opetus < {sp.date()}: {nr} lähtöä")
    z = pd.DataFrame(zs)
    same = (np.sign(z).nunique(axis=1) == 1) & z.notna().all(axis=1)
    keep = same & (z.abs().min(axis=1) >= a.min_z)
    z["mukaan"] = np.where(keep, "KYLLÄ", "")
    z.index = [f"{f:16s} {FEATURES[f]}" for f in z.index]
    print(f"\nTekijöiden z-arvot (mukaan: sama suunta kaikilla jaoilla ja |z| ≥ {a.min_z}):")
    print(z.drop(index=[i for i in z.index if i.startswith("lp_market")])
          .round(1).to_string())
    core = [f for f, k in zip(feats, keep) if k and f != "lp_market"]
    print(f"\nEhdotettu ydin {a.maa}: {', '.join(core) or '(ei yhtään)'}")

    # rehellinen testi: opetus < hold, testi ≥ hold, ydin vs. kaikki vs. Suomen ydin
    tr, te = df[df["date"] < hold], df[(df["date"] >= hold) & df["known"]].copy()
    if te.empty:
        print("Sivuun jätetyllä jaksolla ei ole tuloksia."); return
    excl = set(worst_trainers(tr, hold).index)
    cm, _ = fit(tr, ["lp_market"], a.l2)
    base, n = race_ll(te, predict(te, cm))
    print(f"\nSIVUUN JÄTETTY TESTI {hold.date()} – {te['date'].max().date()} ({n} lähtöä):")
    for name, fs in (("uusi ydin", ["lp_market"] + core), ("kaikki", feats),
                     ("Suomen ydin", [f for f in CORE if f in feats])):
        coef, _ = fit(tr, fs, a.l2)
        te["p_model"] = predict(te, coef)
        ll, _ = race_ll(te, te["p_model"])
        print(f"\n  {name} ({len(fs) - 1} tekijää): ennustetarkkuus {ll - base:+.4f} kertoimiin nähden")
        print("  " + _roi_rows(te, a.edges, a.min_p, a.max_odds, excl)
              .round({"ROI %": 1, "±95%": 1}).to_string(index=False).replace("\n", "\n  "))
    if a.save:
        with open(_core_file(a.maa), "w", encoding="utf-8") as fh:
            json.dump({"maa": a.maa, "tekijat": core, "jaot": [str(x.date()) for x in splits],
                       "min_z": a.min_z}, fh, ensure_ascii=False, indent=1)
        print(f"\nTallennettu {_core_file(a.maa)}: live ja `backtest --set ydin --maa {a.maa}` "
              "käyttävät tätä.")
    else:
        print(f"\nTallenna ydin lisäämällä --tallenna (tiedosto {_core_file(a.maa)}).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backtest", "ydin"])
    ap.add_argument("--splits", nargs="+", default=["2025-07-01", "2026-01-01", "2026-05-01"],
                    help="ydin: valintajaot; viimeinen jätetään rehelliseksi testiksi")
    ap.add_argument("--min-z", type=float, default=2.0)
    ap.add_argument("--tallenna", dest="save", action="store_true")
    ap.add_argument("--split", default="2025-07-01")
    ap.add_argument("--edge", type=float, default=0.15, help="vaadittu odotusarvo, 0.15 = +15 %%")
    ap.add_argument("--edges", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.25, 0.40])
    ap.add_argument("--min-p", type=float, default=0.03)
    ap.add_argument("--max-odds", type=float, default=30.0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--maa", default="FI", help="FI, SE tai FR: malli opetetaan ja testataan vain tälle maalle")
    ap.add_argument("--set", choices=list(FEATURE_SETS), default="kaikki",
                    help="kaikki tekijät tai ydin = vain toistuneet tekijät")
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    df = features(load(a.db, countries=[a.maa]), a.db)
    (cmd_core if a.cmd == "ydin" else cmd_backtest)(df, a)


if __name__ == "__main__":
    main()
