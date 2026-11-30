"""Matkustuksen vaikutus: valmentajan kotirata -> kilpailurata, etäisyys km.

    python -m aitoto.travel                       # Suomi, A/E etäisyysluokittain
    python -m aitoto.travel --valmentaja "Salo"   # näytä valmentajan päätelty kotirata

Kotirata päätellään datasta: valmentajan hevosten yleisin rata kyseisenä ja edellisenä
vuonna (ei tarvita Hippoksen osoitetietoja). Etäisyys = ratojen linnuntie × 1,25
(arvio maantiestä). Tulos verrataan kertoimiin: A/E = toteutuneet voitot / kertoimien
mukaan odotetut voitot. A/E < 1 = hevoset pärjäävät huonommin kuin kertoimet olettavat.
"""

import argparse
import math

import numpy as np
import pandas as pd

from . import config as C
from . import model as M

# Ratojen likimääräiset koordinaatit (lat, lon). Lisää puuttuvat tarvittaessa.
COORDS = {
    "forssa": (60.81, 23.62), "jyväskylä": (62.25, 25.78), "joensuu": (62.60, 29.76),
    "kajaani": (64.23, 27.73), "lieksa": (63.32, 30.02), "mikkeli": (61.69, 27.27),
    "vermo": (60.22, 24.83), "lahti": (60.98, 25.66), "power park": (63.25, 22.78),
    "härmä": (63.25, 22.80), "oulu": (64.99, 25.52), "haapajärvi": (63.75, 25.32),
    "halsua": (63.46, 24.17), "hankasalmi": (62.39, 26.44), "jämsä": (61.86, 25.19),
    "kalajoki": (64.26, 23.95), "kannus": (63.90, 23.91), "kauhava": (63.10, 23.06),
    "kaukonen": (67.48, 24.90), "kausala": (60.89, 26.33), "kaustinen": (63.55, 23.70),
    "kemijärvi": (66.71, 27.43), "kokemäki": (61.25, 22.35), "kokkola": (63.84, 23.13),
    "kouvola": (60.87, 26.70), "kuopio": (62.89, 27.68), "kurtakko": (67.39, 23.62),
    "lappeenranta": (61.06, 28.19), "lapua": (62.97, 23.01), "loviisa": (60.46, 26.23),
    "mariehamn": (60.10, 19.94), "pihtipudas": (63.37, 25.57), "pori": (61.48, 21.80),
    "riihimäki": (60.74, 24.77), "rovaniemi": (66.50, 25.73), "savonlinna": (61.87, 28.88),
    "seinäjoki": (62.79, 22.84), "sodankylä": (67.42, 26.59), "suonenjoki": (62.62, 27.12),
    "teivo": (61.55, 23.53), "tornio": (65.85, 24.15), "turku": (60.45, 22.27),
    "vieremä": (63.75, 27.00), "ylivieska": (64.07, 24.54), "kemi": (65.74, 24.56),
    "ylitornio": (66.32, 23.67), "kuusamo": (65.96, 29.19), "nurmes": (63.54, 29.14),
    "raahe": (64.68, 24.48), "iisalmi": (63.56, 27.19), "hyvinkää": (60.63, 24.86),
    "vaasa": (63.10, 21.62), "rauma": (61.13, 21.51), "salo": (60.38, 23.13),
    "ii": (65.32, 25.37), "cityravit": (61.06, 28.19),
}
BANDS = [-1, 0.5, 50, 150, 300, 500, 2000]
LABELS = ["kotirata", "alle 50 km", "50–150 km", "150–300 km", "300–500 km", "yli 500 km"]


def km(a, b):
    if a not in COORDS or b not in COORDS:
        return np.nan
    (la1, lo1), (la2, lo2) = COORDS[a], COORDS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    d = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * \
        math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(d)) * 1.25


def home_tracks(df):
    """Valmentajan kotirata vuosittain: yleisin rata kyseisenä ja edellisenä vuonna."""
    d = df[~df["special_meeting"].astype(bool)] if "special_meeting" in df else df
    d = d.assign(year=d["date"].dt.year)
    cnt = d.groupby(["trainer", "year", "track_canon"]).size().rename("n").reset_index()
    prev = cnt.assign(year=cnt["year"] + 1)
    both = pd.concat([cnt, prev]).groupby(["trainer", "year", "track_canon"])["n"].sum()
    both = both.reset_index().sort_values("n", ascending=False)
    tot = both.groupby(["trainer", "year"])["n"].transform("sum")
    both["osuus"] = both["n"] / tot
    top = both.drop_duplicates(["trainer", "year"])
    top = top[top["year"] <= d["year"].max()]
    return top.rename(columns={"track_canon": "kotirata", "n": "kotistartit"})


def ae_table(d, by):
    g = d.groupby(by, observed=True)
    t = pd.DataFrame({"startteja": g.size(), "voittoja": g["win"].sum(),
                      "odotetut": g["p_market"].sum()})
    t["A/E"] = t["voittoja"] / t["odotetut"]
    t["±95%"] = 1.96 * np.sqrt(t["odotetut"]) / t["odotetut"]
    ret = d["win"] * d["win_odds"] - 1
    t["ROI % (1 €)"] = 100 * ret.groupby([d[b] for b in ([by] if isinstance(by, str) else by)],
                                          observed=True).mean()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maa", default="FI")
    ap.add_argument("--valmentaja")
    ap.add_argument("--min-osuus", type=float, default=0.25,
                    help="kotirata hyväksytään, jos vähintään tämä osuus valmentajan starteista")
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    df = M.load(a.db, countries=[a.maa])
    df = df[df["known"]].copy()
    homes = home_tracks(df)
    if a.valmentaja:
        h = homes[homes["trainer"].str.contains(a.valmentaja, case=False, na=False)]
        print(h.sort_values(["trainer", "year"]).round(2).to_string(index=False)); return

    df["year"] = df["date"].dt.year
    df = df.merge(homes, on=["trainer", "year"], how="left")
    ok = df["osuus"] >= a.min_osuus
    print(f"Kotirata pääteltiin {ok.mean():.0%}:lle starteista "
          f"(valmentajan yleisin rata ≥ {a.min_osuus:.0%} starteista).")
    missing = sorted(set(df["track_canon"].dropna()) - set(COORDS))
    if missing:
        print("Ei koordinaatteja (lisää travel.COORDS):", ", ".join(missing))
    df["km"] = [km(h, t) for h, t in zip(df["kotirata"], df["track_canon"])]
    d = df[ok & df["km"].notna()].copy()
    d["matka"] = pd.cut(d["km"], BANDS, labels=LABELS)
    print(f"Analysoitavia startteja {len(d)}.\n")

    print("MATKA KOTIRADALTA (A/E kertoimiin nähden, 1 = kertoimet oikein):")
    print(ae_table(d, "matka").round(3).to_string())

    d["jakso"] = np.where(d["date"] < "2024-07-01", "–2024/6", "2024/7–")
    print("\nToistuuko? Sama kahdella jaksolla (A/E):")
    print(ae_table(d, ["matka", "jakso"])["A/E"].unstack().round(3).to_string())

    d["suosikki"] = pd.cut(d["p_market"], [0, 0.10, 0.25, 1],
                           labels=["kerroin yli 10", "kerroin 4–10", "suosikki alle 4"])
    print("\nMatka × kerrointaso (A/E):")
    print(ae_table(d, ["matka", "suosikki"])["A/E"].unstack().round(3).to_string())

    d["kausi"] = np.where(d["date"].dt.month.isin([11, 12, 1, 2, 3]), "talvi", "kesä")
    print("\nMatka × vuodenaika (A/E):")
    print(ae_table(d, ["matka", "kausi"])["A/E"].unstack().round(3).to_string())

    far = d["km"] > 300
    if far.any():
        print(f"\nPitkä matka (yli 300 km): {far.sum()} starttia, A/E "
              f"{d.loc[far, 'win'].sum() / d.loc[far, 'p_market'].sum():.3f} | muut: A/E "
              f"{d.loc[~far, 'win'].sum() / d.loc[~far, 'p_market'].sum():.3f}")
    print("\nTulkinta: ±95% on A/E:n luottamusväli. Ero on todellinen vain, jos luokan A/E")
    print("poikkeaa 1:stä enemmän kuin ±95% ja ero toistuu molemmilla jaksoilla.")
    d[["date", "track", "horse", "trainer", "kotirata", "km", "win_odds", "p_market",
       "position"]].to_csv("matkat.csv", index=False)
    print("Startit: matkat.csv")


if __name__ == "__main__":
    main()
