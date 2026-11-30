"""Ratakohtainen lähtöratavinouma datasta: missä sisä-, ulko- ja takarivi pärjäävät
kertoimiin nähden paremmin tai huonommin. Apuna loppusuoraluokituksen tarkistukseen.

    python -m aitoto.trackbias               # Suomi
    python -m aitoto.trackbias --maa SE

Lyhyellä loppusuoralla takarivi ja ulkoradat kärsivät tyypillisesti enemmän kuin pitkällä.
A/E = toteutuneet voitot / kertoimien mukaan odotetut (1 = kertoimet oikein).
Rata-arvot on kutistettu kohti koko maan keskiarvoa (vähän dataa -> lähellä keskiarvoa).
"""

import argparse

import numpy as np
import pandas as pd

from . import config as C
from . import model as M
from . import tracks

SHRINK = 30.0   # odotettuja voittoja, joiden verran rata-arvoa vedetään keskiarvoon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maa", default="FI")
    ap.add_argument("--min-lahtoja", type=int, default=300)
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    df = M.load(a.db, countries=[a.maa])
    df = df[df["known"] & ~df["special_meeting"].astype(bool)].copy()
    df["post"] = [M.post_bucket(s, t) for s, t in zip(df["start_type"], df["start_track"])]
    df["p_tasa"] = 1 / df.groupby("race_id")["race_id"].transform("size")   # tasajako
    nr = df.groupby("track_canon")["race_id"].nunique()
    keep = nr[nr >= a.min_lahtoja].index
    df = df[df["track_canon"].isin(keep)]

    buckets = ["auto 1-2", "auto 7-8", "auto 9+", "voltti 7+"]
    overall = {b: (df.loc[df["post"] == b, "win"].sum()
                   / max(df.loc[df["post"] == b, "p_market"].sum(), 1e-9)) for b in buckets}
    rows = []
    for t, g in df.groupby("track_canon"):
        r = {"rata": t.title(), "lähtöjä": nr[t], "tuntuma": tracks.track_group(t, "tuntuma"),
             "metrit": tracks.track_group(t, "metrit"),
             "loppusuora m": tracks.STRETCH_M.get(t, ""),
             "open stretch": "kyllä" if t in tracks.OPEN_STRETCH else ""}
        for b in buckets:
            s = g[g["post"] == b]
            w, e = s["win"].sum(), s["p_market"].sum()
            r[b] = (w + SHRINK * overall[b]) / (e + SHRINK) if e > 0 else np.nan
        o = g[g["post"].isin(["auto 7-8", "auto 9+", "voltti 7+"])]
        r["ulko+taka raaka"] = o["win"].sum() / o["p_tasa"].sum() if len(o) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    # ulko-/takarivihaitta: mitä pienempi, sitä enemmän ulkoradat kärsivät (lyhyen suoran merkki)
    t["ulko+taka"] = t[["auto 7-8", "auto 9+", "voltti 7+"]].mean(axis=1)
    t = t.sort_values("ulko+taka raaka")
    print(f"{a.maa}: lähtöratojen A/E radoittain (väh. {a.min_lahtoja} lähtöä), koko maa: "
          + ", ".join(f"{b} {v:.2f}" for b, v in overall.items()))
    print("ulko+taka raaka = ulko- ja takaratojen voitot suhteessa tasajakoon (fyysinen rataetu,")
    print("1 = sama kuin muut, alle 1 = haitta). Järjestys tämän mukaan: suurin haitta ylhäällä")
    print("(lyhyen loppusuoran kaltainen), pienin alhaalla (pitkä suora / open stretch).")
    print("Sarakkeet auto 1-2 ... ulko+taka = A/E kertoimiin nähden: hinnoitteleeko markkina")
    print("radan vinouman oikein (1 = kyllä).\n")
    print(t.round(2).to_string(index=False))
    w = t["lähtöjä"]
    for col in ("tuntuma", "metrit"):
        print(f"\nJako '{col}': ulko- ja takaratojen voitot tasajakoon nähden ryhmittäin")
        for grp in ("lyhyt", "keski", "pitkä"):
            s = t[t[col] == grp]
            if len(s):
                avg = np.average(s["ulko+taka raaka"].fillna(1), weights=s["lähtöjä"])
                print(f"  {grp:6s} {avg:.3f}  ({len(s)} rataa, {int(s['lähtöjä'].sum())} lähtöä)")
    print("\nParempi jako = se, jossa ero 'lyhyt' ja 'pitkä' välillä on suurempi (lyhyellä")
    print("ulkoradat kärsivät enemmän). Vaihda jako tracks.GROUPING-asetuksella.")
    t.to_csv(f"ratavinouma_{a.maa}.csv", index=False)
    print(f"Taulukko: ratavinouma_{a.maa}.csv")


if __name__ == "__main__":
    main()
