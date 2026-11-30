"""Montako ravipäivää ja lähtöä eri maista on tarjolla ja haettu.

    python -m aitoto.countries
    python -m aitoto.countries --kuukaudet SE    # kuukausittain: listalla / haettu / analyysitaulussa

Veikkauksen päiväkohtainen ravilista sisältää kaikki maat, ja se on jo välimuistissa
jokaiselta haetulta päivältä. Komento laskee siitä ravipäivät maittain ja vuosittain
sekä sen, kuinka monen lähdöt on jo haettu.
"""

import json
import sqlite3
from collections import Counter

import pandas as pd

from . import config as C
from .common import connect as _dbconnect, items, pick
from .tracks import canonical


def main():
    con = _dbconnect(C.DB_PATH)
    have = {p.split("/")[2] for (p,) in con.execute(
        "SELECT path FROM raw WHERE path LIKE '/card/%/races' AND status=200")}
    rows = []
    for path, body in con.execute(
            "SELECT path, body FROM raw WHERE path LIKE '/cards/date/%' AND status=200"):
        day = path.rsplit("/", 1)[1]
        for c in items(json.loads(body)):
            if any(str(pick(c, "track", "") or "").strip().lower().startswith(x)
                   for x in C.SKIP_CARD_PREFIXES):
                continue
            rtype = str(pick(c, "card_race_type", "") or "").upper()
            rows.append({"vuosi": day[:4], "maa": str(pick(c, "country", "") or "?").upper(),
                         "laji": "ravit" if rtype in ("TROT", "") else "laukka",
                         "rata": pick(c, "track", ""),
                         "haettu": str(pick(c, "card_id")) in have})
    if not rows:
        print("Välimuistissa ei ole ravipäivälistoja."); return
    d = pd.DataFrame(rows)
    d = d[d["laji"] == "ravit"]
    t = d.pivot_table(index="maa", columns="vuosi", values="rata", aggfunc="size", fill_value=0)
    t["haettu"] = d.groupby("maa")["haettu"].sum()
    print("Ravipäiviä Veikkauksen listoilla (maa × vuosi) ja montako niistä on haettu:\n")
    print(t.sort_values(t.columns[-2], ascending=False).to_string())
    for maa in ("SE", "FR"):
        top = Counter(d.loc[d["maa"] == maa, "rata"].map(canonical)).most_common(8)
        if top:
            print(f"\n{maa} yleisimmät radat: " + ", ".join(f"{r} {n}" for r, n in top))
    print("\nYksi ravipäivä on noin 8–12 lähtöä ja noin 40–60 pyyntöä (1 pyyntö/s).")
    print("Hae esim. Ruotsi ja Ranska vuosilta 2024–2026:")
    print("  python -m aitoto.collect 2024-01-01 2026-10-31 --maat SE,FR")


def months(maa):
    """Kuukausittain: ravipäiviä Veikkauksen listalla, haettuja ja analyysitaulussa (starts)."""
    con = _dbconnect(C.DB_PATH)
    have = {p.split("/")[2] for (p,) in con.execute(
        "SELECT path FROM raw WHERE path LIKE '/card/%/races' AND status=200")}
    rows = []
    for path, body in con.execute(
            "SELECT path, body FROM raw WHERE path LIKE '/cards/date/%' AND status=200"):
        day = path.rsplit("/", 1)[1]
        for c in items(json.loads(body)):
            if str(pick(c, "country", "") or "").upper() != maa:
                continue
            if any(str(pick(c, "track", "") or "").strip().lower().startswith(x)
                   for x in C.SKIP_CARD_PREFIXES):
                continue
            if str(pick(c, "card_race_type", "") or "").upper() not in ("TROT", ""):
                continue
            rows.append({"kk": day[:7], "haettu": str(pick(c, "card_id")) in have})
    d = pd.DataFrame(rows, columns=["kk", "haettu"])
    t = d.groupby("kk").agg(listalla=("haettu", "size"), haettu=("haettu", "sum"))
    try:
        s = pd.read_sql("SELECT substr(date,1,7) AS kk, COUNT(DISTINCT date || track) AS paivia, "
                        "COUNT(DISTINCT race_id) AS lahtoja FROM starts WHERE country=? GROUP BY 1",
                        con, params=(maa,)).set_index("kk")
        t = t.join(s.rename(columns={"paivia": "taulussa (päiviä)", "lahtoja": "lähtöjä"}),
                   how="outer")
    except Exception:
        pass
    days = {p.rsplit("/", 1)[1][:7] for (p,) in con.execute(
        "SELECT path FROM raw WHERE path LIKE '/cards/date/%' AND status=200")}
    t["päivälista haettu"] = [k in days for k in t.index]
    print(f"{maa} kuukausittain (listalla = ravipäiviä Veikkauksen listalla, haettu = lähdöt "
          "välimuistissa, taulussa = mukana analyysissa):\n")
    print(t.fillna(0).astype({"listalla": int, "haettu": int}).to_string())
    print("\nJos 'haettu' on pienempi kuin 'listalla': aja collect sille kuulle --maat " + maa)
    print("Jos 'haettu' on suurempi kuin 'taulussa': aja python -m aitoto.build")
    print("Jos koko kuukausi puuttuu listalta: päivälistaa ei ole haettu -> aja collect.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--kuukaudet":
        months(sys.argv[2].upper())
    else:
        main()
