"""Hevosten, valmentajien, kuskien ja isien tunnistus sekä sukutiedot.

    python -m aitoto.entities              # yhteenveto ja mahdolliset kaksoiskappaleet
    python -m aitoto.entities --horse "Nimi"  # hevosen tiedot ja suku

`build` käyttää täältä nimien normalisointia ja hevosavainta, ja kirjoittaa lopuksi
taulut:
  horses          yksi rivi per hevonen: avain, nimi, syntymävuosi, sukupuoli, maa,
                  isä, emä, emänisä, startit, ensimmäinen ja viimeinen startti
  horse_aliases   kaikki nimimuodot, joilla hevonen on esiintynyt
  trainers, drivers   henkilöt: startit, voitot, A/E, aktiivisuusjakso, nimikirjainmuoto
  person_aliases  lyhyet muodot (esim. "K Kupiainen") -> koko nimi, kun yksiselitteinen
  sires           isät: jälkeläiset, startit, voitot, A/E kertoimiin nähden
"""

import argparse
import re
import sqlite3
import unicodedata

import numpy as np
import pandas as pd

from . import config as C
from .common import connect as _dbconnect

_COUNTRY = re.compile(r"\s*\(([A-Z]{2,3})\)\s*$")
_SPACES = re.compile(r"\s+")


# ---------------------------------------------------------------- normalisointi

def _clean(s):
    s = unicodedata.normalize("NFC", str(s or "")).strip()
    return _SPACES.sub(" ", s)


def horse_country(name):
    """'Magica Sisu* (SE)' -> 'SE'. Ilman tunnusta: None (yleensä kotimainen)."""
    m = _COUNTRY.search(_clean(name))
    return m.group(1) if m else None


def norm_horse(name):
    """Vertailumuoto: ilman tähteä ja maatunnusta, pienillä kirjaimilla."""
    s = _COUNTRY.sub("", _clean(name)).replace("*", "")
    return _SPACES.sub(" ", s).strip().lower()


def birth_year(b):
    s = str(b or "")
    return s[:4] if re.match(r"^\d{4}", s) else ""


def horse_key(name, birth=None, sire=None):
    """Pysyvä hevosavain: normalisoitu nimi + syntymävuosi (tai isä, jos vuosi puuttuu)."""
    n = norm_horse(name)
    y = birth_year(birth)
    if y:
        return f"{n}|{y}"
    return f"{n}|i:{norm_horse(sire)}" if sire else f"{n}|"


def norm_person(name):
    """Henkilön näyttömuoto: siistitty välilyönneistä, isot alkukirjaimet ennallaan."""
    s = _clean(name)
    return s or None


def person_key(name):
    s = _clean(name).lower().replace(".", "")
    return _SPACES.sub(" ", s) or None


# ---------------------------------------------------------------- taulut

def _ae(w, e, k=3.0):
    return (w + k) / (e + k)


def build_tables(df, con):
    """Kirjoita entiteettitaulut starts-taulusta (df = build.add_features-tulos)."""
    d = df[~df["scratched"].astype(bool)].copy()
    inv = 1 / d["win_odds"]
    d["p_mkt"] = inv / inv.groupby(d["race_id"]).transform("sum")
    d["known"] = d["position"].notna() & d["p_mkt"].notna()
    d["w"] = (d["position"] == 1) & d["known"]
    d["pk"] = d["p_mkt"].where(d["known"], 0.0)

    # hevoset
    g = d.sort_values("date").groupby("horse_id")
    horses = pd.DataFrame({
        "nimi": g["horse"].last(),
        "syntymävuosi": g["birth_date"].last().map(birth_year) if "birth_date" in d else None,
        "sukupuoli": g["gender"].last() if "gender" in d else None,
        "maa": g["horse"].agg(lambda x: next((c for c in map(horse_country, x) if c), None)),
        "isä": g["sire"].last() if "sire" in d else None,
        "emä": g["dam"].last() if "dam" in d else None,
        "emänisä": g["dam_sire"].last() if "dam_sire" in d else None,
        "startit": g.size(),
        "voitot": g["w"].sum(),
        "odotetut": g["pk"].sum(),
        "ensimmäinen": g["date"].min().dt.date.astype(str),
        "viimeinen": g["date"].max().dt.date.astype(str),
        "valmentaja": g["trainer"].last(),
    })
    horses["A/E"] = _ae(horses["voitot"], horses["odotetut"])
    horses.index.name = "horse_id"
    horses.reset_index().to_sql("horses", con, if_exists="replace", index=False)
    al = d[["horse_id", "horse"]].drop_duplicates().rename(columns={"horse": "nimimuoto"})
    al.to_sql("horse_aliases", con, if_exists="replace", index=False)

    # henkilöt
    def persons(col, ini_col):
        g = d.sort_values("date").groupby(col)
        t = pd.DataFrame({
            "startit": g.size(), "voitot": g["w"].sum(), "odotetut": g["pk"].sum(),
            "ensimmäinen": g["date"].min().dt.date.astype(str),
            "viimeinen": g["date"].max().dt.date.astype(str),
            "hevosia": g["horse_id"].nunique(),
            "nimikirjaimet": g[ini_col].last() if ini_col in d else None,
        })
        t["A/E"] = _ae(t["voitot"], t["odotetut"])
        t.index.name = "nimi"
        return t
    tr = persons("trainer", "trainer_initials")
    dr = persons("driver", "driver_initials")
    tr.reset_index().to_sql("trainers", con, if_exists="replace", index=False)
    dr.reset_index().to_sql("drivers", con, if_exists="replace", index=False)

    # lyhyet nimimuodot ("K Kupiainen") -> koko nimi, kun yksiselitteinen
    rows = []
    for kind, t in (("valmentaja", tr), ("kuski", dr)):
        short = {}
        for full in t.index:
            parts = str(full).split()
            if len(parts) < 2:
                continue
            s = f"{parts[0][0]} {' '.join(parts[1:])}".lower()
            short.setdefault(s, set()).add(full)
        for s, fulls in short.items():
            rows.append({"tyyppi": kind, "lyhyt": s,
                         "nimi": next(iter(fulls)) if len(fulls) == 1 else None,
                         "vaihtoehtoja": len(fulls)})
    pd.DataFrame(rows, columns=["tyyppi", "lyhyt", "nimi", "vaihtoehtoja"]).to_sql(
        "person_aliases", con, if_exists="replace", index=False)

    # isät
    if "sire" in d and d["sire"].notna().any():
        g = d[d["sire"].notna()].groupby("sire")
        sires = pd.DataFrame({"jälkeläisiä": g["horse_id"].nunique(), "startit": g.size(),
                              "voitot": g["w"].sum(), "odotetut": g["pk"].sum()})
        sires["A/E"] = _ae(sires["voitot"], sires["odotetut"])
        sires.index.name = "isä"
        sires.reset_index().to_sql("sires", con, if_exists="replace", index=False)
    con.commit()
    return horses, tr, dr


# ---------------------------------------------------------------- raportti

def report(con, a):
    h = pd.read_sql("SELECT * FROM horses", con)
    tr = pd.read_sql("SELECT * FROM trainers", con)
    dr = pd.read_sql("SELECT * FROM drivers", con)
    print(f"Hevosia {len(h)}, valmentajia {len(tr)}, kuskeja {len(dr)}.")
    has_sire = h["isä"].notna().mean() if "isä" in h else 0
    print(f"Sukutiedot (isä) {has_sire:.0%}:lla hevosista.")

    # mahdolliset kaksoiskappaleet: sama nimi, eri avain
    h["n"] = h["horse_id"].str.split("|").str[0]
    dup = h[h.duplicated("n", keep=False)].sort_values(["n", "syntymävuosi"])
    print(f"\nSama nimi useammalla hevosella (eri syntymävuosi tai puuttuva vuosi): "
          f"{dup['n'].nunique()} nimeä")
    if len(dup):
        print(dup[["nimi", "syntymävuosi", "isä", "startit", "ensimmäinen", "viimeinen"]]
              .head(20).to_string(index=False))
        print("Yleensä eri hevosia. Jos vuosi puuttuu toiselta, kyse voi olla samasta hevosesta.")
    al = pd.read_sql("SELECT * FROM horse_aliases", con)
    many = al.groupby("horse_id")["nimimuoto"].nunique()
    print(f"\nHevosia, joilla useampi nimimuoto (esim. tähti tai maatunnus): {(many > 1).sum()}")

    pa = pd.read_sql("SELECT * FROM person_aliases", con)
    amb = pa[pa["vaihtoehtoja"] > 1]
    print(f"Lyhyitä nimimuotoja (esim. 'K Kupiainen'): {len(pa)}, "
          f"joista monitulkintaisia {len(amb)}")
    if len(amb):
        print("  esim.: " + ", ".join(amb["lyhyt"].head(10)))

    if "sires" in [r[0] for r in con.execute("SELECT name FROM sqlite_master")]:
        s = pd.read_sql("SELECT * FROM sires", con)
        s = s[s["startit"] >= a.min_n]
        print(f"\nISÄT (väh. {a.min_n} jälkeläisstarttia): {len(s)}")
        print("Parhaat A/E:n mukaan (jälkeläiset voittavat useammin kuin kertoimet ennustavat):")
        print(s.sort_values("A/E", ascending=False).head(10).round(2).to_string(index=False))
        print("\nHeikoimmat:")
        print(s.sort_values("A/E").head(10).round(2).to_string(index=False))


def show_horse(con, name):
    h = pd.read_sql("SELECT * FROM horses", con)
    key = norm_horse(name)
    m = h[h["horse_id"].str.split("|").str[0] == key]
    if m.empty:
        m = h[h["nimi"].str.lower().str.contains(key, na=False, regex=False)]
    if m.empty:
        print(f"Hevosta '{name}' ei löytynyt."); return
    al = pd.read_sql("SELECT * FROM horse_aliases", con)
    for _, r in m.iterrows():
        print(f"\n=== {r['nimi']} ({r['syntymävuosi'] or '?'}, {r['sukupuoli'] or '?'}, "
              f"{r['maa'] if isinstance(r['maa'], str) else 'kotimainen?'}) ===")
        print(f"  isä {r['isä']} | emä {r['emä']} | emänisä {r['emänisä']}")
        print(f"  {r['startit']} starttia {r['ensimmäinen']}–{r['viimeinen']}, voitot "
              f"{r['voitot']}, A/E {r['A/E']:.2f}, viimeisin valmentaja {r['valmentaja']}")
        names = al.loc[al["horse_id"] == r["horse_id"], "nimimuoto"].tolist()
        if len(names) > 1:
            print(f"  nimimuodot: {', '.join(names)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horse")
    ap.add_argument("--min-n", type=int, default=200)
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    con = _dbconnect(a.db)
    if not con.execute("SELECT name FROM sqlite_master WHERE name='horses'").fetchone():
        print("Taulut puuttuvat. Aja ensin: python -m aitoto.build"); return
    if a.horse:
        show_horse(con, a.horse)
    else:
        report(con, a)


if __name__ == "__main__":
    main()
