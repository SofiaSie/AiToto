"""Tallikommentit ja sijoitusodotukset (Veikkauksen ennen lähtöä antamat tekstitiedot).

    python -m aitoto.comments              # yhteenveto, luokkien A/E, valmentajien "luotettavuus"
    python -m aitoto.comments --min-n 10   # valmentajalistan vähimmäismäärä

Veikkaus antaa osalle lähdöistä (yleensä pelikohteet) hevoskohtaisesti:
  commentText            tallikommentti, esim. "nousu kunnossa"
  placementExpectations  valmentajan odotus luokkana, esim. RAHASIJA
  equipmentChangesText   varustemuutokset
  stats                  tilastoja
Tiedot ovat vain ennen lähtöä haetuissa riveissä, joten live ja kerroinseuranta tallentavat ne
tauluun runner_info. Tämä komento poimii lisäksi välimuistista ne, jotka siellä vielä ovat.

Valmentajan luotettavuus: samaa odotusluokkaa verrataan valmentajittain. Jos valmentajan
"voittaja"-odotuksilla A/E on selvästi alle muiden, hän on liian positiivinen; jos hänen
varovaisilla odotuksillaan A/E on yli muiden, hän on pessimisti (hevonen parempi kuin sanoo).
Arvot kutistetaan kohti luokan keskiarvoa (vähän dataa -> lähellä keskiarvoa).
"""

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from . import form as FM
from .common import connect, items, pick

K_SHRINK = 3.0      # odotettuja voittoja, joiden verran valmentajan arvoa vedetään keskiarvoon


def backfill(con):
    """Poimi välimuistin hevosriveiltä kommentit, joita runner_info-taulussa ei vielä ole."""
    have = set()
    if FM._table_exists(con, "runner_info"):
        have = {(str(a), int(b)) for a, b in con.execute(
            "SELECT DISTINCT race_id, runner_no FROM runner_info")}
    rows = []
    for path, body, fetched in con.execute(
            "SELECT path, body, fetched_at FROM raw WHERE path LIKE '/race/%/runners' "
            "AND status=200 AND (body LIKE '%commentText%' OR body LIKE '%placementExpectations%'"
            " OR body LIKE '%equipmentChangesText%')"):
        rid = path.split("/")[2]
        for r in items(json.loads(body)):
            try:
                no = int(pick(r, "runner_no"))
            except (TypeError, ValueError):
                continue
            if (rid, no) in have:
                continue
            try:
                day = pd.Timestamp(fetched).date()
            except (ValueError, TypeError):
                day = pd.Timestamp.now().date()
            info = FM._info_row(str(fetched), day, {"raceId": rid}, r, no)
            if info:
                rows.append(info)
    if rows:
        pd.DataFrame(rows, columns=FM.INFO_COLS).to_sql("runner_info", con, if_exists="append",
                                                        index=False)
        con.commit()
    return len(rows)


def load(con):
    if not FM._table_exists(con, "runner_info"):
        return pd.DataFrame()
    i = pd.read_sql("SELECT * FROM runner_info", con)
    if i.empty:
        return i
    i["race_id"] = i["race_id"].astype(str)
    i = i.sort_values("ts").drop_duplicates(["race_id", "runner_no"], keep="last")
    st = pd.read_sql("SELECT race_id, runner_no, country, date, track, trainer AS tr, "
                     "position, win_odds, scratched FROM starts", con)
    st["race_id"] = st["race_id"].astype(str)
    d = i.merge(st, on=["race_id", "runner_no"], how="left", suffixes=("", "_s"))
    d["trainer"] = d["trainer"].fillna(d["tr"])
    d = d[~d["scratched"].fillna(False).astype(bool)]
    # markkinan todennäköisyys koko lähdöstä
    races = st[st["race_id"].isin(d["race_id"]) & ~st["scratched"].fillna(False).astype(bool)]
    inv = 1 / races["win_odds"]
    races = races.assign(p_market=inv / inv.groupby(races["race_id"]).transform("sum"))
    d = d.merge(races[["race_id", "runner_no", "p_market"]], on=["race_id", "runner_no"],
                how="left")
    d["ratkennut"] = d.groupby("race_id")["position"].transform(lambda x: x.notna().any())
    d["win"] = d["position"] == 1
    return d


def ae(g):
    w, e = g["win"].sum(), g["p_market"].sum()
    return pd.Series({"hevosia": len(g), "voittoja": int(w), "odotetut": e,
                      "A/E": w / e if e else np.nan,
                      "±95%": 1.96 * np.sqrt(e) / e if e else np.nan,
                      "ROI %": 100 * (g["win"] * g["win_odds"] - 1).mean()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=10, help="valmentajalistan vähimmäismäärä")
    a = ap.parse_args()
    con = connect()
    n_new = backfill(con)
    d = load(con)
    print(f"Välimuistista poimittu {n_new} uutta riviä. Tallitietoja yhteensä {len(d)} hevoselle "
          f"({d['race_id'].nunique() if len(d) else 0} lähtöä).")
    if d.empty:
        print("Ei vielä tallitietoja. Ne kertyvät livestä ja kerroinseurannasta "
              "(vain ennen lähtöä haetuissa riveissä)."); return
    print("Maittain:", d["country"].value_counts().to_dict())
    print("Kenttien täyttö:", {c: int(d[c].notna().sum()) for c in
                               ("comment_text", "placement_exp", "equip_text", "stats")})
    ex = d["stats"].dropna().head(1)
    if len(ex):
        print("\nstats-kentän rakenne (esimerkki):", ex.iat[0][:400])

    r = d[d["ratkennut"] & d["p_market"].notna()]
    print(f"\nRatkenneita {len(r)} hevosta / {r['race_id'].nunique()} lähtöä.")
    if r.empty:
        print("Tuloksia ei vielä ole – aja uudelleen, kun lähdöt ovat ratkenneet "
              "(python -m aitoto.live results)."); return

    print("\nSIJOITUSODOTUS (A/E kertoimiin nähden; > 1 = parempi kuin kerroin olettaa):")
    t = r.groupby(r["placement_exp"].fillna("(ei odotusta)")).apply(ae, include_groups=False)
    print(t.round(2).to_string())
    print("\nKommentti vs. ei kommenttia:")
    print(r.groupby(np.where(r["comment_text"].notna(), "kommentti", "ei kommenttia"))
          .apply(ae, include_groups=False).round(2).to_string())

    # valmentajien luotettavuus: A/E suhteessa saman odotusluokan keskiarvoon
    cat = r["placement_exp"].fillna("(ei odotusta)")
    base = r.groupby(cat).apply(lambda g: g["win"].sum() / g["p_market"].sum(),
                                include_groups=False)
    r = r.assign(cat=cat, odotettu_luokassa=r["p_market"] * cat.map(base))
    g = r.groupby("trainer")
    tt = pd.DataFrame({"hevosia": g.size(), "voittoja": g["win"].sum(),
                       "odotettu": g["odotettu_luokassa"].sum(),
                       "yleisin odotus": g["cat"].agg(lambda x: x.mode().iat[0])})
    tt = tt[tt["hevosia"] >= a.min_n]
    if len(tt):
        tt["luotettavuus"] = (tt["voittoja"] + K_SHRINK) / (tt["odotettu"] + K_SHRINK)
        tt["tulkinta"] = np.select([tt["luotettavuus"] >= 1.15, tt["luotettavuus"] <= 0.85],
                                   ["hevoset parempia kuin odotus (vähättelee)",
                                    "hevoset heikompia kuin odotus (yliarvioi)"], "")
        # luokittain: kertooko valmentaja eron hyvien ja huonojen välillä oikein?
        pv = r[r["trainer"].isin(tt.index)].groupby(["trainer", "cat"]).apply(
            lambda x: (x["win"].sum() + K_SHRINK) / (x["odotettu_luokassa"].sum() + K_SHRINK),
            include_groups=False).unstack()
        tt = tt.join(pv.add_prefix("A/E "))
        print(f"\nVALMENTAJAT (väh. {a.min_n} kommentoitua hevosta). luotettavuus = voitot / "
              "odotetut saman odotusluokan perusteella, kutistettu (1 = kuten muut).\n"
              "Sarakkeet 'A/E <luokka>': valmentajan hevoset kussakin odotusluokassa. Jos "
              "valmentajan VOITTAJA-luokka on alle muiden valmentajien ja varovainen luokka yli,\n"
              "hän puhuu liian positiivisesti ja päinvastoin. Huom: mukana on myös valmentajan "
              "yleinen taso.")
        print(tt.sort_values("luotettavuus").round(2).to_string())
    else:
        print(f"\nValmentajalista tulee, kun jollakin on vähintään {a.min_n} kommentoitua hevosta.")
    d.to_csv("tallitiedot.csv", index=False)
    print("\nKaikki kommentit: tallitiedot.csv")


if __name__ == "__main__":
    main()
