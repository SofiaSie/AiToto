"""Pelikassasimulaatio Kellyn kaavalla, maa kerrallaan.

    python -m aitoto.sim                                  # FI ja SE, 2024-01 – 2026-10
    python -m aitoto.sim --maat SE --alku 2025-01-01 --kelly 1 0.5 0.25

Malli opetetaan uudelleen jaksoittain (oletus neljännesvuosittain) vain sitä ennen
olevalla datalla, ja jakson pelit valitaan sillä mallilla (ei kurkistusta tulevaan).
Heikoimmat valmentajat lasketaan samoin opetusdatasta.

Neljä pelitapaa per maa:  voittaja / voittaja + kaksari,  EV-raja +10 % / +15 %.
  voittaja: korkeintaan 1 peli per lähtö (paras EV), p ≥ LIVE_MIN_P, kerroin ≤ LIVE_MAX_ODDS
  kaksari:  lähdön kolmen parhaan ylikerroinhevosen parit (enint. 3), joiden
            EV ≥ raja oikealla kaksarikertoimella ja kerroin ≤ KAK_MAX_ODDS.
            Vain lähdöt, joille on tallessa Veikkauksen oikeat parikertoimet.

Panos = Kelly-osuus × kassa ennen lähtöä:  f = (p·k − 1) / (k − 1)
(k = kerroin, p = mallin todennäköisyys). Oletus neljännes-Kelly (config.SIM_KELLY).
Rajat (config.py): panos enintään SIM_MAX_STAKE € per peli, päivän panokset yhteensä
enintään SIM_DAY_MAX × kassa päivän alussa. Jos kassa putoaa alle SIM_RESTART_BELOW €,
aloitetaan uudestaan SIM_BANK eurosta (uusi talletus); nettotulos = kassa − talletukset.
Kertoimena käytetään lopullista kerrointa (sama oletus kuin backtestissä).
"""

import argparse

import numpy as np
import pandas as pd

from . import config as C
from . import doubles as KAK
from . import model as M
from .common import odds_after_stake, pool_stake_cap


def kelly(p, k):
    k = np.asarray(k, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (p * k - 1) / (k - 1)
    return np.clip(np.nan_to_num(f), 0, 1)


def walk_forward(df, start, end, freq, maa):
    """Mallin ennusteet jaksoittain, opetus aina vain aiemmalla datalla."""
    feats = [f for f in M.feature_set(C.LIVE_FEATURE_SET, maa) if f in df]
    edges = list(pd.date_range(start, end, freq=freq))
    if not edges or edges[0] > pd.Timestamp(start):
        edges = [pd.Timestamp(start)] + edges
    edges.append(pd.Timestamp(end) + pd.Timedelta(days=1))
    parts = []
    for ps, pe in zip(edges[:-1], edges[1:]):
        tr = df[df["date"] < ps]
        te = df[(df["date"] >= ps) & (df["date"] < pe) & df["known"]].copy()
        if te.empty or tr.empty:
            continue
        coef, nr = M.fit(tr, feats)
        te["p_model"] = M.predict(te, coef)
        excl = set(M.worst_trainers(tr, ps).index)
        te["heikko_valm"] = te["trainer"].isin(excl)
        te["jakso"] = ps
        parts.append(te)
        print(f"  {maa} jakso {ps.date()} – {(pe - pd.Timedelta(days=1)).date()}: "
              f"opetus {nr} lähtöä, testi {te['race_id'].nunique()} lähtöä")
    return pd.concat(parts) if parts else pd.DataFrame()


def kak_candidates(te, db):
    """Kaksariparit (oikeilla kertoimilla) ja niiden toteuma."""
    pools = KAK.kak_pools(db)
    if pools.empty:
        return pd.DataFrame()
    real = KAK.real_pair_odds(db)
    pools = pools[pools["pool_id"].isin(real.keys()) & pools["race_id"].isin(te["race_id"])]
    g = dict(tuple(te.groupby("race_id")))
    out = []
    for _, pool in pools.drop_duplicates("race_id").iterrows():
        race = g[pool["race_id"]]
        if race["position"].notna().sum() < 2:
            continue
        excl = set(race.loc[race["heikko_valm"], "trainer"])
        pairs = KAK.race_pairs(pool, race, real=real, exclude=excl)
        if pairs.empty:
            continue
        pairs = pairs[pairs["kak_odds"].notna()]
        res = KAK.evaluate(pool, race, pairs, real)
        if res is not None and not res.empty:
            out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def simulate(races, win, kak, edge, with_kak, frac, bank0, min_stake, max_stake, day_max,
             restart_below, withdraw_at=None, withdraw_frac=0.5, withdraw_mode="osuus",
             kak_rule=None, kak_stake=None):
    """Kassan kehitys lähtö kerrallaan aikajärjestyksessä.

    - panos = frac × Kelly × kassa, enintään max_stake € per peli
    - päivän panokset yhteensä enintään day_max × kassa päivän alussa
    - jos kassa putoaa alle restart_below €, aloitetaan uudestaan bank0 eurosta
      (uusi talletus); tulos = loppukassa − talletukset
    """
    w = win[(win["ev"] >= edge) & (win["p_model"] >= C.LIVE_MIN_P)
            & (win["win_odds"] <= C.LIVE_MAX_ODDS) & ~win["heikko_valm"]]
    w = w.sort_values("ev", ascending=False).drop_duplicates("race_id").set_index("race_id")
    if with_kak and not kak.empty:
        kedge = kak_rule.get("edge", edge) if kak_rule else edge
        k = kak[(kak["ev"] >= kedge) & (kak["kak_odds"] <= C.KAK_MAX_ODDS)]
        if kak_rule and kak_rule.get("max_edge") is not None:
            k = k[k["ev"] <= kak_rule["max_edge"]]
        if kak_rule and kak_rule.get("tapa") == "A":
            k = k[(k["rank_a"] == 1) & (k["rank_b"] == 2)]
        kg = dict(tuple(k.groupby("race_id")))
    else:
        kg = {}
    bank, deposits, restarts = bank0, bank0, 0
    withdrawn, n_withdraw = 0.0, 0
    peak_eq, maxdd_eur = bank0, 0.0
    n_w = n_k = 0
    staked = profit_w = profit_k = 0.0
    curve = []
    cur_day, budget = None, 0.0
    for rid, day in races:
        if bank < restart_below:
            bank += bank0                       # nollassa -> uusi 100 € alku
            deposits += bank0
            restarts += 1
        if day != cur_day:
            cur_day, budget = day, day_max * bank
        bets = []                                     # (laji, Kelly-osuus, tuotto per 1 €)
        if rid in w.index:
            h = w.loc[rid]
            f = frac * kelly(h["p_model"], h["win_odds"])
            pool = h.get("win_pool", np.nan)
            cap = pool_stake_cap(pool, h["win_odds"], C.SIM_MAX_ODDS_DROP, C.WIN_PAYOUT)
            bets.append(("w", f, (h["position"] == 1), h["win_odds"], pool, cap))
        for _, pr in kg.get(rid, pd.DataFrame()).iterrows():
            f = (kak_stake / bank if kak_stake and bank > 0 else frac * kelly(pr["p"], pr["kak_odds"]))
            bets.append(("k", f, bool(pr["hit"]), pr["winner_odds"] if pr["hit"] else 0.0,
                         np.nan, None))
        stakes = [min(b[1] * bank, max_stake, b[5] if b[5] is not None else np.inf)
                  for b in bets]
        tot = sum(stakes)
        room = min(budget, bank)
        if tot > room > 0:
            stakes = [x * room / tot for x in stakes]
        elif room <= 0:
            stakes = [0.0] * len(stakes)
        change = 0.0
        for (kind, _, won, odds, pool, _c), stake in zip(bets, stakes):
            if stake <= 0 or stake < min_stake:
                continue
            if kind == "w":                      # oma panos laskee kerrointa (jos pooli tiedossa)
                odds = odds_after_stake(pool, odds, stake, C.WIN_PAYOUT)
            r = (odds if won else 0.0) - 1
            staked += stake
            budget -= stake
            change += stake * r
            if kind == "w":
                n_w += 1; profit_w += stake * r
            else:
                n_k += 1; profit_k += stake * r
        bank = max(bank + change, 0.0)
        if withdraw_at and bank >= withdraw_at and (withdraw_mode == "osuus" or bank > withdraw_at):         # voitot talteen
            # osuus: siirretään withdraw_frac kassasta; ylijäämä: kassa pidetään rajassa
            out = withdraw_frac * bank if withdraw_mode == "osuus" else bank - withdraw_at
            bank -= out
            withdrawn += out
            n_withdraw += 1
        eq = bank + withdrawn - (deposits - bank0)   # nettovarallisuus (talteen siirretyt mukana)
        peak_eq = max(peak_eq, eq)
        maxdd_eur = max(maxdd_eur, peak_eq - eq)
        curve.append((day, bank, withdrawn))
    return {"loppukassa €": bank, "talteen €": withdrawn, "nostoja": n_withdraw,
            "talletukset €": deposits, "uusia alkuja": restarts,
            "nettotulos €": bank + withdrawn - deposits, "suurin pudotus €": maxdd_eur,
            "voittajapelejä": n_w, "kaksaripareja": n_k, "panokset yht. €": staked,
            "tulos voittaja €": profit_w, "tulos kaksari €": profit_k,
            "ROI panoksista %": 100 * (profit_w + profit_k) / staked if staked else np.nan}, curve


def run_country(maa, a):
    print(f"\n{'=' * 30} {maa} {'=' * 30}")
    df = M.load(a.db, countries=[maa])
    if df.empty:
        print(f"Ei dataa maalle {maa}. Kerää: python -m aitoto.collect ALKU LOPPU --maat {maa}")
        return
    df = M.features(df, a.db)
    first = df["date"].min()
    start = max(pd.Timestamp(a.alku), first + pd.Timedelta(days=a.min_opetus))
    end = pd.Timestamp(a.loppu)
    if start > pd.Timestamp(a.alku):
        print(f"Dataa vasta {first.date()} alkaen -> malli tarvitsee vähintään {a.min_opetus} pv "
              f"opetusta, simulaatio alkaa {start.date()}.")
    print(f"Ydintekijät: {', '.join(f for f in M.feature_set(C.LIVE_FEATURE_SET, maa) if f != 'lp_market')}")
    te = walk_forward(df, start, end, a.refit, maa)
    if te.empty:
        print("Ei testattavia lähtöjä."); return
    te["ev"] = te["p_model"] * te["win_odds"] - 1
    order = (te.drop_duplicates("race_id")
             .assign(st=lambda d: d["start_time"].fillna(0) if "start_time" in d else 0)
             .sort_values(["date", "st", "race_no"]))
    races = list(zip(order["race_id"], order["date"]))
    kak = kak_candidates(te, a.db)
    n_kak = kak["race_id"].nunique() if not kak.empty else 0
    if n_kak:
        kd = te[te["race_id"].isin(kak["race_id"])]["date"]
        print(f"Kaksari: oikeat parikertoimet {n_kak} lähdölle "
              f"({kd.min().date()} – {kd.max().date()}), muissa lähdöissä vain voittaja.")
    else:
        print("Kaksari: oikeita parikertoimia ei ole tallessa tälle jaksolle -> "
              "'voittaja + kaksari' = pelkkä voittaja. Hae: python -m aitoto.collect ALKU LOPPU "
              f"--maat {maa}")
    rows, curves, saved = [], {}, {}
    for frac in a.kelly:
        for edge in a.edges:
            for with_kak in (False, True):
                name = f"{'voittaja+kaksari' if with_kak else 'voittaja'} EV {edge:+.0%}"
                res, curve = simulate(races, te, kak, edge, with_kak, frac, a.kassa, a.min_panos,
                                      a.max_panos, a.paiva_max, a.nollaraja,
                                      a.nosto, a.nosto_osuus, a.nosto_tapa,
                                      C.KAK_RULES.get(maa), C.KAK_STAKE)
                rows.append({"Kelly": f"{frac:g}", "pelitapa": name} | res)
                curves[f"{name} Kelly {frac:g}"] = pd.Series(
                    [b for _, b, _w in curve], index=[d for d, _, _w in curve])
                saved[f"{name} Kelly {frac:g}"] = pd.Series(
                    [w for _, _b, w in curve], index=[d for d, _, _w in curve])
    t = pd.DataFrame(rows)
    print(f"\nSIMULAATIO {maa} {start.date()} – {end.date()}, alkukassa {a.kassa:g} €, "
          f"{len(races)} lähtöä. Panos ≤ {a.max_panos:g} €, päivässä ≤ {a.paiva_max:.0%} kassasta, "
          f"alle {a.nollaraja:g} € -> uusi {a.kassa:g} € alku"
          + ((f", kassan noustessa {a.nosto:g} €:oon {a.nosto_osuus:.0%} talteen" if a.nosto_tapa == "osuus"
              else f", kassa enintään {a.nosto:g} € (ylijäämä talteen)") if a.nosto else "")
          + f". Panos rajattu niin, että oma panos laskee "
          f"kerrointa enintään {C.SIM_MAX_ODDS_DROP:.0%}, ja voitto lasketaan alentuneella kertoimella"
          f" (pooli tiedossa {te.drop_duplicates('race_id')['win_pool'].notna().mean() if 'win_pool' in te else 0:.0%} lähdöistä):")
    print(t.round(1).to_string(index=False))
    daily = pd.DataFrame({k: v.groupby(level=0).last() for k, v in curves.items()})
    daily.index.name = "päivä"
    sav = pd.DataFrame({k: v.groupby(level=0).last() for k, v in saved.items()})
    out = daily.join(sav.add_suffix(" talteen"))
    out.round(2).to_csv(f"sim_{maa}.csv")
    print(f"\nKassan kehitys päivittäin: sim_{maa}.csv")
    monthly = daily.groupby(daily.index.to_period("M")).last()
    full = [c for c in monthly.columns if c.endswith(f"Kelly {a.kelly[0]:g}")]
    print(f"\nKassa kuukauden lopussa (Kelly {a.kelly[0]:g}):")
    print(monthly[full].rename(columns=lambda c: c.rsplit(" Kelly", 1)[0]).round(0).to_string())
    if a.nosto:
        ms = sav.groupby(sav.index.to_period("M")).last()
        print(f"\nTalteen siirretty yhteensä kuukauden lopussa (Kelly {a.kelly[0]:g}):")
        print(ms[full].rename(columns=lambda c: c.rsplit(" Kelly", 1)[0]).round(0).to_string())
        print(f"\nKassa + talteen kuukauden lopussa (Kelly {a.kelly[0]:g}):")
        print((monthly[full] + ms[full]).rename(columns=lambda c: c.rsplit(" Kelly", 1)[0])
              .round(0).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(a.kelly), figsize=(7 * len(a.kelly), 4.5), squeeze=False)
        for ax, frac in zip(axes[0], a.kelly):
            for c in daily.columns:
                if c.endswith(f"Kelly {frac:g}"):
                    ax.plot(daily.index, daily[c], label=c.rsplit(" Kelly", 1)[0])
            ax.set_yscale("log"); ax.set_title(f"{maa}, Kelly {frac:g}")
            ax.axhline(a.kassa, color="grey", lw=0.8); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"sim_{maa}.png", dpi=120)
        print(f"Kuva: sim_{maa}.png")
    except ImportError:
        print("(Kuvaa varten: pip install matplotlib)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maat", default="FI,SE")
    ap.add_argument("--alku", default="2024-01-01")
    ap.add_argument("--loppu", default="2026-10-31")
    ap.add_argument("--kassa", type=float, default=C.SIM_BANK)
    ap.add_argument("--max-panos", type=float, default=C.SIM_MAX_STAKE, help="enimmäispanos per peli €")
    ap.add_argument("--paiva-max", type=float, default=C.SIM_DAY_MAX,
                    help="päivän panokset enintään tämä osuus kassasta päivän alussa (0.2 = 20 %%)")
    ap.add_argument("--nosto", type=float, default=C.SIM_WITHDRAW_AT,
                    help="kun kassa nousee tähän €, siirretään --nosto-osuus talteen (0 = ei nostoja)")
    ap.add_argument("--nosto-osuus", type=float, default=C.SIM_WITHDRAW_FRAC,
                    help="talteen siirrettävä osuus kassasta (0.5 = puolet)")
    ap.add_argument("--nosto-tapa", choices=["osuus", "ylijaama"], default="osuus",
                    help="osuus = siirrä --nosto-osuus kassasta; ylijaama = siirrä rajan ylittävä osa "
                         "(kassa pysyy rajassa)")
    ap.add_argument("--nollaraja", type=float, default=C.SIM_RESTART_BELOW,
                    help="kassa alle tämän € -> aloitetaan alusta uudella talletuksella")
    ap.add_argument("--kelly", type=float, nargs="+", default=[C.SIM_KELLY],
                    help="Kelly-osuudet: 1 = täysi, 0.25 = neljännes")
    ap.add_argument("--edges", type=float, nargs="+", default=[0.10, 0.15])
    ap.add_argument("--refit", default="QS", help="mallin päivitysväli: QS = neljännes, MS = kuukausi")
    ap.add_argument("--min-opetus", type=int, default=365, help="opetusdataa vähintään (pv)")
    ap.add_argument("--min-panos", type=float, default=C.SIM_MIN_STAKE,
                    help="pienin panos €, pienemmät jätetään pelaamatta")
    ap.add_argument("--db", default=C.DB_PATH)
    a = ap.parse_args()
    for maa in [m.strip().upper() for m in a.maat.split(",") if m.strip()]:
        run_country(maa, a)
    print("\nHUOM: oma kerroinvaikutus on mukana vain lähdöissä, joiden poolin koko on tiedossa.")
    print("Kerroin on lopullinen kerroin; pelihetken kerroin voi poiketa siitä.")


if __name__ == "__main__":
    main()
