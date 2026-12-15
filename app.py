"""AiToto – käyttöliittymä.

Käynnistys AiToto-kansiossa:   python -m streamlit run app.py   (tai aja_ui.bat)
Avautuu selaimeen osoitteeseen http://localhost:8501
"""

import contextlib
import datetime as dt
import glob
import io
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

from aitoto import config as C
from aitoto import doubles as KAK
from aitoto import live as L
from aitoto import omat as O
from aitoto import uiasetukset as U

st.set_page_config(page_title="AiToto", page_icon="🐎", layout="wide")
HKI = "Europe/Helsinki"


# ---------------------------------------------------------------- apurit

def captured(fn, *a, **k):
    """Aja funktio ja ota sen tulosteet talteen (näytetään sivulla)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = fn(*a, **k)
    return res, buf.getvalue()


def mins_to(start_ms):
    try:
        return (float(start_ms) / 1000 - time.time()) / 60
    except (TypeError, ValueError):
        return np.nan


def fmt_eur(x):
    return f"{x:,.2f} €".replace(",", " ")


def horse_table(r):
    """Yhden lähdön hevostaulukko näytettäväksi."""
    t = r.sort_values("p_model", ascending=False)
    out = pd.DataFrame({
        "nro": t["runner_no"].astype(int),
        "hevonen": t["horse"].astype(str),
        "kerroin": t["win_odds"].round(2),
        "markkina %": (100 * t["p_market"]).round(1),
        "malli %": (100 * t["p_model"]).round(1),
        "raja": t["raja_kerroin"].round(2),
        "EV %": (100 * t["ev"]).round(0),
        "panos €": np.where(t["pick"], t["panos"], np.nan),
        "tekijät": t["tekijat"].fillna(""),
        "kuski": t.get("driver", pd.Series("", index=t.index)).fillna(""),
        "valmentaja": t.get("trainer", pd.Series("", index=t.index)).fillna(""),
    })
    if "drift_adj" in t:
        out["liike p×"] = t["drift_adj"].round(3)
    pick = t["pick"].values
    weak = t["heikko_valm"].values if "heikko_valm" in t else np.zeros(len(t), bool)
    fmt = {"kerroin": "{:.2f}", "markkina %": "{:.1f}", "malli %": "{:.1f}", "raja": "{:.2f}",
           "EV %": "{:+.0f}", "panos €": lambda v: "" if pd.isna(v) else f"{v:.2f}",
           "liike p×": "{:.3f}"}
    out = out.reset_index(drop=True)
    return out.style.apply(lambda row: style_row(row, pick, weak), axis=1).format(
        {k: v for k, v in fmt.items() if k in out}, na_rep="")


def style_row(row, pick, weak):
    i = row.name
    if pick[i]:
        return ["background-color: rgba(46,160,67,.25); font-weight: 600"] * len(row)
    if weak[i]:
        return ["color: #888"] * len(row)
    return [""] * len(row)


def bank_bar(info):
    if not info:
        return
    cols = st.columns(len(info))
    for c, (m, (bank, dep, n, budget)) in zip(cols, info.items()):
        c.metric(f"Paperikassa {m}", fmt_eur(bank),
                 f"tänään panoksia jäljellä {fmt_eur(max(budget, 0))}", delta_color="off")


def played_form_win(h, key):
    """Pelasin-lomake voittajapelille."""
    with st.form(key):
        c1, c2, c3 = st.columns([1, 1, 1])
        panos = c1.number_input("Panos €", min_value=0.0, step=0.5,
                                value=float(round(h["panos"], 2)) if h["panos"] > 0 else 1.0)
        kerroin = c2.number_input("Kerroin pelatessa", min_value=1.0, step=0.01,
                                  value=float(round(h["win_odds"], 2)))
        c3.write("")
        ok = c3.form_submit_button("✅ Pelasin", use_container_width=True)
    if ok:
        if O.already(h["race_id"], "voittaja", int(h["runner_no"])):
            st.warning("Tämä peli on jo kirjattu omiin peleihin – kirjattiin silti uudelleen.")
        O.add({"date": str(pd.Timestamp(int(h["start_time"]), unit="ms", tz="UTC")
                           .tz_convert(HKI).date()),
               "country": h["country"], "race_id": int(h["race_id"]),
               "start_time": int(h["start_time"]), "track": h["track"],
               "race_no": int(h["race_no"]), "laji": "voittaja", "no_a": int(h["runner_no"]),
               "hevoset": h["horse"], "panos": panos, "kerroin_peli": kerroin,
               "p_malli": float(h["p_model"]), "ev_peli": float(h["p_model"] * kerroin - 1)})
        st.success(f"Kirjattu: {int(h['runner_no'])} {h['horse']} {panos:.2f} € @ {kerroin:.2f}")


def kak_block(kak, race_id, key):
    if kak is None or len(kak) == 0:
        return
    k = kak[kak["race_id"] == race_id]
    if k.empty:
        st.caption("Kaksari: ei poolia tai parikertoimia tälle lähdölle.")
        return
    k = k.sort_values("ev", ascending=False)
    st.markdown("**Kaksari** (2 ensimmäistä, järjestys vapaa · A = 2 parasta, "
                "B = 3 parasta ristiin = 3 paria · ~ = arvioitu kerroin)")
    show = pd.DataFrame({
        "pari": [f"{int(a)}-{int(b)}" for a, b in zip(k["no_a"], k["no_b"])],
        "hevoset": [f"{x} + {y}" for x, y in zip(k["horse_a"], k["horse_b"])],
        "kerroin": [("~" if s == "arvio" else "") + f"{v:.1f}"
                    for s, v in zip(k["kerroin"], k["kak_odds"])],
        "p %": (100 * k["p"]).round(1).values,
        "EV %": (100 * k["ev"]).round(0).values,
        "pelaa": k["pelaa"].fillna("").values,
    })
    st.dataframe(show, hide_index=True, use_container_width=True)
    rule = C.KAK_RULES.get(k["country"].iat[0])
    if not rule:
        st.caption(f"{k['country'].iat[0]}: kaksari vain seurannassa (ei sääntöä asetuksissa).")
        return
    sel = k[k["pelaa"].fillna("") != ""]
    if sel.empty:
        mins = mins_to(k["start_time"].iat[0])
        lim = rule.get("max_min_before", C.KAK_MAX_MIN_BEFORE)
        if lim and mins > lim:
            st.caption(f"Kaksarin pelimerkintä vasta, kun lähtöön on ≤ {lim} min "
                       f"(nyt {mins:.0f} min). Hae uudelleen lähempänä lähtöä.")
        return
    with st.form(key):
        stake = st.number_input("Panos per pari €", min_value=0.0, step=0.5,
                                value=float(C.KAK_STAKE or 1.0))
        ok = st.form_submit_button(f"✅ Pelasin merkityt parit ({len(sel)} kpl)")
    if ok:
        for _, p in sel.iterrows():
            O.add({"date": str(pd.Timestamp(int(p["start_time"]), unit="ms", tz="UTC")
                               .tz_convert(HKI).date()),
                   "country": p["country"], "race_id": int(p["race_id"]),
                   "start_time": int(p["start_time"]), "track": p["track"],
                   "race_no": int(p["race_no"]), "laji": "kaksari", "pool_id": p["pool_id"],
                   "no_a": int(p["no_a"]), "no_b": int(p["no_b"]),
                   "hevoset": f"{p['horse_a']} + {p['horse_b']}", "panos": stake,
                   "kerroin_peli": float(p["kak_odds"]), "p_malli": float(p["p"]),
                   "ev_peli": float(p["ev"]), "muistiinpano": f"tapa {p['pelaa']}"})
        st.success(f"Kirjattu {len(sel)} kaksariparia.")


def show_race(r, kak, key_prefix, played=True):
    r0 = r.iloc[0]
    mins = mins_to(r0["start_time"])
    when = "alkanut" if r0.get("alkanut", False) or mins <= 0 else f"{mins:.0f} min lähtöön"
    st.subheader(f"{r0['track']} · lähtö {int(r0['race_no'])} · klo {r0['lahtoaika']}  ({when})")
    if "puuttuu" in r and r["puuttuu"].iat[0] > 0:
        st.error(f"Kerroin puuttuu {int(r['puuttuu'].iat[0])} hevoselta – markkinaosuudet ja EV:t "
                 "ovat vääriä, eikä lähdöstä tehdä pelimerkintää. Hae uudelleen hetken päästä.")
    st.dataframe(horse_table(r), hide_index=True, use_container_width=True)
    picks = r[r["pick"]]
    if len(picks) and played:
        h = picks.iloc[0]
        st.markdown(f"#### 🎯 PELI: {int(h['runner_no'])} {h['horse']} – "
                    f"panos **{h['panos']:.2f} €** (kerroin {h['win_odds']:.2f}, "
                    f"raja {h['raja_kerroin']:.2f}, EV {100 * h['ev']:+.0f} %)")
        if h["panos"] <= 0:
            st.caption("Panos 0: päivän panosraja on täynnä tai poolin koko rajoittaa.")
        played_form_win(h, f"{key_prefix}_win_{r0['race_id']}")
    elif played:
        st.caption(f"Ei voittajapeliä (EV ≥ {C.LIVE_EDGE:.0%}, p ≥ {C.LIVE_MIN_P:.0%}, "
                   f"kerroin ≤ {C.LIVE_MAX_ODDS:g}).")
    if played:
        kak_block(kak, r0["race_id"], f"{key_prefix}_kak_{r0['race_id']}")


# ---------------------------------------------------------------- sivupalkki

st.sidebar.title("🐎 AiToto")
page = st.sidebar.radio("Näkymä", ["Seuraava lähtö", "Päivän ohjelma", "Omat pelit",
                                   "Kassa ja raportti", "Asetukset"])
maat = st.sidebar.multiselect("Maat", ["FI", "SE"], default=list(C.LIVE_COUNTRIES))
day = st.sidebar.date_input("Päivä", dt.date.today())
seur = os.path.join("live", "seuranta.log")
if os.path.exists(seur):
    age = (time.time() - os.path.getmtime(seur)) / 60
    st.sidebar.caption(("🟢" if age < 15 else "⚪") +
                       f" Kerroinseuranta: loki päivitetty {age:.0f} min sitten")
else:
    st.sidebar.caption("⚪ Kerroinseuranta ei käynnissä (aja_seuranta.bat)")
if not os.path.exists(C.DB_PATH):
    st.error(f"Tietokantaa {C.DB_PATH} ei löydy. Käynnistä käyttöliittymä AiToto-kansiosta.")
    st.stop()


# ---------------------------------------------------------------- sivut

if page == "Seuraava lähtö":
    st.title("Seuraava lähtö")
    c1, c2 = st.columns([1, 3])
    n = c1.number_input("Lähtöjä", 1, 5, 1)
    if c2.button("🔄 Hae tuoreet kertoimet ja laske", type="primary"):
        if not maat:
            st.warning("Valitse vähintään yksi maa.")
        else:
            with st.spinner("Haetaan Veikkaukselta… (ensimmäinen haku päivässä tekee täyden ajon, "
                            "kestää muutaman minuutin)"):
                st.session_state["next"] = L.next_races(maat, day, int(n))
                st.session_state["next_at"] = time.time()
    res = st.session_state.get("next")
    if res is None:
        st.info("Paina **Hae tuoreet kertoimet**. Voit hakea niin usein kuin haluat; Veikkaus "
                "päivittää kertoimet kerran minuutissa. Pelaa mieluiten aivan lähdön alla.")
    else:
        age = time.time() - st.session_state["next_at"]
        st.caption(f"Haettu {age / 60:.0f} min {age % 60:.0f} s sitten. "
                   f"Kaikki haut kirjataan livetestiin (live/pelit.csv).")
        for x in res.get("notes", []):
            st.caption(x)
        if "msg" in res:
            st.info(res["msg"])
        else:
            bank_bar(res["info"])
            today = res["today"]
            for rid, r in today.sort_values(["start_time", "race_no"]).groupby("race_id", sort=False):
                st.divider()
                show_race(r, res["kak"], "next")

elif page == "Päivän ohjelma":
    st.title(f"Päivän ohjelma {day:%d.%m.%Y}")
    st.caption("Täysi ajo hakee päivän ravit, päivittää analyysitaulun ja laskee kaikki lähdöt "
               "aamun kertoimilla. Lopulliset pelit kannattaa katsoa Seuraava lähtö -näkymästä "
               "juuri ennen lähtöä.")
    if st.button("▶️ Aja päivän ennuste (täysi ajo)", type="primary"):
        with st.spinner("Haetaan ja lasketaan… tämä kestää muutaman minuutin"):
            res, out = captured(L.run_today, maat, day)
        st.session_state["today"] = res
        st.session_state["today_day"] = day
    res = st.session_state.get("today") if st.session_state.get("today_day") == day else None
    if res is None:
        files = sorted(glob.glob(os.path.join("live", f"ennuste_{day}_*.csv")))
        if files:
            st.caption(f"Viimeisin tallennettu ennuste: {os.path.basename(files[-1])}")
            d = pd.read_csv(files[-1])
            for (track, rno), r in d.groupby(["track", "race_no"], sort=False):
                pk = r[r["pick"].astype(str).str.lower().isin(["true", "1"])]
                lab = f"{r['lahtoaika'].iat[0]}  {track} lähtö {int(rno)}"
                if len(pk):
                    lab += f"  🎯 {int(pk['runner_no'].iat[0])} {pk['horse'].iat[0]}"
                with st.expander(lab):
                    st.dataframe(r.drop(columns=["date"]), hide_index=True,
                                 use_container_width=True)
        else:
            st.info("Ei vielä ennustetta tälle päivälle.")
    elif "msg" in res:
        st.info(res["msg"])
    else:
        bank_bar(res["info"])
        for m, w in res["worst_by"].items():
            if len(w):
                st.caption(f"{m}: ei pelejä heikoimpien valmentajien hevosille: " + ", ".join(w.index))
        today = res["today"]
        np_ = int(today.loc[~today["alkanut"], "pick"].sum())
        st.write(f"Pelejä alkamattomissa lähdöissä: **{np_}**")
        for rid, r in today.sort_values(["start_time", "race_no"]).groupby("race_id", sort=False):
            r0 = r.iloc[0]
            pk = r[r["pick"]]
            lab = f"{r0['lahtoaika']}  {r0['track']} lähtö {int(r0['race_no'])}"
            if len(pk):
                lab += f"  🎯 {int(pk['runner_no'].iat[0])} {pk['horse'].iat[0]}"
            if r0["alkanut"]:
                lab += "  (alkanut)"
            with st.expander(lab):
                st.dataframe(horse_table(r), hide_index=True, use_container_width=True)

elif page == "Omat pelit":
    st.title("Omat pelit")
    st.caption("Pelit, jotka merkitsit Pelasin-napilla. Tulokset lasketaan lopullisella "
               "kertoimella, kun lähdön tulos on haettu.")
    if st.button("🏁 Hae tulokset Veikkaukselta"):
        with st.spinner("Haetaan tulokset…"):
            _, out = captured(L.cmd_results, None)
        st.session_state["report_text"] = out
    d = O.settle()
    if d.empty:
        st.info("Ei vielä omia pelejä.")
    else:
        summ = O.summary(d)
        cols = st.columns(max(len(summ), 1))
        for c, (m, s) in zip(cols, summ.items()):
            c.metric(f"Oma kassa {m}", fmt_eur(s["kassa"]), f"tulos {s['tulos']:+.2f} €")
            c.caption(f"{s['pelejä']} ratkennutta, {s['avoimia']} avointa "
                      f"({fmt_eur(s['avoimet panokset'])}) · ROI "
                      + ("–" if pd.isna(s["ROI %"]) else f"{s['ROI %']:+.1f} %"))
        view = d.copy()
        view["pari/nro"] = [f"{int(a)}-{int(b)}" if l == "kaksari" else f"{int(a)}"
                            for l, a, b in zip(view["laji"], view["no_a"],
                                               view["no_b"].fillna(0))]
        show = view[["date", "country", "track", "race_no", "laji", "pari/nro", "hevoset",
                     "panos", "kerroin_peli", "kerroin_lopullinen", "tila", "tulos"]]
        st.dataframe(show.iloc[::-1], use_container_width=True)
        with st.expander("Poista virheellinen kirjaus", expanded=False):
            idx = st.selectbox("Rivi (indeksi taulukon vasemmasta reunasta)", list(d.index)[::-1])
            if st.button("Poista rivi"):
                O.remove(idx)
                st.rerun()

    blog = os.path.join("live", "botti.csv")
    if os.path.exists(blog):
        st.subheader("Botin loki")
        if os.path.exists(os.path.join("live", "BOTTI_SEIS")):
            st.error("Hätäpysäytys päällä (live\\BOTTI_SEIS) – botti ei pelaa.")
        b = pd.read_csv(blog)
        b["klo"] = pd.to_datetime(b["ts"], utc=True, errors="coerce").dt.tz_convert(HKI) \
            .dt.strftime("%d.%m. %H:%M")
        b = b.reindex(columns=list(b.columns) + [c for c in ["laji"] if c not in b])
        st.dataframe(b[["klo", "tila", "laji", "track", "race_no", "runner_no", "horse", "kerroin",
                        "raja_kerroin", "ev", "panos", "tulos", "viesti"]].iloc[::-1],
                     hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    if c1.button("⛔ Hätäpysäytys botille"):
        os.makedirs("live", exist_ok=True)
        open(os.path.join("live", "BOTTI_SEIS"), "w").close()
        st.rerun()
    if c2.button("▶️ Poista hätäpysäytys"):
        if os.path.exists(os.path.join("live", "BOTTI_SEIS")):
            os.remove(os.path.join("live", "BOTTI_SEIS"))
        st.rerun()

elif page == "Kassa ja raportti":
    st.title("Kassa ja raportti")
    out = L.evaluate(quiet=True)
    settled = out[1] if out else None
    st.subheader("Paperikassa (mallin kaikki pelimerkinnät Kelly-panoksilla)")
    cols = st.columns(max(len(maat), 1))
    for c, m in zip(cols, maat):
        bank, dep, nn = L.bank_status(m, pd.Timestamp.max.normalize(), settled)
        c.metric(m, fmt_eur(bank), f"nettotulos {bank - dep:+.2f} € · {nn} peliä",
                 delta_color="normal" if bank >= dep else "inverse")
    hist = {m: L.bank_history(m, settled) for m in maat}
    hist = {m: h.set_index("st")["kassa"] for m, h in hist.items() if len(h)}
    if hist:
        st.line_chart(pd.DataFrame(hist).ffill())
    summ = O.summary()
    if summ:
        st.subheader("Oma kassa (oikeasti pelatut)")
        cols = st.columns(len(summ))
        for c, (m, s) in zip(cols, summ.items()):
            c.metric(m, fmt_eur(s["kassa"]), f"tulos {s['tulos']:+.2f} € · {s['pelejä']} peliä")
    st.subheader("Livetestin raportti")
    c1, c2 = st.columns(2)
    if c1.button("🏁 Hae tulokset ja päivitä raportti"):
        with st.spinner("Haetaan tulokset…"):
            _, txt = captured(L.cmd_results, None)
        st.session_state["report_text"] = txt
    if c2.button("📄 Näytä raportti (ei hakua)"):
        _, txt = captured(L.report)
        st.session_state["report_text"] = txt
    if st.session_state.get("report_text"):
        st.code(st.session_state["report_text"], language=None)

elif page == "Asetukset":
    st.title("Asetukset")
    st.caption("Tallennus kirjoittaa arvot omat_asetukset.py-tiedostoon (omat rivisi säilyvät). "
               "Huom: pelisääntöjen muuttaminen kesken seurannan sekoittaa livetestin vertailun.")
    cur = U.current()
    vals = {}
    with st.form("asetukset"):
        st.markdown("**Voittajapeli**")
        c1, c2, c3 = st.columns(3)
        vals["LIVE_COUNTRIES"] = c1.multiselect("Live-maat", ["FI", "SE"], cur["LIVE_COUNTRIES"])
        vals["LIVE_EDGE"] = c2.number_input("Vaadittu EV", 0.0, 2.0, float(cur["LIVE_EDGE"]), 0.01,
                                            help="0.15 = pelaa jos p × kerroin ≥ 1.15")
        vals["LIVE_MIN_P"] = c3.number_input("Vähimmäis-p", 0.0, 1.0, float(cur["LIVE_MIN_P"]), 0.01)
        vals["LIVE_MAX_ODDS"] = c1.number_input("Enimmäiskerroin", 1.0, 1000.0,
                                                float(cur["LIVE_MAX_ODDS"]), 1.0)
        st.markdown("**Kassa ja panokset**")
        c1, c2, c3, c4 = st.columns(4)
        vals["SIM_BANK"] = c1.number_input("Paperikassan aloitus €", 1.0, 1e6, float(cur["SIM_BANK"]), 10.0)
        vals["SIM_KELLY"] = c2.number_input("Kelly-osuus", 0.0, 1.0, float(cur["SIM_KELLY"]), 0.05)
        vals["SIM_MAX_STAKE"] = c3.number_input("Enimmäispanos €", 0.0, 1e5, float(cur["SIM_MAX_STAKE"]), 5.0)
        vals["SIM_DAY_MAX"] = c4.number_input("Päivän enimmäisosuus kassasta", 0.0, 1.0,
                                              float(cur["SIM_DAY_MAX"]), 0.05)
        vals["OMA_KASSA_ALKU"] = c1.number_input("Oman kassan aloitus €", 0.0, 1e6,
                                                 float(cur["OMA_KASSA_ALKU"]), 10.0)
        st.markdown("**Kaksari**")
        c1, c2 = st.columns(2)
        vals["KAK_MAX_MIN_BEFORE"] = int(c1.number_input(
            "Pelimerkintä kun lähtöön ≤ min (0 = aina)", 0, 600, int(cur["KAK_MAX_MIN_BEFORE"]), 1))
        vals["KAK_STAKE"] = c2.number_input("Panos per pari €", 0.0, 1000.0, float(cur["KAK_STAKE"]), 0.5)
        rules = {}
        for m in ["FI", "SE"]:
            r = cur["KAK_RULES"].get(m)
            c1, c2, c3, c4 = st.columns(4)
            on = c1.checkbox(f"Pelaa kaksaria {m}", value=r is not None, key=f"kon_{m}")
            e = c2.number_input(f"{m} EV vähintään", 0.0, 5.0, float((r or {}).get("edge", 0.30)),
                                0.05, key=f"ke_{m}")
            mx = c3.number_input(f"{m} EV enintään (0 = ei rajaa)", 0.0, 50.0,
                                 float((r or {}).get("max_edge") or 0.0), 0.05, key=f"kx_{m}")
            tapa = c4.selectbox(f"{m} tapa", ["B", "A", "AB"],
                                index=["B", "A", "AB"].index((r or {}).get("tapa", "B")),
                                key=f"kt_{m}")
            if on:
                rr = dict(r or {})
                rr.update({"edge": round(e, 4), "tapa": tapa})
                if mx > 0:
                    rr["max_edge"] = round(mx, 4)
                else:
                    rr.pop("max_edge", None)
                rules[m] = rr
        vals["KAK_RULES"] = rules
        st.markdown("**Pelibotti** (aja_botti.bat) – testitila ei pelaa, vaan antaa Veikkauksen "
                    "tarkastaa pelin. Vaihda tilaan *oikea* vasta, kun testi on toiminut.")
        c1, c2, c3, c4 = st.columns(4)
        vals["BOT_MODE"] = c1.selectbox("Botin tila", ["testi", "oikea"],
                                        index=["testi", "oikea"].index(cur["BOT_MODE"]))
        vals["BOT_COUNTRIES"] = c2.multiselect("Botin maat", ["FI", "SE"], cur["BOT_COUNTRIES"])
        vals["BOT_MAX_STAKE"] = c3.number_input("Enimmäispanos/peli €", 0.0, 1000.0,
                                                float(cur["BOT_MAX_STAKE"]), 1.0)
        vals["BOT_DAY_MAX"] = c4.number_input("Panokset/päivä enintään €", 0.0, 10000.0,
                                              float(cur["BOT_DAY_MAX"]), 5.0)
        vals["BOT_MIN_STAKE"] = c1.number_input("Vähimmäispanos €", 0.0, 100.0,
                                                float(cur["BOT_MIN_STAKE"]), 0.1)
        vals["BOT_MAX_EV"] = c2.number_input("EV-yläraja (1.0 = +100 %)", 0.1, 20.0,
                                             float(cur["BOT_MAX_EV"]), 0.1)
        vals["BOT_LEAD_S"] = int(c3.number_input("Pelaa kun lähtöön ≤ s", 60, 900,
                                                 int(cur["BOT_LEAD_S"]), 10))
        vals["BOT_NTFY_TOPIC"] = c4.text_input("ntfy-kanava (tyhjä = ei)", cur["BOT_NTFY_TOPIC"])
        vals["BOT_KAK_MODE"] = c1.selectbox("Kaksari botissa", ["testi", "pois", "oikea"],
                                            index=["testi", "pois", "oikea"].index(cur["BOT_KAK_MODE"]),
                                            help="Kaksaripari(t) KAK_RULES-säännöillä, panos KAK_STAKE/pari")
        saved = st.form_submit_button("💾 Tallenna", type="primary")
    if saved:
        vals = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in vals.items()}
        U.save(vals)
        st.success("Tallennettu omat_asetukset.py-tiedostoon. Uudet arvot ovat käytössä heti.")
    if st.button("Palauta oletukset (poista käyttöliittymän asetuslohko)"):
        U.reset()
        st.rerun()
