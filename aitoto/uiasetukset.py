"""Käyttöliittymän asetussivu: tallentaa valinnat omat_asetukset.py-tiedoston loppuun
omaan lohkoonsa. Muut omat rivisi tiedostossa säilyvät ennallaan."""

import importlib
import os

from . import config as C

PATH = "omat_asetukset.py"
BEGIN = "# --- käyttöliittymän asetukset (älä muokkaa tätä lohkoa käsin) ---"
END = "# --- käyttöliittymän asetukset loppuu ---"

# nimi, selite, tyyppi
FIELDS = [
    ("LIVE_COUNTRIES", "Live-maat", "maat"),
    ("LIVE_EDGE", "Voittaja: vaadittu EV", "pct"),
    ("LIVE_MIN_P", "Voittaja: vähimmäistodennäköisyys", "pct"),
    ("LIVE_MAX_ODDS", "Voittaja: enimmäiskerroin", "float"),
    ("SIM_BANK", "Paperikassan aloitus €", "float"),
    ("SIM_KELLY", "Kelly-osuus (0.25 = neljännes)", "float"),
    ("SIM_MAX_STAKE", "Enimmäispanos per peli €", "float"),
    ("SIM_DAY_MAX", "Päivän panokset enintään (osuus kassasta)", "pct"),
    ("KAK_RULES", "Kaksarisäännöt maittain", "kak"),
    ("KAK_MAX_MIN_BEFORE", "Kaksari: pelimerkintä vasta kun lähtöön ≤ min", "int"),
    ("KAK_STAKE", "Kaksari: panos per pari €", "float"),
    ("OMA_KASSA_ALKU", "Omien pelien aloituskassa €", "float"),
    ("BOT_MODE", "Botin tila", "str"),
    ("BOT_KAK_MODE", "Botin kaksaritila", "str"),
    ("BOT_COUNTRIES", "Botin maat", "maat"),
    ("BOT_MAX_STAKE", "Botti: enimmäispanos per peli €", "float"),
    ("BOT_DAY_MAX", "Botti: panokset päivässä enintään €", "float"),
    ("BOT_MIN_STAKE", "Botti: vähimmäispanos €", "float"),
    ("BOT_MAX_EV", "Botti: EV-yläraja (epäilyttävä data)", "float"),
    ("BOT_LEAD_S", "Botti: pelaa kun lähtöön ≤ s", "int"),
    ("BOT_NTFY_TOPIC", "Botti: ntfy-kanava", "str"),
]


def current():
    return {k: getattr(C, k) for k, _, _ in FIELDS if hasattr(C, k)}


def _strip_block(text):
    if BEGIN in text and END in text:
        a, b = text.index(BEGIN), text.index(END) + len(END)
        text = text[:a].rstrip("\n") + "\n" + text[b:].lstrip("\n")
    return text.strip("\n")


def save(values):
    """Kirjoita arvot lohkoon ja lataa config uudelleen (kaikki moduulit näkevät uudet arvot)."""
    old = open(PATH, encoding="utf-8").read() if os.path.exists(PATH) else ""
    lines = [BEGIN] + [f"{k} = {values[k]!r}" for k, _, _ in FIELDS if k in values] + [END]
    body = _strip_block(old)
    text = (body + "\n\n" if body else "") + "\n".join(lines) + "\n"
    with open(PATH, "w", encoding="utf-8") as f:
        f.write(text)
    reload()


def reset():
    """Poista käyttöliittymän lohko (palataan config.py:n ja omien rivien arvoihin)."""
    if os.path.exists(PATH):
        body = _strip_block(open(PATH, encoding="utf-8").read())
        with open(PATH, "w", encoding="utf-8") as f:
            f.write(body + "\n" if body else "")
    reload()


def reload():
    importlib.reload(C)
