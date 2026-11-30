"""Ratojen luokittelu. Muokkaa vapaasti – tämä on oma jakosi."""

import re
import unicodedata

# ryhmä -> radat (pienillä kirjaimilla). Muut radat = "keski".
# Loppusuoran pituus metreinä.
# Suomi: Sofian koostama lista 11/2026 (Vermo: absoluuttinen suora n. 175 m, ilmoitettu 200 m;
#        Oulu: maalin paikkaa siirretty -> 224 m). Ruotsi: travstugan.se/travbanor.
STRETCH_M = {
    # Suomi, maakuntaradat
    "kaustinen": 250, "oulu": 224, "ylivieska": 220, "vermo": 175, "teivo": 186,
    "kajaani": 185, "turku": 180, "lappeenranta": 180, "tornio": 180, "forssa": 180,
    "jyväskylä": 180, "kouvola": 180, "kuopio": 180, "lahti": 180, "pori": 180,
    "seinäjoki": 180, "joensuu": 178, "vaasa": 175, "rovaniemi": 173, "mikkeli": 170,
    # Suomi, kesäradat
    "riihimäki": 180, "loviisa": 175, "power park": 170, "härmä": 170, "kokemäki": 165,
    "mariehamn": 160, "kaukonen": 150, "kurtakko": 150, "halsua": 155, "suonenjoki": 155,
    # Ruotsi
    "arvika": 114, "axevalla": 227, "bergsåker": 200, "boden": 200, "bollnäs": 207,
    "dannero": 200, "eskilstuna": 182, "färjestad": 177, "gävle": 178, "halmstad": 203,
    "hagmyren": 161, "hoting": 160, "jägersro": 190, "kalmar": 207, "karlshamn": 157,
    "lindesberg": 192, "lycksele": 200, "mantorp": 177, "oviken": 140, "romme": 205,
    "rättvik": 187, "skellefteå": 175, "solvalla": 196, "solänget": 193, "tingsryd": 218,
    "umåker": 211, "vaggeryd": 200, "visby": 156, "åby": 180, "åmål": 105, "årjäng": 205,
    "örebro": 175, "östersund": 218,
}
LONG_MIN_M = 200     # loppusuora ≥ tämä -> "pitkä"
SHORT_MAX_M = 170    # loppusuora ≤ tämä -> "lyhyt" (Suomi; Ruotsissa 182, ks. alla)

# ryhmä -> radat (pienillä kirjaimilla). Muut radat = "keski". Johdettu STRETCH_M:stä;
# lisää käsin radat, joiden metrejä ei tiedetä.
# Sofian alkuperäinen tuntumajako (Suomi)
GROUPS_TUNTUMA_FI = {
    # pitkä = "kenttä kääntyy": takaa ehtii (pitkä/leveä suora). Oulu: maali siirretty -> 224 m
    "pitkä": ["forssa", "jyväskylä", "joensuu", "kajaani", "lieksa", "kaustinen", "oulu",
              "ylivieska"],
    # lyhyt = keulapainotteinen: takaa vaikea ehtiä (lyhyt suora, kaarteet, profiili)
    "lyhyt": ["mikkeli", "vermo", "lahti", "power park", "kuopio", "kouvola",
              "riihimäki", "kaukonen", "kurtakko", "halsua", "suonenjoki"],
}

GROUPS_METRIT = {
    "pitkä": sorted(t for t, m in STRETCH_M.items() if m >= LONG_MIN_M
                    and t not in ("bergsåker", "boden", "dannero", "lycksele", "vaggeryd",
                                  "halmstad")),   # Ruotsin 200–203 m = keskikastia
    "lyhyt": sorted(t for t, m in STRETCH_M.items()
                    if m <= SHORT_MAX_M or (m <= 182 and t in (
                        "eskilstuna", "färjestad", "gävle", "mantorp", "skellefteå", "åby",
                        "örebro"))),
}
OPEN_STRETCH = {"jyväskylä", "åby", "skellefteå"}   # Suomessa vain Killeri (Hippos 2/2024)

# Jyrkät kaarteet / vähäinen kallistus (Sofian tuntuma) -> laukkariski? python -m aitoto.gallop
TIGHT_CURVES = {"kouvola", "forssa", "ylivieska", "lieksa", "halsua", "suonenjoki"}

# Käytössä oleva jako: "tuntuma" = Suomen radat alkuperäisen tuntuman mukaan (Ruotsi metreistä),
# "metrit" = kaikki STRETCH_M-metreistä. Tarkista kumpi vastaa dataa: python -m aitoto.trackbias
GROUPING = "tuntuma"
_FI_ALL = set(GROUPS_TUNTUMA_FI["pitkä"]) | set(GROUPS_TUNTUMA_FI["lyhyt"]) | {
    t for t in STRETCH_M if t in ("kaustinen", "ylivieska", "teivo", "turku", "lappeenranta",
                                  "tornio", "kouvola", "kuopio", "pori", "seinäjoki", "vaasa",
                                  "rovaniemi", "riihimäki", "loviisa", "härmä", "kokemäki",
                                  "mariehamn", "kaukonen", "kurtakko", "halsua", "suonenjoki")}


def _groups(mode):
    if mode == "metrit":
        return GROUPS_METRIT
    return {g: sorted(set(GROUPS_TUNTUMA_FI[g]) | {t for t in GROUPS_METRIT[g] if t not in _FI_ALL})
            for g in ("pitkä", "lyhyt")}


GROUPS = _groups(GROUPING)

# Radan pituus, jos muu kuin 1000 m
TRACK_LEN_M = {"kaukonen": 800, "kurtakko": 800, "halsua": 800, "suonenjoki": 800,
               "arvika": 800, "hoting": 800, "karlshamn": 800, "oviken": 800, "åmål": 800,
               "tingsryd": 1609}

# Vaihtoehtoiset nimet, joilla Veikkaus voi radan näyttää
ALIASES = {
    "killeri": "jyväskylä",
    "jokimaa": "lahti",
    "äimärautio": "oulu",
    "powerpark": "power park",
    "kalpalinna": "forssa",
    "helsinki": "vermo",
    "elitloppet": "solvalla",
    "maarianhamina": "mariehamn",     # Elitloppet-viikonloppu ajetaan Solvallassa
    "hotingtravet": "hoting",
}

DEFAULT_GROUP = "keski"

# Säähaku (Ilmatieteen laitos) radan paikkakunnalta. Oletus: radan nimi.
# None = ei säätä (esim. jääravit järvellä).
WEATHER_PLACE = {
    "vermo": "Espoo",
    "power park": "Kauhava",
    "härmä": "Kauhava",
    "teivo": ["Ylöjärvi", "Tampere", "Pirkkala"],
    "kaukonen": "Kittilä",
    "mariehamn": ["Maarianhamina", "Jomala", "Lemland"],
    "kaustinen": ["Kaustinen", "Kokkola", "Kruunupyy", "Veteli"],
    "rovaniemi": ["Rovaniemi", "Tervola", "Ranua"],
    "seinäjoki": ["Seinäjoki", "Ilmajoki", "Kauhava"],
    "toto75": None,
    "jämsä": ["Jämsä", "Jyväskylä"],
    "kausala": ["Iitti", "Kouvola", "Lahti"],
    "kouvola": ["Kouvola", "Kotka", "Lahti"],
    "pori": ["Pori", "Rauma"],
    "jääravit": None,
    "cityravit": "Lappeenranta",   # 2025 Lappeenrannan linnoitus
}
# Lista = varapaikkakunnat järjestyksessä, jos ensimmäiselle ei löydy havaintoja.

# Ravipäivien nimet, jotka eivät ole ratoja
EVENT_NAMES = {"kunkkarit", "toto75", "cityravit", "jääravit", "magic monday", "superlauantai"}
# Tilapäiset radat (jää, kaupunki): oma ryhmä "erikois", ei loppusuoraluokitusta
SPECIAL_TRACKS = {"cityravit", "jääravit", "toto75", "kunkkarit"}

# Jos tapahtumapäivän rata päätellään väärin, korjaa tässä:
# (Veikkauksen päivän nimi, vuosi) -> oikea rata
MEETING_OVERRIDES = {
    ("Kunkkarit", 2022): "Forssa",      # Pilvenmäki
    ("Kunkkarit", 2023): "Kouvola",     # Yle 26.7.2023
    ("Kunkkarit", 2024): "Jyväskylä",   # Killeri, 100-vuotiskuninkuusravit
    ("Kunkkarit", 2025): "Oulu",        # Äimärautio
    ("Kunkkarit", 2026): "Teivo",       # Pirkanmaa – tarkista
}


_CC = re.compile(r"\s*\([a-z]{2,3}\)\s*$")


def _norm(name: str) -> str:
    """Pienet kirjaimet, ilman perään liitettyä maatunnusta: 'Vincennes (FR)' -> 'vincennes'."""
    n = unicodedata.normalize("NFC", (name or "").strip().lower())
    n = _CC.sub("", n).replace("-", " ")      # 'Cagnes-Sur-Mer' = 'Cagnes sur Mer'
    return re.sub(r"\s+", " ", n).strip()


def canonical(name: str) -> str:
    n = _norm(name)
    for alias, canon in ALIASES.items():
        if alias in n:
            return canon
    for group in GROUPS.values():
        for t in group:
            if t in n:
                return t
    for t in STRETCH_M:
        if t in n:
            return t
    return n


def track_group(name: str, mode=None) -> str:
    c = canonical(name)
    if c in SPECIAL_TRACKS:
        return "erikois"
    for g, tracks in (GROUPS if mode is None else _groups(mode)).items():
        if c in tracks:
            return g
    return DEFAULT_GROUP


def open_stretch(name: str) -> bool:
    return canonical(name) in OPEN_STRETCH
