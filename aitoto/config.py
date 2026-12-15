"""Asetukset ja Veikkauksen JSON-kenttien nimet.

Veikkaus ei dokumentoi kenttiä, joten jokaiselle tiedolle on lista
ehdokasnimiä. Ensimmäisen haun jälkeen aja:

    python -m aitoto.build inspect

ja korjaa tähän listaan oikeat nimet, jos jokin sarake jää tyhjäksi.
"""

BASE_URL = "https://www.veikkaus.fi/api/toto-info/v1"
HEADERS = {
    "X-ESA-API-Key": "ROBOT",          # Veikkauksen vaatima otsake ohjelmille
    "Accept": "application/json",
    "Content-Type": "application/json",
}
MIN_INTERVAL_S = 1.0                    # tauko pyyntöjen välillä (kohteliaisuus)
DB_PATH = "aitoto.sqlite"
REFRESH_DAYS = 2                        # näin monta viimeisintä päivää haetaan aina uudelleen
LAYOFF_DAYS = 60                        # tauko = yli näin monta päivää edellisestä startista

# Tilastojen aikaikkunat mallissa (päivinä ennen lähtöä). None = koko historia.
HORSE_WINDOW_DAYS = 912                 # hevoskohtaiset tasot: 2,5 vuotta
PERSON_WINDOW_DAYS = 1278               # valmentajat ja kuskit: 3,5 vuotta
# Lähtöratojen ja muiden yleisten tekijöiden vaikutus = mallin kertoimet, koko opetusdata.
COUNTRIES = ["FI"]                      # kerättävät maat, esim. ["FI", "SE", "FR"]
LIVE_COUNTRIES = ["FI", "SE"]               # maat, joille live tekee ennusteet ja pelit
KAK_COUNTRIES = ["FI", "SE"]                # maat, joiden kaksaripoolit ja -kertoimet haetaan
# Ravipäivät, jotka ohitetaan (nimen alku, pienillä): Ruotsin "Xpress" on V86-yhdistelmäkortti,
# jonka lähdöt ovat jo mukana kahden oikean radan korteissa -> ei tuplata.
SKIP_CARD_PREFIXES = ["xpress"]

# Livetestin pelisääntö (lukitaan ennen livetestiä, älä muuta kesken seurannan)
LIVE_EDGE = 0.15        # vaadittu odotusarvo: pelaa jos p_malli × kerroin ≥ 1,15
LIVE_MIN_P = 0.03       # vähintään 3 % voittomahdollisuus
LIVE_MAX_ODDS = 30.0    # ei yli 30 kertoimia
KAK_EDGE = 0.15         # kaksari: vaadittu odotusarvo yhdistelmälle (lukitaan etukäteen)
KAK_MAX_ODDS = 400.0    # kaksari: ei yli tämän yhdistelmäkertoimen
# Maakohtaiset kaksarisäännöt: vain näissä maissa kaksaria pelataan (muut näytetään ja kirjataan
# seurantaan ilman pelimerkintää). tapa: "A" = 2 parasta, "B" = 3 parasta ristiin, "AB" = molemmat.
# max_edge (valinnainen): EV:n yläraja, esim. Suomeen {"edge": 0.15, "max_edge": 0.50, "tapa": "B"}
KAK_RULES = {"SE": {"edge": 0.30, "tapa": "B"}}
KAK_MAX_MIN_BEFORE = 10   # kaksarin pelimerkintä vain, kun lähtöön on enintään näin monta min
                          # (aiemmin kertoimet ja pieni pooli heiluvat; 0 = ei rajaa)
KAK_STAKE = 1.0         # kaksarin tasapanos per pari € (live ja simulaatio); 0 = Kellyn mukaan
EXCLUDE_WORST_TRAINERS = 20     # ei pelejä näiden heikoimpien valmentajien hevosille (0 = pois)
WORST_TRAINER_MIN_STARTS = 100  # heikoimmiksi lasketaan vain valmentajat, joilla väh. näin monta starttia
# Kerroinliike (python -m aitoto.snap)
SNAP_EVERY_MIN = 5          # tiheän seurannan hakuväli (min)
SNAP_AHEAD_MIN = 20         # seurataan lähtöjä, jotka alkavat tämän ajan sisällä (min)
DRIFT_LOOKBACK_MIN = 15     # liike = kerroin nyt vs. näin monta minuuttia sitten
DRIFT_PRIOR = 0.25          # alkupaino: 10 % kertoimen lasku -> p noin +2,5 %
DRIFT_PRIOR_SD = 0.25       # alkupainon epävarmuus (pienempi = data muuttaa hitaammin)
DRIFT_MAX_ADJ = 0.10        # liike muuttaa todennäköisyyttä enintään ±10 %

# Pelikassa: simulaatio (python -m aitoto.sim) ja liven panosehdotus käyttävät samoja sääntöjä
SIM_BANK = 100.0          # alkukassa ja uuden alun talletus €
SIM_KELLY = 0.25          # Kelly-osuus: 1 = täysi, 0.25 = neljännes
SIM_MAX_STAKE = 50.0      # enimmäispanos per peli €
SIM_DAY_MAX = 0.20        # päivän panokset yhteensä enintään 20 % kassasta päivän alussa
SIM_RESTART_BELOW = 1.0   # kassa alle tämän € -> aloitetaan alusta (uusi SIM_BANK-talletus)
SIM_MAX_ODDS_DROP = 0.02  # oma panos saa laskea voittajakerrointa enintään 2 % (poolin koon mukaan)
WIN_PAYOUT = 0.85         # voittajapelin palautusosuus kerroinvaikutuksen laskuun
WIN_POOL_DIVISOR = 100    # Veikkauksen poolisummat sentteinä -> €
SIM_WITHDRAW_AT = 0.0     # kassa ≥ tämä € -> osa talteen (0 = ei nostoja)
SIM_WITHDRAW_FRAC = 0.5   # talteen siirrettävä osuus
SIM_MIN_STAKE = 0.0       # pienempiä panoksia ei pelata (Veikkauksen minimipanos, jos haluat)
OMA_KASSA_ALKU = 100.0    # omien (oikeasti pelattujen) pelien aloituskassa käyttöliittymässä €

# Pelibotti (python -m aitoto.bot, aja_botti.bat)
BOT_MODE = "testi"          # "testi" = Veikkaus tarkastaa pelin, mutta sitä ei pelata; "oikea" = pelaa
BOT_KAK_MODE = "testi"      # kaksari: "pois", "testi" (tarkastus, ei pelata) tai "oikea"
BOT_COUNTRIES = ["FI", "SE"]
BOT_MAX_STAKE = 10.0        # enimmäispanos per peli €
BOT_DAY_MAX = 30.0          # botin oikeat panokset päivässä enintään €
BOT_MIN_STAKE = 1.0         # pienempää panosta ei pelata
BOT_MAX_EV = 1.0            # EV yli tämän (1.0 = +100 %) -> epäilyttävä data, ei peliä
BOT_LEAD_S = 150            # pelataan, kun lähtöön on enintään näin monta sekuntia…
BOT_CUTOFF_S = 40           # …mutta vähintään näin monta (pelin hyväksyntä ehtii)
BOT_NTFY_TOPIC = ""         # ntfy.sh-kanava puhelinilmoituksiin, tyhjä = ei ilmoituksia
LIVE_FEATURE_SET = "ydin"   # "ydin" = vain toistuneet tekijät, "kaikki" = kaikki tekijät

# Ehdokasnimet kullekin kentälle (ensimmäinen löytyvä voittaa)
F = {
    # ravipäivä (card)
    "card_id": ["cardId", "id"],
    "track": ["trackName", "track", "trackAbbreviation", "name"],
    "country": ["country", "countryCode"],
    "track_abbr": ["trackAbbreviation"],      # sama kuin prevStarts.trackCode
    "date": ["meetDate", "date", "raceDate"],
    "card_race_type": ["raceType"],          # TROT = ravit
    # lähtö (race)
    "race_id": ["raceId", "id"],
    "race_no": ["number", "raceNumber"],
    "distance": ["distance"],
    "start_type": ["startType"],            # auto / volttilähtö
    "breed": ["breed"],                     # lämminverinen / suomenhevonen
    # Keliä ei ole Veikkauksen datassa -> arvioidaan km-ajoista (build.keli_index)
    "track_condition": ["trackCondition", "trackState", "trackStatus"],
    "race_result": ["toteResultString", "result", "resultString"],
    "race_status": ["raceStatus"],
    "series": ["seriesSpecification"],
    "monte": ["monte"],
    "race_rider": ["raceRider"],
    "track_profile": ["trackProfile"],
    # hevonen (runner)
    "runner_no": ["startNumber", "number", "runnerNumber"],
    "horse": ["horseName", "name"],
    "horse_id": ["horseId", "horseNumber", "registrationNumber", "horseRegNumber"],
    "driver": ["driverName", "driver"],
    "trainer": ["coachName", "trainerName", "trainer", "coach"],
    "start_track": ["startTrack", "track", "postPosition"],
    "runner_distance": ["distance", "handicapDistance", "startDistance"],
    "front_shoes": ["frontShoes"],
    "rear_shoes": ["rearShoes"],
    "cart": ["specialCart", "cart", "sulky"],
    "scratched": ["scratched", "withdrawn"],
    "birth_date": ["birthDate"],
    "horse_age": ["horseAge"],
    "gender": ["gender"],
    "front_changed": ["frontShoesChanged"],
    "rear_changed": ["rearShoesChanged"],
    "position": ["finishPosition", "position", "placement", "finishOrder"],
    # poolit ja kertoimet
    "pool_id": ["poolId", "id"],
    "pool_type": ["poolType", "type", "poolName"],
    "odds_runner": ["runnerNumber", "number", "startNumber"],
    "odds_value": ["probable", "odds", "finalOdds", "winOdds"],
}

# Voittajapelin tunnisteet poolityypissä
WIN_POOL_TYPES = {"VOI", "VOITTAJA", "WIN"}

# Kertoimet tulevat usein sadasosina (1250 = 12,50). "auto" päättelee itse.
ODDS_DIVISOR = "auto"

# Arvot, jotka tarkoittavat "ilman kenkiä" / "jenkkikärryt"
BAREFOOT_VALUES = {False, 0, "0", "N", "NO", "NO_SHOES", "FALSE", "EI", "BAREFOOT"}
AMERICAN_CART_VALUES = {True, 1, "1", "Y", "YES", "TRUE", "K", "KYLLÄ", "AMERICAN", "JENKKI"}


# Omat asetukset: tiedosto AiToto-kansiossa nimeltä omat_asetukset.py (ei tule zipin mukana,
# joten päivitykset eivät kirjoita sen yli). Esim:
#     LIVE_EDGE = 0.10
#     SIM_MAX_STAKE = 20.0
try:
    import importlib.util as _ilu
    import os as _os
    _p = _os.path.join(_os.getcwd(), "omat_asetukset.py")
    if _os.path.exists(_p):
        _spec = _ilu.spec_from_file_location("omat_asetukset", _p)
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        for _k, _v in vars(_mod).items():
            if _k.isupper():
                globals()[_k] = _v
except Exception as _e:  # virhe omissa asetuksissa ei kaada ohjelmaa
    print(f"HUOM: omat_asetukset.py jäi käyttämättä: {_e}")
