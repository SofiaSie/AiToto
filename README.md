# AiToto – ravien analyysi ja livetesti

Veikkauksen toto-datan keräys, tekijäanalyysit, voittotodennäköisyysmalli, backtestit,
kassasimulaatio ja päivittäinen livetesti (Suomi ja Ruotsi).

Kaikki komennot ajetaan AiToto-kansiossa muodossa `python -m aitoto.<moduuli> ...`.
Jokainen komento näyttää omat valintansa: `python -m aitoto.<moduuli> -h`.

---

## Sisällys

0. [Asennus ja päivittäminen](#0-asennus-ja-päivittäminen)
0b. [Käyttöliittymä – app.py](#0b-käyttöliittymä)
0c. [Pelibotti – bot](#0c-pelibotti)
1. [Datan keruu – collect, countries, weather](#1-datan-keruu)
2. [Analyysitaulu – build, entities](#2-analyysitaulu-build)
3. [Asetukset – config.py ja omat_asetukset.py](#3-asetukset)
4. [Malli ja backtest – model, doubles](#4-malli-ja-backtest)
5. [Kassasimulaatio – sim](#5-kassasimulaatio-sim)
6. [Livetesti – live](#6-livetesti-live)
7. [Kerroinliike – snap, form drift](#7-kerroinliike-snap)
8. [Ajastus – ajastus.ps1](#8-ajastus)
9. [Tekijäanalyysit – analyze, trainers, horses, travel, trackbias, gallop, sick, form fields](#9-tekijäanalyysit)
10. [Syntyvät tiedostot](#10-syntyvät-tiedostot)
11. [Vianetsintä](#11-vianetsintä)

---

## 0. Asennus ja päivittäminen

```
pip install -r requirements.txt          # requests, pandas, numpy, scipy, streamlit
pip install matplotlib                   # valinnainen: simulaation kuvat
```

**Päivitys:** AiToto-kansio on kytketty GitHub-repoon `SofiaSie/AiToto`. Hae uusin versio:

```
git pull
pip install -r requirements.txt          # vain jos riippuvuuksia on tullut lisää
```

Repossa ei ole tietokantaa (`aitoto.sqlite`), `live`-kansiota, ajojen csv-/json-tuloksia
eikä `omat_asetukset.py`:tä, joten `git pull` ei koske niihin.

Tarkistus, että uusi versio on käytössä: `python -m aitoto.live -h` näyttää valinnan `--next`.

---

## 0b. Käyttöliittymä

```
aja_ui.bat                               # tai: python -m streamlit run app.py
```

Avautuu selaimeen (http://localhost:8501). Käynnistä AiToto-kansiosta, jotta tietokanta löytyy.
Näkymät (vasen palkki, samassa palkissa maat ja päivä):

| Näkymä | Mitä tekee | Vastaa komentoa |
|---|---|---|
| Seuraava lähtö | Hakee 1–5 seuraavan lähdön tuoreet kertoimet, näyttää hevoset, pelimerkinnän, panoksen ja kaksariparit. **Pelasin**-nappi kirjaa oikeasti pelatun pelin. | `live today --next N` |
| Päivän ohjelma | Päivän täysi ajo (haku, build, malli) ja kaikki lähdöt. Ilman ajoa näyttää päivän viimeisimmän tallennetun ennusteen. | `live today` |
| Omat pelit | Pelasin-napilla kirjatut pelit tuloksineen ja oma kassa. **Hae tulokset** hakee tulokset Veikkaukselta. | `omat` |
| Kassa ja raportti | Paperikassa (kaikki mallin pelimerkinnät Kelly-panoksilla) ja sen kehitys, oma kassa, livetestin raportti. | `live results` / `live report` |
| Asetukset | Pelisäännöt, Kelly, panosrajat, kaksarisäännöt maittain, oman kassan alku. Tallentuu `omat_asetukset.py`:n loppuun omaan lohkoonsa. | `omat_asetukset.py` |

- Jokainen haku kirjataan livetestiin samoin kuin komentorivillä (`live/pelit.csv`,
  `live/kaksari.csv`). Pelasin-kirjaukset menevät erikseen tiedostoon `live/omat_pelit.csv`.
- **Paperikassa** = mallin kaikki pelimerkinnät. **Oma kassa** = vain se, mitä oikeasti pelasit,
  lopullisilla kertoimilla. Poisjääneen hevosen panos palautetaan.
- Kerroinseurannan tila näkyy vasemmassa palkissa (`aja_seuranta.bat` / ajastettu tehtävä).
- Jos lähdön hevosista osalta puuttuu kerroin, lähtö näytetään punaisella varoituksella eikä siitä
  tehdä pelimerkintää (markkinaosuudet ja EV:t olisivat vääriä).

---

## 0c. Pelibotti

Pelaa mallin voittajapelit automaattisesti 40–150 s ennen lähtöä Veikkauksen virallisen
robottirajapinnan kautta ([veikkaus/sport-games-robot](https://github.com/veikkaus/sport-games-robot):
toto-pelien ohjelmallinen pelaaminen omalla pelitilillä on lisenssin mukaan sallittu).

**Käyttöönotto**

1. Tunnukset ympäristömuuttujiin (kerran; avaa sen jälkeen uusi PowerShell-ikkuna):
   ```
   setx VEIKKAUS_TUNNUS "tunnuksesi"
   setx VEIKKAUS_SALASANA "salasanasi"
   ```
2. Testaa kirjautuminen: `python -m aitoto.bot --kirjaudu` (näyttää saldon).
3. Käynnistä ravipäivänä: `.\aja_botti.bat` (pidä ikkuna auki). Botti tekee päivän ajon,
   nukkuu lähtöjen välit ja herää ennen jokaista lähtöä.

**Tilat** (Asetukset-sivu tai `BOT_MODE`): `testi` lähettää peliehdotuksen ja antaa
Veikkauksen tarkastaa sen, mutta ei vahvista peliä – rahaa ei liiku. Vaihda `oikea`, kun
testi on toiminut muutaman päivän.

**Turvarajat** – peliä ei tehdä, jos:
- jollakin lähdön hevosella ei ole kerrointa
- EV > `BOT_MAX_EV` (oletus +100 %, epäilyttävä data)
- kerroin on pudonnut raja-kertoimen alle
- panos < `BOT_MIN_STAKE` tai päivän `BOT_DAY_MAX` täynnä (panos enintään `BOT_MAX_STAKE`)
- pelitilin saldo ei riitä
- tiedosto `live\BOTTI_SEIS` on olemassa (hätäpysäytys, myös käyttöliittymän napista)

**Kaksari** (`BOT_KAK_MODE`, oletus `testi`): samassa ikkunassa botti tekee KAK_RULES-säännöillä
merkityistä pareista yhden ehdotuksen (panos `KAK_STAKE` per pari) ja tarkastuttaa sen
Veikkauksella pelaamatta. Vain oikeilla parikertoimilla, ei arvioiduilla. `pois` ohittaa kaksarin.

Jokainen lähtö käsitellään kerran. Panos on mallin Kelly-panos (paperikassasta) rajoilla
leikattuna. Pelatut pelit kirjautuvat myös Omat pelit -näkymään (muistiinpano "botti").

| Tiedosto | Sisältö |
|---|---|
| `live/botti.csv` | jokainen päätös: testattu / pelattu / ohitettu (syy) / virhe |
| `live/omat_pelit.csv` | oikeasti pelatut, tilitys tuloksista |

Puhelinilmoitukset: asenna ntfy-sovellus, tilaa keksimäsi kanava (esim. `aitoto-x7k2q`) ja
kirjoita sama nimi asetukseen `BOT_NTFY_TOPIC`. Kanavan nimi toimii salasanana – valitse
vaikeasti arvattava.

---

## 1. Datan keruu

### `python -m aitoto.collect ALKU LOPPU`

Hakee Veikkauksen toto-info-rajapinnasta (`https://www.veikkaus.fi/api/toto-info/v1`)
ravipäivät, lähdöt, hevoset, poolit ja kertoimet ja tallentaa ne välimuistiin
(`aitoto.sqlite`, taulu `raw`). Keskeytetyn haun voi ajaa uudelleen: jo haettu tulee
välimuistista. Kaksi viimeisintä päivää (`REFRESH_DAYS`) haetaan aina uudelleen.

| valinta | oletus | merkitys |
|---|---|---|
| `ALKU LOPPU` | – | päivämäärät `YYYY-MM-DD` |
| `--maat FI,SE,FR` | `COUNTRIES` | haettavat maat pilkulla erotettuna |
| `--viive S` | `MIN_INTERVAL_S` (1 s) | tauko pyyntöjen välillä; 0.5 nopeuttaa |
| `--force` | – | hae uudelleen, vaikka välimuistissa |
| `--db` | `aitoto.sqlite` | tietokanta |

Esimerkit:
```
python -m aitoto.collect 2022-01-01 2026-10-31
python -m aitoto.collect 2024-01-01 2024-12-31 --maat SE --viive 0.5
```
- Ruotsin "Xpress"-kortit (V86-yhdistelmä) ohitetaan (`SKIP_CARD_PREFIXES`).
- Kaksarin parikertoimet haetaan maille `KAK_COUNTRIES`.
- Hevosten aiempien starttien lista (prevStarts, km-ajat, laukat, hylkäykset) tulee
  vain ennen lähtöä haetuille riveille → kertyy livestä.

### `python -m aitoto.countries`

Ravipäivät maittain ja vuosittain Veikkauksen listoilla ja kuinka monta on haettu.

| valinta | merkitys |
|---|---|
| `--kuukaudet SE` | kuukausittain: listalla / haettu / analyysitaulussa (puuttuvien kuukausien etsintään) |

### `python -m aitoto.weather`

Hakee Ilmatieteen laitokselta sademäärän ja lämpötilan Suomen ravipäiville. Aja
`build` ennen ja jälkeen. Paikkakunnat: `tracks.WEATHER_PLACE`. Valinnat: `--db`.

---

## 2. Analyysitaulu (build)

### `python -m aitoto.build`

Rakentaa välimuistista analyysitaulun `starts` (yksi rivi per hevonen per lähtö),
`prev_starts`-taulun ja tunnistustaulut sekä tiedoston `starts.csv`. Aja aina keräyksen
jälkeen. Tuloste kertoo mm.:
- lähtöjä tuloksella, keli- ja sääosuudet (Suomi), kengättömyys kuukausittain
- voittajapoolin mediaanikoko maittain (tarkista suuruusluokka)
- keskikastiin luokitellut radat maittain
- tapahtumakortit, jotka pudotettiin tuplina (Magic Monday, Superlauantai, Toto75)
- tapahtumapäivät (Kunkkarit) ja niille päätelty rata; puuttuvat → `tracks.MEETING_OVERRIDES`

Alikomennot:

| komento | merkitys |
|---|---|
| `python -m aitoto.build inspect` | esimerkkikentät välimuistin vastauksista |
| `python -m aitoto.build values SE` | maan kenttien arvot ja täyttöasteet |
| `python -m aitoto.build runnerkeys` | hevosrivien kentät ratkenneissa lähdöissä |

Live tekee kevyen buildin itse (vain live-maat), joten sitä ei tarvitse ajaa ennen liveä.

### `python -m aitoto.entities`

Hevosten, valmentajien, kuskien ja isien tunnistus (taulut `horses`, `trainers`,
`drivers`, `person_aliases`, `sires`).

| valinta | oletus | merkitys |
|---|---|---|
| `--horse "Nimi"` | – | hevosen tiedot, suku ja nimimuodot |
| `--min-n N` | 200 | isälistan vähimmäisstartit |

---

## 3. Asetukset

Kaikki asetukset ovat tiedostossa `aitoto/config.py`. **Omat muutokset** kannattaa kirjoittaa
AiToto-kansioon tiedostoon `omat_asetukset.py` (vain muutetut rivit), esim.:
```python
LIVE_EDGE = 0.15
SIM_MAX_STAKE = 20.0
```
Se ei tule zipin mukana, joten päivitys ei kirjoita sen yli.

| asetus | oletus | merkitys |
|---|---|---|
| `COUNTRIES` | `["FI"]` | collect-oletusmaat |
| `LIVE_COUNTRIES` | `["FI", "SE"]` | maat, joille live tekee ennusteet |
| `KAK_COUNTRIES` | `["FI", "SE"]` | maat, joiden kaksaripoolit haetaan |
| `SKIP_CARD_PREFIXES` | `["xpress"]` | ohitettavat ravipäivät (nimen alku) |
| `REFRESH_DAYS` | 2 | näin monta viimeisintä päivää haetaan aina uudelleen |
| `LAYOFF_DAYS` | 60 | tauko = yli näin monta päivää |
| `HORSE_WINDOW_DAYS` | 912 | hevosen tasojen aikaikkuna (2,5 v) |
| `PERSON_WINDOW_DAYS` | 1278 | valmentajien ja kuskien aikaikkuna (3,5 v) |
| `LIVE_EDGE` | 0.15 | pelaa, jos p_malli × kerroin ≥ 1 + edge |
| `LIVE_MIN_P` | 0.03 | vähimmäisvoittotodennäköisyys |
| `LIVE_MAX_ODDS` | 30 | suurin pelattava kerroin |
| `KAK_EDGE`, `KAK_MAX_ODDS` | 0.15, 400 | kaksarin oletus-EV-raja ja suurin kerroin |
| `KAK_RULES` | `{"SE": {"edge": 0.30, "tapa": "B"}}` | maat, joissa kaksaria pelataan: EV-raja `edge`, valinnainen yläraja `max_edge` ja tapa (A, B tai AB); muut maat vain seurantaan |
| `KAK_MAX_MIN_BEFORE` | 10 | kaksarin pelimerkintä vain, kun lähtöön on enintään näin monta min (sääntökohtaisesti `max_min_before`) |
| `KAK_STAKE` | 1.0 | kaksarin tasapanos per pari € (live ja sim); 0 = Kelly |
| `EXCLUDE_WORST_TRAINERS` | 20 | heikoimpien valmentajien hevosia ei pelata (0 = pois) |
| `WORST_TRAINER_MIN_STARTS` | 100 | heikoimmiksi lasketaan vain tätä useamman startin valmentajat |
| `LIVE_FEATURE_SET` | `"ydin"` | mallin tekijät: `ydin` (maakohtainen `ydin_XX.json`) tai `kaikki` |
| `SIM_BANK` | 100 | alkukassa ja uuden alun talletus (sim ja live) |
| `SIM_KELLY` | 0.25 | Kelly-osuus |
| `SIM_MAX_STAKE` | 50 | enimmäispanos per peli € |
| `SIM_DAY_MAX` | 0.20 | päivän panokset enintään tämä osuus kassasta |
| `SIM_RESTART_BELOW` | 1.0 | kassa alle tämän → uusi alku |
| `SIM_MAX_ODDS_DROP` | 0.02 | oma panos saa laskea kerrointa enintään 2 % |
| `WIN_PAYOUT` | 0.85 | voittajapelin palautusosuus kerroinvaikutuksen laskuun |
| `WIN_POOL_DIVISOR` | 100 | Veikkauksen summat sentteinä → € |
| `SNAP_EVERY_MIN` | 5 | kerroinseurannan hakuväli |
| `SNAP_AHEAD_MIN` | 20 | seurataan lähtöjä, jotka alkavat tämän ajan sisällä |
| `DRIFT_LOOKBACK_MIN` | 15 | kerroinliike: nyt vs. näin monta min sitten |
| `DRIFT_PRIOR`, `DRIFT_PRIOR_SD` | 0.25, 0.25 | liikkeen alkupaino ja sen epävarmuus |
| `DRIFT_MAX_ADJ` | 0.10 | liike muuttaa todennäköisyyttä enintään ±10 % |

**Ratatiedot** ovat tiedostossa `aitoto/tracks.py`:
- `GROUPING` – `"tuntuma"` (oma jako Suomeen) tai `"metrit"` (loppusuoran pituudesta)
- `GROUPS_TUNTUMA_FI` – keulapainotteiset (`lyhyt`) ja kirittäjien (`pitkä`) radat
- `STRETCH_M`, `TRACK_LEN_M` – loppusuoran ja radan pituudet
- `OPEN_STRETCH` – Killeri, Åby, Skellefteå
- `TIGHT_CURVES` – jyrkkien kaarteiden radat (laukka-analyysi)
- `ALIASES`, `MEETING_OVERRIDES`, `EVENT_NAMES`, `WEATHER_PLACE`

---

## 4. Malli ja backtest

Malli on ehdollinen logit (Benter): markkinan todennäköisyys + tekijät, lähdön sisällä
normalisoitu. Opetus ennen jakopäivää, testi sen jälkeen.

### `python -m aitoto.model backtest`

| valinta | oletus | merkitys |
|---|---|---|
| `--maa` | FI | maa (FI, SE, FR); oma malli per maa |
| `--set` | kaikki | `kaikki` tekijät tai `ydin` (maan ydin_XX.json tai Suomen ydin) |
| `--split` | 2025-07-01 | opetus/testi-raja |
| `--edge` | 0.15 | päärivin EV-raja (kuukausierittely, pelilista) |
| `--edges` | 0.05 0.10 0.15 0.25 0.40 | testattavat EV-rajat |
| `--min-p` | 0.03 | vähimmäistodennäköisyys |
| `--max-odds` | 30 | suurin kerroin |
| `--l2` | 1.0 | regularisointi |

Tuloste: tekijöiden vaikutus ja z-arvot, ennustetarkkuus kertoimiin nähden, kalibrointi,
poissuljetut valmentajat, ROI eri edge-rajoilla, vertailu pelkkiin korjattuihin kertoimiin,
kuukausittain. Tiedostot `malli_pelit.csv`, `malli_tekijat.csv`.

### `python -m aitoto.model ydin`

Valitsee maalle ydintekijät: tekijä mukaan, jos samansuuntainen ja |z| ≥ raja kaikilla
valintajaoilla. Viimeinen jako jätetään sivuun rehelliseksi testiksi (uusi ydin vs.
kaikki vs. Suomen ydin).

| valinta | oletus | merkitys |
|---|---|---|
| `--maa` | FI | maa |
| `--splits` | 2025-07-01 2026-01-01 2026-05-01 | jakopäivät; viimeinen = sivuun jätetty testi |
| `--min-z` | 2.0 | raja |
| `--tallenna` | – | kirjoittaa `ydin_XX.json` (live ja `--set ydin` käyttävät) |

```
python -m aitoto.model ydin --maa SE --splits 2025-01-01 2025-07-01 2026-01-01 2026-05-01 --tallenna
```

### `python -m aitoto.doubles backtest` / `inspect`

Kaksari (lähdön 2 ensimmäistä, järjestys vapaa). Tapa A = kaksi parasta ylikerroinhevosta
(1 pari), tapa B = kolme parasta ristiin (3 paria). Pari pelataan, jos EV oikealla
kaksarikertoimella ≥ raja.

| valinta | oletus | merkitys |
|---|---|---|
| `--maa` | FI | maa (FI tai SE) |
| `--split` | 2025-07-01 | opetus/testi-raja |
| `--set` | ydin | mallin tekijät |
| `--edge` | `KAK_EDGE` | päärivin EV-raja |
| `--edges` | 0.0 0.15 0.30 0.50 | testattavat rajat |
| `--max-odds` | `KAK_MAX_ODDS` | suurin kerroin |
| `--max-edge` | – | EV:n yläraja (liian hyvältä näyttävät parit pois), esim. 0.5 |
| `--kaikki` | – | mukaan myös lähdöt, joilla vain arvioitu kerroin |

`inspect` hakee yhden kaksaripoolin kertoimet ja näyttää rakenteen.

**Kaikki tekijät** (`--set kaikki`) sisältävät myös Ranskan tutkimuksista poimitut:
`shoes_back` (kengät takaisin kengättömyyden jälkeen), `pair_occasional` / `pair_regular`
(valmentaja–kuski-parin yhteiset startit < 5 / 20+) ja `driver_is_trainer`. Tarkista ne
maittain: `python -m aitoto.model ydin --maa FR` (ja FI, SE).

---

## 5. Kassasimulaatio (sim)

### `python -m aitoto.sim`

Simuloi pelikassaa maittain. Malli opetetaan uudelleen jaksoittain vain aiemmalla datalla
(ei kurkistusta tulevaan). Neljä pelitapaa: voittaja / voittaja + kaksari × EV-rajat.
Panos = Kelly-osuus × kassa, rajattuna enimmäispanokseen, päiväkattoon ja poolin kokoon
(oma panos laskee kerrointa enintään `SIM_MAX_ODDS_DROP`, voitto maksetaan alentuneella
kertoimella). Jos kassa putoaa alle nollarajan, aloitetaan alusta uudella talletuksella.

| valinta | oletus | merkitys |
|---|---|---|
| `--maat` | FI,SE | maat |
| `--alku`, `--loppu` | 2024-01-01, 2026-10-31 | jakso |
| `--kassa` | `SIM_BANK` | alkukassa |
| `--kelly` | `SIM_KELLY` | yksi tai useampi Kelly-osuus, esim. `--kelly 1 0.25 0.1` |
| `--edges` | 0.10 0.15 | EV-rajat |
| `--max-panos` | `SIM_MAX_STAKE` | enimmäispanos € |
| `--paiva-max` | `SIM_DAY_MAX` | päivän panokset enintään osuus kassasta |
| `--nollaraja` | `SIM_RESTART_BELOW` | uusi alku, kun kassa alle tämän |
| `--refit` | QS | mallin päivitysväli: QS = neljännes, MS = kuukausi |
| `--min-opetus` | 365 | opetusdataa vähintään (pv) |
| `--min-panos` | `SIM_MIN_STAKE` | pienempiä panoksia ei pelata |
| `--nosto €` | `SIM_WITHDRAW_AT` (0 = ei) | kun kassa nousee tähän, osa siirretään talteen |
| `--nosto-osuus` | `SIM_WITHDRAW_FRAC` (0.5) | talteen siirrettävä osuus kassasta |
| `--nosto-tapa` | osuus | `osuus` = siirrä osuus kassasta; `ylijaama` = kassa pidetään rajassa, ylijäämä talteen |

Tuloste: loppukassa, talteen siirretty, nostojen määrä, talletukset, uudet alut, nettotulos, suurin pudotus €, pelit,
panokset, tulos voittaja/kaksari, ROI; kassa kuukauden lopussa. Tiedostot `sim_FI.csv`,
`sim_SE.csv` (kassa päivittäin) ja `sim_XX.png` (jos matplotlib).

---

## 6. Livetesti (live)

### `python -m aitoto.live today`

Hakee päivän ravit, päivittää analyysitaulun (vain live-maat), laskee mallin maittain ja
näyttää jokaisen lähdön hevoset: kerroin, markkinan ja mallin todennäköisyys, raja-kerroin
(pienin kerroin, jolla peli kannattaa), EV, `>> PELI` ja Kelly-panos, kerroinliike ja
tärkeimmät tekijät. Lisäksi kaksariehdotukset. Kirjaa alkamattomat lähdöt
`live/pelit.csv`:hen ja kaksarit `live/kaksari.csv`:hen.

| valinta | merkitys |
|---|---|
| `--maa FI` / `--maa FI,SE` | vain nämä maat (oletus `LIVE_COUNTRIES`) |
| `--date YYYY-MM-DD` | muu päivä kuin tänään |
| `--next` | nopea: vain seuraava alkamaton lähtö tuoreilla kertoimilla |
| `--next 3` | kolme seuraavaa lähtöä |

**`--next`** käyttää päivän välimuistia (`live/valimuisti_MAA_PÄIVÄ.pkl`, syntyy jokaisessa
täydessä ajossa) ja hakee vain kyseisten lähtöjen kertoimet, poolin koon ja kaksarikertoimet.
Ajo kestää sekunteja. Voit toistaa sen ennen lähtöä niin usein kuin haluat; kertoimia
haetaan enintään kerran minuutissa (Veikkauksen raja). Viimeisin kirjaus ennen lähtöä ratkaisee.

**Kassa ja panokset:** erillinen kassa kummallekin maalle, alku `SIM_BANK`. Kassa päivittyy
ratkenneista peleistä (kirjattu panos × lopullinen kerroin); tämän päivän tulokset tulevat
mukaan seuraavana päivänä. Panos = `SIM_KELLY` × Kelly × kassa, enintään `SIM_MAX_STAKE`,
poolin kokoon rajattu (`SIM_MAX_ODDS_DROP`), ja päivän panokset yhteensä enintään
`SIM_DAY_MAX` × kassa (jo kirjatut panokset vähennetään).

**Pelisäännöt:** 0–1 voittajapeliä per lähtö (paras EV), EV ≥ `LIVE_EDGE`, p ≥ `LIVE_MIN_P`,
kerroin ≤ `LIVE_MAX_ODDS`, ei `EXCLUDE_WORST_TRAINERS` heikoimman valmentajan hevosia.
Monté-lähdöt ja Ranska eivät ole livessä.

**Kaksari:** pelimerkintä (`>> PELI B 1 €`) vain `KAK_RULES`-maissa niiden omalla
EV-rajalla ja tavalla; muiden maiden kaksarit näytetään ja kirjataan ilman pelimerkintää.

### `python -m aitoto.live results`

Hakee kirjattujen päivien tulokset (puuttuvat päivät) ja näyttää raportin.

### `python -m aitoto.live report`

Raportti maittain: tulos eri EV-rajoilla, pelit kuukausittain ja päivittäin, ROI
pelikohtaisella ja lopullisella kertoimella, kassa Kelly-panoksilla, kaksarin tulos maittain.
Pelikohtaiset tulokset: `live/tulokset.csv`, kaksari `live/kaksari_tulokset.csv`.

---

## 7. Kerroinliike (snap)

### `python -m aitoto.snap`

Tallentaa pian alkavien lähtöjen kertoimet ja peliprosentit tauluun `odds_snap`
(ei buildia eikä mallia → nopea).

| valinta | oletus | merkitys |
|---|---|---|
| `--loop` | – | toistaa, kunnes päivän viimeinen lähtö on alkanut |
| `--joka MIN` | `SNAP_EVERY_MIN` | hakuväli (vähintään 1 min) |
| `--ennen MIN` | `SNAP_AHEAD_MIN` | haetaan lähdöt, jotka alkavat tämän ajan sisällä |

```
python -m aitoto.snap --loop --joka 3 --ennen 30
```

**Liikkeen vaikutus liveen:** liike = hevosen osuus voittajapoolin rahasta nyt vs.
`DRIFT_LOOKBACK_MIN` minuuttia sitten (lähdön sisällä normalisoitu; + = rahaa tullut).
Mallin todennäköisyys kerrotaan `exp(paino × liike)`, rajataan ±`DRIFT_MAX_ADJ` ja
normalisoidaan. Paino alkaa alkupainosta `DRIFT_PRIOR` ja siirtyy kohti datan arviota,
kun tuloksia kertyy (Bayes: painotettu epävarmuuksilla).

### `python -m aitoto.snap analyysi`

Liikkeen vaikutus tuloksiin: A/E ja ROI liikeryhmittäin sekä datan antama paino.

| valinta | oletus | merkitys |
|---|---|---|
| `--vertailu 10 15 30 60` | `DRIFT_LOOKBACK_MIN` 30 60 | vertailuajat taaksepäin (min) |

### `python -m aitoto.form drift`

Päivän ensimmäinen vs. viimeisin tallennettu kerroin ennen lähtöä (A/E ja ROI).
`--min-span MIN` (oletus 30): vähimmäisväli tallennusten välillä.

---

## 8. Ajastus

```
powershell -ExecutionPolicy Bypass -File ajastus.ps1
```
Rekisteröi Windowsin ajastetut tehtävät (aja uudelleen, kun tehtäviä tulee lisää):

| tehtävä | aika | tiedosto | loki |
|---|---|---|---|
| AiToto ennusteet | klo 11–22.30, 30 min välein | `aja_ennuste.bat` (`live today`) | `live/ajo.log` |
| AiToto kerroinseuranta | klo 10.55, pyörii päivän viimeiseen lähtöön | `aja_seuranta.bat` (`snap --loop`) | `live/seuranta.log` |
| AiToto tulokset | joka aamu 8.30 | `aja_tulokset.bat` (`live results`) | `live/tulokset.log` |

Kone pitää olla päällä ajoaikoina. Poisto: `schtasks /Delete /TN "AiToto ennusteet" /F`.
Älä muuta pelisääntöjä (`LIVE_EDGE` ym.) kesken seurannan. Vältä raskaita ajoja
(täysi build, collect) ajastettujen ajojen aikana.

---

## 9. Tekijäanalyysit

Mittari on yleensä **A/E** = toteutuneet voitot / kertoimien mukaan odotetut voitot
(1 = kertoimet oikein, > 1 = aliarvostettu) ja ROI 1 € panoksella.

### `python -m aitoto.analyze factor|combo|entity|scan [sarakkeet]`

| komento | merkitys |
|---|---|
| `factor COL` | yksi tekijä, esim. `factor track_group` |
| `combo COL1 COL2` | yhdistelmä, esim. `combo track_group start_track` |
| `entity horse|driver|trainer COL` | kenelle tekijä merkitsee, esim. `entity horse start_track` |
| `scan` | kaikki tekijät, opetus vs. testi |

Valinnat: `--where "pandas-ehto"`, `--min-n` (100), `--split` (2025-07-01), `--top` (25),
`--vs-odds` (vertaa saman kerroinluokan hevosiin).

### `python -m aitoto.trainers list|layoff|change|backtest|trainer`

| komento | merkitys |
|---|---|
| `list` | parhaat ja heikoimmat valmentajat (A/E) |
| `layoff` | kuka saa hevosen kuntoon tauon jälkeen |
| `change` | valmentajavaihdokset huonolta hyvälle jne. |
| `backtest` | säännöt opetusjaksolta, ROI testijaksolla |
| `trainer --name "Matias Salo"` | yhden valmentajan luvut |

Valinnat: `--maa`, `--min-n` (100), `--min-layoff` (15), `--min-change` (5), `--prior` (3),
`--layoff-prior` (5), `--top` (20), `--split`, `--min-ae` (1.10), `--max-ae-bad` (0.80),
`--skip-change` (2), `--ready-ae` (0.95), `--no-layoff`, `--trainer`, `--min-odds` (2),
`--max-odds` (15).

### `python -m aitoto.horses backtest|horse`

Hevoskohtainen olosuhdearvio (kengät, kärryt, sää) top 3 -sijoista.
`horse --name "Nimi"` näyttää yhden hevosen. Valinnat: `--split` (2025-07-01), `--k` (2),
`--min-starts` (3), `--under` (0.75), `--over` (1.25), `--min-n` (100), `--min-ae` (1.10),
`--min-odds` (2), `--max-odds` (15).

### `python -m aitoto.travel`

Matka valmentajan kotiradalta (yleisin rata) kilpailuradalle, A/E etäisyysluokittain.
Valinnat: `--maa` (FI), `--valmentaja "Nimi"` (näytä päätelty kotirata),
`--min-osuus` (0.25). Koordinaatit: `travel.COORDS`.

### `python -m aitoto.trackbias`

Ulko- ja takaratojen etu/haitta radoittain sekä jakojen `tuntuma` ja `metrit` vertailu.
Valinnat: `--maa` (FI), `--min-lahtoja` (300). Tiedosto `ratavinouma_XX.csv`.

### `python -m aitoto.gallop`

Jyrkät kaarteet (`TIGHT_CURVES`) ja laukat: laukka-% radoittain, laukkaherkät hevoset,
hevoskohtainen kaarreongelma ja markkinan hinnoittelu. Laukka = x tai hpl/hll
(hml/hlo eivät). Valinnat: `--maa` (FI), `--min-startteja` (500).
Laukkatieto tulee prevStarts-historiasta, joka kertyy livestä.

### `python -m aitoto.sick`

Paluustartit romahduksen, keskeytyksen (k, hyl, hrp) tai laukan jälkeen, tauon kanssa ja
ilman. Valinnat: `--maa` (FI), `--tauko` (35 pv), `--rajat` (1.5 2.5 3.5 s/km).
Tiedosto `sairaus_paluut.csv`.

### `python -m aitoto.comments`

Tallikommentit (`commentText`), valmentajan sijoitusodotus (`placementExpectations`, esim.
RAHASIJA), varustemuutosteksti ja `stats`. Veikkaus antaa ne vain ennen lähtöä ja vain osalle
lähdöistä, joten live ja kerroinseuranta tallentavat ne tauluun `runner_info` (poimii myös
välimuistissa vielä olevat). Tuloste: A/E sijoitusodotuksittain ja valmentajien luotettavuus
(hevosten menestys suhteessa saman odotusluokan muihin, kutistettu). `--min-n` (10).
Tiedosto `tallitiedot.csv`.

### `python -m aitoto.form fields`

Veikkauksen `condition`- ja `expectedValue`-kenttien tarkistus.

---

## 10. Syntyvät tiedostot

| tiedosto | sisältö |
|---|---|
| `aitoto.sqlite` | tietokanta: `raw` (välimuisti), `starts`, `prev_starts`, `odds_snap`, `weather`, tunnistustaulut |
| `starts.csv` | analyysitaulu tekstinä |
| `ydin_SE.json` (ym.) | maakohtainen ydin (`model ydin --tallenna`) |
| `omat_asetukset.py` | omat asetukset (ei zipissä) |
| `live/pelit.csv` | livekirjaukset (maa, kerroin, p, EV, pick, panos, kassa) |
| `live/kaksari.csv` | kaksarikirjaukset |
| `live/ennuste_*.csv` | jokaisen ajon kaikki hevoset |
| `live/tulokset.csv`, `live/kaksari_tulokset.csv` | ratkenneet pelit |
| `live/valimuisti_*.pkl` | päivän malli ja hevosrivit `--next`:iä varten |
| `live/*.log` | ajastettujen ajojen lokit |
| `sim_XX.csv`, `sim_XX.png` | simulaation kassa |
| `malli_pelit.csv`, `malli_tekijat.csv`, `kaksari_pelit.csv` | backtestien tulokset |

---

## 11. Vianetsintä

- **"unrecognized arguments"** → vanha versio käytössä: zip purettu väärään paikkaan tai
  vanha `aitoto (1).zip`. Tarkista `python -m aitoto.live -h`.
- **"database is locked"** → toinen ajo kirjoittaa; odota tai älä aja raskaita ajoja päällekkäin.
- **MemoryError** → aja yksi raskas komento kerrallaan; live ja backtestit lataavat vain valitut maat.
- **Kuukausi puuttuu tuloksista** → `countries --kuukaudet MAA`; jos haettu > taulussa → `build`.
- **Kaksari ei näy** → maa `KAK_COUNTRIES`-listassa? Pooli puuttuu → `--next` kertoo sen.
- **Poolikoko näyttää väärältä** → `WIN_POOL_DIVISOR` (100 = sentit).
