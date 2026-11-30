# Rekisteröi Windowsin ajastetut tehtävät livetestille.
# Aja AiToto-kansiossa:  powershell -ExecutionPolicy Bypass -File ajastus.ps1
$dir = $PSScriptRoot
# Ennusteet 30 min välein klo 11-22 (viimeisin ennen lähtöä jää voimaan)
schtasks /Create /F /TN "AiToto ennusteet" /SC DAILY /ST 11:00 /RI 30 /DU 11:30 /TR "`"$dir\aja_ennuste.bat`""
# Tiheä kerroinseuranta lähtöjen alla (väli ja ikkuna: config SNAP_EVERY_MIN, SNAP_AHEAD_MIN).
# Käynnistyy klo 10:55 ja lopettaa itse, kun päivän viimeinen lähtö on alkanut.
schtasks /Create /F /TN "AiToto kerroinseuranta" /SC DAILY /ST 10:55 /TR "`"$dir\aja_seuranta.bat`""
# Tulokset ja raportti joka aamu
schtasks /Create /F /TN "AiToto tulokset" /SC DAILY /ST 08:30 /TR "`"$dir\aja_tulokset.bat`""
Write-Host "Valmis. Lokit: $dir\live\ajo.log ja $dir\live\tulokset.log"
Write-Host "Poista tarvittaessa: schtasks /Delete /TN `"AiToto ennusteet`" /F"
