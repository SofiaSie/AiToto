@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist live mkdir live
echo ==== %date% %time% >> live\ajo.log
python -m aitoto.live today >> live\ajo.log 2>&1
