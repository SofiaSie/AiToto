@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist live mkdir live
echo ==== %date% %time% >> live\tulokset.log
python -m aitoto.live results >> live\tulokset.log 2>&1
