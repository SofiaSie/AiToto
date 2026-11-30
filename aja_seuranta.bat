@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist live mkdir live
echo ==== %date% %time% >> live\seuranta.log
python -m aitoto.snap --loop >> live\seuranta.log 2>&1
