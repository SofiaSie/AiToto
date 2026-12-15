@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist live mkdir live
python -u -m aitoto.bot --loop
pause
