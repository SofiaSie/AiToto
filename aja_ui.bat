@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
python -m streamlit run app.py
