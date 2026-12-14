@echo off
rem Starts the app with a double click.
rem "python -m streamlit" uses the Python the packages were installed into; a bare "streamlit"
rem command can belong to another Python installation and then fails with import errors.
cd /d "%~dp0"
python -m streamlit run app.py
pause
