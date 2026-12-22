@echo off
rem Starts Slocum Quick Look. The first run also installs what it needs.
setlocal
cd /d "%~dp0"
if exist .venv\ready.txt goto start

set PY=
for %%V in (3.13 3.12 3.11) do (
  if not defined PY (
    py -%%V -c "" >nul 2>&1 && set PY=py -%%V
  )
)
if not defined PY (
  echo Python 3.11, 3.12 or 3.13 is needed. Newer versions won't work yet.
  echo Install 3.13 from https://www.python.org/downloads/windows/ and run this again.
  pause
  exit /b 1
)
echo Installing with %PY%. This happens only once.
%PY% -m venv .venv || goto failed
.venv\Scripts\python.exe -m pip install --only-binary :all: -r requirements.txt || goto failed
echo ok> .venv\ready.txt

:start
.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --client.toolbarMode minimal --browser.gatherUsageStats false
pause
exit /b

:failed
echo The installation failed. The messages above say why.
pause
exit /b 1
