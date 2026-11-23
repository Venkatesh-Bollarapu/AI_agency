@echo off
cd /d "%~dp0"
if not exist "dashboard\dist\index.html" (
  echo Building the dashboard for the first time...
  pushd dashboard
  call npm install
  call npm run build
  popd
)
"venv\Scripts\python.exe" dashboard_server.py
pause
