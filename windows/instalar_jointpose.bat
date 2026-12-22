@echo off
rem jointpose installer for Windows (experimental). Double-click to run.
rem Installs Python 3.12 if missing (winget), creates C:\jointpose\venv and installs
rem jointpose (analysis), jointpose-mcp (MCP server) and jointpose-api (REST API) from GitHub.
rem Everything is written to C:\jointpose; a log goes to the Desktop.
setlocal
chcp 65001 >nul
set "ROOT=C:\jointpose"
set "REPO=https://github.com/pablovinicio-design/kinovea-core-toolkit/archive/refs/heads/main.zip"
set "LOG=%USERPROFILE%\Desktop\jointpose_instalacion.log"
if not exist "%ROOT%" mkdir "%ROOT%"
echo ==== jointpose install %DATE% %TIME% ==== > "%LOG%"

set "PY="
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  echo Python 3.10-3.12 not found. Installing Python 3.12 with winget...
  echo Installing Python 3.12 with winget >> "%LOG%"
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
  for %%V in (3.12) do (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
  if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
if not defined PY (
  echo ERROR: could not find or install Python 3.12. See %LOG%
  echo ERROR: no Python >> "%LOG%"
  pause
  exit /b 1
)
echo Using %PY% >> "%LOG%"

if not exist "%ROOT%\venv\Scripts\python.exe" (
  %PY% -m venv "%ROOT%\venv" >> "%LOG%" 2>&1
)
set "VPY=%ROOT%\venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
echo Installing jointpose (this takes a few minutes)...
"%VPY%" -m pip install "jointpose[detector] @ %REPO%#subdirectory=pose" >> "%LOG%" 2>&1 || goto :fail
"%VPY%" -m pip install "jointpose-mcp @ %REPO%#subdirectory=pose-mcp" "jointpose-api @ %REPO%#subdirectory=pose-api" >> "%LOG%" 2>&1 || goto :fail

echo Self-test...
"%VPY%" -m jointpose.selftest "%USERPROFILE%\Desktop" >> "%LOG%" 2>&1 || goto :fail
echo.
echo OK. jointpose is installed in %ROOT%.
echo To use it from Claude Desktop, run conectar_claude_desktop.bat
echo OK >> "%LOG%"
pause
exit /b 0

:fail
echo ERROR during installation. See %LOG%
echo FAILED >> "%LOG%"
pause
exit /b 1
