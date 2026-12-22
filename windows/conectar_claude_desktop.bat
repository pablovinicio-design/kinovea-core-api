@echo off
rem Adds the jointpose MCP server to Claude Desktop (makes a backup of the config first).
rem Videos and results are allowed only in your Desktop folder. Restart Claude Desktop afterwards.
setlocal
chcp 65001 >nul
set "VPY=C:\jointpose\venv\Scripts\python.exe"
if not exist "%VPY%" (
  echo Run instalar_jointpose.bat first.
  pause
  exit /b 1
)
"%VPY%" -m jointpose_mcp.connect_claude "%USERPROFILE%\Desktop"
pause
