# Windows installer (experimental)

1. Double-click `instalar_jointpose.bat`. It installs Python 3.12 with winget if no Python
   3.10-3.12 is found (Windows may ask for permission), creates `C:\jointpose\venv`, installs
   jointpose, jointpose-mcp and jointpose-api from this repository and runs a self-test on the
   first video on your Desktop. A log is written to `Desktop\jointpose_instalacion.log`.
2. Double-click `conectar_claude_desktop.bat` to add the MCP server to Claude Desktop (it backs
   up the configuration first; videos are allowed only in your Desktop folder). Restart Claude Desktop.

Command line after installing: `C:\jointpose\venv\Scripts\python.exe -m jointpose analyze VIDEO --out FOLDER`.

The virtual environment lives in `C:\jointpose` because some of the tools fail on folder names
with accents (for example a user folder named "Montaño"). Video paths with accents are handled.
