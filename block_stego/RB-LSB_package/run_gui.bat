@echo off
rem Double-click to open the RB-LSB window (hide, recover, capacity, EBH-LSB, experiments)
cd /d "%~dp0"
py -3.14 -c "import sys" >nul 2>&1
if %errorlevel%==0 (
  py -3.14 stego_gui.py
) else (
  py stego_gui.py
)
if errorlevel 1 pause
