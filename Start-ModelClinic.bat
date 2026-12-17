@echo off
setlocal EnableExtensions DisableDelayedExpansion
title ModelClinic
pushd "%~dp0"
if errorlevel 1 goto :folder
if not exist "launch.py" goto :folder
if not exist "app.py" goto :folder
if not exist "requirements.txt" goto :folder
echo ModelClinic - checking Python and starting your local dashboard...
echo Keep this window open while using ModelClinic.
echo ModelClinic startup > "startup.log" 2>nul
if errorlevel 1 goto :folder
for %%V in (3.12 3.13 3.11 3.14) do (
    py -%%V -c "import sys; sys.exit(0)" >nul 2>&1
    if not errorlevel 1 (
        set "clinic_version=%%V"
        goto :launch
    )
)
python -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,14)))" >nul 2>&1
if errorlevel 1 goto :missing
python -u launch.py
goto :finish
:launch
py -%clinic_version% -u launch.py
goto :finish
:missing
echo Python 3.11 to 3.14 was not found. Install 64-bit Python 3.12 from python.org.
echo Enable the Python launcher or Add Python to PATH during setup.
echo No supported Python interpreter found. >> "startup.log"
goto :error
:folder
echo Right-click the ZIP, select Extract All, and run this file in the extracted ModelClinic folder.
echo Choose a writable location such as your Documents folder.
goto :error
:finish
if errorlevel 1 goto :error
echo ModelClinic stopped.
pause
exit /b 0
:error
echo Check startup.log in the extracted folder for details.
pause
exit /b 1
