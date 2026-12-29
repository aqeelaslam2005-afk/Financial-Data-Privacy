@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "scripts\reproduce_all.py" (
  echo This file is in the wrong folder. Move it next to README.md and setup.bat.
  goto end
)
if not exist "%PY%" (
  echo The .venv folder is missing. Run setup.bat first.
  goto end
)
if not exist "data\raw\Base.csv" (
  echo Base.csv is missing. Put it in the data\raw folder.
  goto end
)
"%PY%" --version
echo.
set /p "PGPASSWORD=Type the password of the PostgreSQL user postgres, then press Enter: "
cls
:menu
echo.
echo  1  Check the data file and the database password
echo  2  Run everything (about 30 minutes)
echo  3  Video: pipeline
echo  4  Video: experiment
echo  5  Video: attack
echo  6  Video: compliance tests
echo  7  Finish: tables, figures and compliance only (2 minutes)
echo  0  Exit
set "C="
set /p "C=Type a number and press Enter: "
if "%C%"=="1" goto check
if "%C%"=="2" goto all
if "%C%"=="3" goto pipe
if "%C%"=="4" goto expt
if "%C%"=="5" goto attack
if "%C%"=="6" goto comp
if "%C%"=="7" goto fin
if "%C%"=="0" goto end
goto menu
:check
"%PY%" scripts\check_data.py
"%PY%" -c "import os,psycopg; psycopg.connect(host='localhost',dbname='postgres',user='postgres',password=os.environ.get('PGPASSWORD')); print('Database password works')"
goto menu
:all
"%PY%" scripts\reproduce_all.py
goto menu
:pipe
"%PY%" scripts\pipeline.py
goto menu
:expt
"%PY%" scripts\demo.py experiment
goto menu
:attack
"%PY%" scripts\demo.py attack
goto menu
:comp
"%PY%" scripts\run_compliance.py
goto menu
:fin
"%PY%" scripts\analyse.py
if errorlevel 1 goto menu
"%PY%" scripts\diagrams.py
if errorlevel 1 goto menu
"%PY%" scripts\run_compliance.py
if errorlevel 1 goto menu
echo.
echo FINISHED WITHOUT ERRORS
goto menu
:end
echo.
pause
