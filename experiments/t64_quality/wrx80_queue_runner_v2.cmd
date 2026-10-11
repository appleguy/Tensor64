@echo off
rem T64-CS sequential fail-closed queue runner V2, FOR FUTURE CUTOVER ONLY.
rem Do NOT launch alongside an active V1 runner.
setlocal EnableExtensions DisableDelayedExpansion
set "Q=T:\z-scratch\t64q1\queue"
set "REPO=T:\z-scratch\t64q1\repo"
set "PY=T:\z-scratch\t64q1-venv\Scripts\python.exe"
set "VERIFY=%REPO%\experiments\t64_quality\verify_t64cs_job.py"
if not exist "%Q%\running" mkdir "%Q%\running"
if not exist "%Q%\done" mkdir "%Q%\done"
if not exist "%Q%\failed" mkdir "%Q%\failed"
if not exist "%VERIFY%" (
  echo FATAL: verifier not found: %VERIFY%
  exit /b 2
)
:loop
set "JOB="
for /f "delims=" %%F in ('dir /b /a:-d /on "%Q%\pending\*.cmd" 2^>nul') do if not defined JOB set "JOB=%%F"
if not defined JOB goto finish
rem Pre-existing valid final checkpoint: skip rather than overwrite it.
"%PY%" "%VERIFY%" --job "%Q%\pending\%JOB%" >nul 2>&1
if not errorlevel 1 (
  echo %date% %time% SKIP_VALID_FINAL %JOB%>>"%Q%\queue.log"
  move /y "%Q%\pending\%JOB%" "%Q%\done\%JOB%" >nul
  if errorlevel 1 exit /b 2
  goto loop
)
move /y "%Q%\pending\%JOB%" "%Q%\running\%JOB%" >nul
if errorlevel 1 exit /b 2
echo %date% %time% START %JOB%>>"%Q%\queue.log"
call "%Q%\running\%JOB%"
set "RC=%errorlevel%"
if not "%RC%"=="0" goto failed
"%PY%" "%VERIFY%" --job "%Q%\running\%JOB%"
if errorlevel 1 (
  set "RC=3"
  goto failed
)
echo %date% %time% SUCCEEDED %JOB%>>"%Q%\queue.log"
move /y "%Q%\running\%JOB%" "%Q%\done\%JOB%" >nul
if errorlevel 1 exit /b 2
goto loop
:failed
echo %date% %time% FAILED %JOB% exit=%RC% - queue stopped>>"%Q%\queue.log"
move /y "%Q%\running\%JOB%" "%Q%\failed\%JOB%" >nul
echo ERROR: %JOB% failed with exit %RC%; remaining pending jobs NOT started.
exit /b 1
:finish
echo %date% %time% QUEUE EMPTY>>"%Q%\queue.log"
exit /b 0
