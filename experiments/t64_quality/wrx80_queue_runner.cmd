@echo off
rem Sequential WRX80 job queue: runs pending\*.cmd in name order; add/remove job files to reorder.
set Q=T:\z-scratch\t64q1\queue
if not exist %Q%\running mkdir %Q%\running
if not exist %Q%\done mkdir %Q%\done
:loop
set JOB=
for /f "delims=" %%f in ('dir /b /on %Q%\pending\*.cmd 2^>nul') do if not defined JOB set JOB=%%f
if not defined JOB goto end
move /y "%Q%\pending\%JOB%" "%Q%\running\%JOB%" >nul
echo %date% %time% START %JOB%>> %Q%\queue.log
call "%Q%\running\%JOB%"
echo %date% %time% END %JOB% exit=%errorlevel%>> %Q%\queue.log
move /y "%Q%\running\%JOB%" "%Q%\done\%JOB%" >nul
goto loop
:end
echo %date% %time% QUEUE EMPTY>> %Q%\queue.log
