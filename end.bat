@echo off
rem Stop the FastAPI backend (whatever is listening on port 8765).
set FOUND=
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8765" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%p >NUL 2>&1
    set FOUND=1
)
if defined FOUND (echo Backend stopped.) else (echo Backend is not running.)
