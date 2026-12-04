@echo off
setlocal EnableDelayedExpansion
title EMPATHY Live Cloudflare Tunnel

set "PY_EXE=python"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

set "CF_EXE="
if exist ".venv\Scripts\cloudflared.exe" (
    set "CF_EXE=.venv\Scripts\cloudflared.exe"
) else (
    where cloudflared >nul 2>&1
    if !errorlevel! equ 0 set "CF_EXE=cloudflared"
)

if "%CF_EXE%"=="" (
    echo [1/3] Downloading official Cloudflare Tunnel client ^(cloudflared^)...
    if not exist ".venv\Scripts" mkdir ".venv\Scripts"
    powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile '.venv\Scripts\cloudflared.exe'"
    if not exist ".venv\Scripts\cloudflared.exe" (
        echo ERROR: Could not download cloudflared. Please check your internet connection.
        pause
        exit /b 1
    )
    set "CF_EXE=.venv\Scripts\cloudflared.exe"
)

rem Check if port 8081 is already running
powershell -NoProfile -Command "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', 8081); $c.Close(); exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo [2/3] Starting EMPATHY app on http://localhost:8081 ...
    start "EMPATHY Local Server" /min cmd /c "set HEADLESS=1 && "%PY_EXE%" main.py"
    echo       Waiting for server to become ready...
    for /L %%i in (1,1,20) do (
        powershell -NoProfile -Command "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', 8081); $c.Close(); exit 0 } catch { Start-Sleep -Milliseconds 500; exit 1 }"
        if !errorlevel! equ 0 goto server_ready
    )
) else (
    echo [2/3] EMPATHY server is already running on http://localhost:8081.
)

:server_ready
echo.
echo ============================================================================
echo  [3/3] Starting LIVE HTTPS Cloudflare Tunnel...
echo.
echo  Look for the URL below ending in ".trycloudflare.com":
echo    - Share that HTTPS link with participants ^(Cam ^& Mic work automatically^)
echo    - Open ^<URL^>/admin ^(or http://localhost:8081/admin^) for Researcher Console
echo    - Press Ctrl+C in this window to turn OFF the public link when finished
echo ============================================================================
echo.

"%CF_EXE%" tunnel --url http://localhost:8081
endlocal
