@echo off
rem One-click SSH tunnel: local http://localhost:8001  ->  TSA-ASR OpenAI API on the server.
rem Double-click to run. Keep the window open; close it to stop the tunnel.
rem It reconnects automatically if the connection drops.
rem Tip: set up an SSH key once so it never asks for a password:
rem   ssh-keygen -t ed25519            (press Enter for all prompts)
rem   type %USERPROFILE%\.ssh\id_ed25519.pub | ssh -p 122 troy@10.66.129.247 "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"

set SERVER=troy@10.66.129.247
set SSH_PORT=122
set LOCAL_PORT=8001
set REMOTE_PORT=8001

title TSA-ASR tunnel  localhost:%LOCAL_PORT% -^> %SERVER%:%REMOTE_PORT%

netstat -ano | findstr /R /C:"127.0.0.1:%LOCAL_PORT% .*LISTENING" >nul
if %errorlevel%==0 (
    echo [!] Port %LOCAL_PORT% is already in use - a tunnel may already be running.
    echo     Test it with:  curl.exe http://localhost:%LOCAL_PORT%/v1/models
    pause
    exit /b 1
)

:loop
echo [%date% %time%] Connecting to %SERVER% (ssh port %SSH_PORT%) ...
ssh -p %SSH_PORT% -N ^
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ^
    -o ExitOnForwardFailure=yes ^
    -L %LOCAL_PORT%:localhost:%REMOTE_PORT% %SERVER%
echo [%date% %time%] Tunnel closed (exit code %errorlevel%). Reconnecting in 5 s ... (Ctrl+C to stop)
timeout /t 5 /nobreak >nul
goto loop
