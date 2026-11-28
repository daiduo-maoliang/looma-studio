@echo off
setlocal
set "APP=%~dp0.work\kaggle-auth-env\Scripts\kaggle.exe"
if not exist "%APP%" exit /b 1
if /i "%~1"=="--check" goto check
echo Sign in on the official Kaggle website. This only authorizes access; it does not start a GPU job.
"%APP%" auth login
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
:check
"%APP%" auth login --help
exit /b %ERRORLEVEL%
