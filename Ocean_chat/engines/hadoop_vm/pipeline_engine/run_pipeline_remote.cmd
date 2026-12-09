@echo off
setlocal
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_pipeline_remote.ps1" %*
exit /b %ERRORLEVEL%
