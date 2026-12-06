@echo off
rem Double-click entry point for the launcher (PowerShell needs -STA for WinForms).
start "" powershell -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0launcher.ps1"
