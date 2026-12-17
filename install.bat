@echo off
REM Entry point for Windows. The real installer lives in pkg\.
call "%~dp0pkg\install.bat" %*
