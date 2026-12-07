@echo off
setlocal
set "HYC_RUN_ROOT=%~dp0"
"%HYC_RUN_ROOT%bin\hyc_movecontrol_check.exe" "%HYC_RUN_ROOT%inputs\scene-input.bin" > "%HYC_RUN_ROOT%logs\check.log" 2>&1
set "HYC_CHECK_EXIT=%ERRORLEVEL%"
type "%HYC_RUN_ROOT%logs\check.log"
if not "%HYC_CHECK_EXIT%"=="0" exit /b %HYC_CHECK_EXIT%
"%HYC_RUN_ROOT%bin\hyc_movecontrol_example.exe" "%HYC_RUN_ROOT%inputs\scene-input.bin" > "%HYC_RUN_ROOT%logs\example.log" 2>&1
set "HYC_EXAMPLE_EXIT=%ERRORLEVEL%"
type "%HYC_RUN_ROOT%logs\example.log"
exit /b %HYC_EXAMPLE_EXIT%
