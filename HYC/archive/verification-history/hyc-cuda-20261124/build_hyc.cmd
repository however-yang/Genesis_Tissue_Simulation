@echo off
setlocal
set "HYC_RUN_ROOT=%~dp0"
set "HYC_NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
pushd "%HYC_RUN_ROOT%bin"
"%HYC_NVCC%" --version
if errorlevel 1 goto failed
"%HYC_NVCC%" -std=c++17 -arch=sm_120 -Xcompiler=/utf-8 "%HYC_RUN_ROOT%source\endoscopic_tissue\senario_control\HYC_TEST\cuda_movecontrol\tests\check_movecontrol.cu" -o "%HYC_RUN_ROOT%bin\hyc_movecontrol_check.exe"
if errorlevel 1 goto failed
"%HYC_NVCC%" -std=c++17 -arch=sm_120 -Xcompiler=/utf-8 "%HYC_RUN_ROOT%source\endoscopic_tissue\senario_control\HYC_TEST\cuda_movecontrol\example.cu" -o "%HYC_RUN_ROOT%bin\hyc_movecontrol_example.exe"
if errorlevel 1 goto failed
popd
exit /b 0
:failed
popd
exit /b 1
