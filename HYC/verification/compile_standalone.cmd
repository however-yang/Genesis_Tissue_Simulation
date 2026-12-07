@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cmake -S "%~dp0..\senario_control\HYC_TEST\cuda_movecontrol" -B "%~dp0standalone-build" -G "NMake Makefiles" -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build "%~dp0standalone-build"
if errorlevel 1 exit /b 1
ctest --test-dir "%~dp0standalone-build" --output-on-failure
exit /b %errorlevel%
