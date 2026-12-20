@echo off
rem SPDX-FileCopyrightText: 2026 Blender Authors
rem SPDX-License-Identifier: GPL-2.0-or-later
rem Light Bender (D127). Configure a fresh tree, then build the checked configuration.
setlocal
if "%~6"=="" exit /b 2
set "src=%~f2"
set "build=%~f3"
set "python=%~f4"
set "optix=%~f5"
set "dlss=%~f6"
set "verify=%~dp0verify.py"
if /i not "%~1"=="configure" if /i not "%~1"=="install" exit /b 2
if not exist "%src%\lib\windows_x64\.git" exit /b 2
if not exist "%src%\lib\windows_x64\python\313\bin\python.exe" exit /b 2
set "vcvars="
for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vcvars=%%I\VC\Auxiliary\Build\vcvarsall.bat"
if not exist "%vcvars%" exit /b 2
if not defined VSCMD_VER call "%vcvars%" x64
if errorlevel 1 exit /b 1
"%python%" -B "%verify%" "%~1" "%src%" "%build%" "%optix%" "%dlss%"
if errorlevel 1 exit /b 1
if /i "%~1"=="install" goto install

pushd "%src%" || exit /b 1
call make.bat ninja nobuild builddir %build%
if errorlevel 1 exit /b 1
popd
if not exist "%build%\build.ninja" exit /b 1
cmake -S "%src%" -B "%build%" -DCMAKE_BUILD_TYPE=Release ^
  -DWITH_CYCLES_CUDA_BINARIES=ON "-DCYCLES_CUDA_BINARIES_ARCH:STRING=sm_75;sm_86;sm_89;sm_120" ^
  -DWITH_CYCLES_DEVICE_OPTIX=ON -DWITH_CYCLES_PHOTON_CAUSTICS_GPU=ON ^
  "-DOPTIX_ROOT_DIR=%optix%" -DWITH_DLSS=ON "-DDLSS_SDK_ROOT=%dlss%" ^
  -DWITH_CYCLES_HIP_BINARIES=OFF -DWITH_CYCLES_ONEAPI_BINARIES=OFF -DWITH_WINDOWS_RELEASE_PDB=ON
if errorlevel 1 exit /b 1
"%python%" -B "%verify%" check "%src%" "%build%" "%optix%" "%dlss%"
exit /b %ERRORLEVEL%

:install
ninja -C "%build%" -j 10 install
exit /b %ERRORLEVEL%
