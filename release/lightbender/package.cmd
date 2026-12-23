@echo off
rem SPDX-FileCopyrightText: 2026 Blender Authors
rem SPDX-License-Identifier: GPL-2.0-or-later
rem Light Bender (D127). Stage the install into a new output directory.
setlocal
if "%~4"=="" exit /b 2
set "src=%~f1"
set "build=%~f2"
set "out=%~f3"
set "python=%~f4"
set "recipe=%~dp0"
if not exist "%build%\bin\blender.pdb" exit /b 2
if exist "%out%" exit /b 2
cd /d "%build%" || exit /b 1
cpack --config CPackConfig.cmake -G ZIP -C Release -B "%out%" ^
  -D "CPACK_PACKAGE_FILE_NAME=LightBender-0.9-beta-windows-x64" ^
  -D "CPACK_PRE_BUILD_SCRIPTS=%recipe:\=/%symbols.cmake" ^
  -D "CPACK_LB_SOURCE=%src:\=/%" -D "CPACK_LB_BUILD=%build:\=/%" -D "CPACK_LB_PYTHON=%python:\=/%"
exit /b %ERRORLEVEL%
