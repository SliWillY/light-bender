<!-- SPDX-FileCopyrightText: 2026 Blender Authors -->
<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
<!-- Light Bender (D127) -->

# Building Light Bender 0.9 Beta for Windows x64

## Get the source

Install Git and Git LFS, then run this in a Command Prompt, in a folder with a short path without spaces:

~~~bat
git clone --branch light-bender-0.9-beta https://github.com/SliWillY/light-bender.git lb
cd lb
git submodule update --init --checkout lib/windows_x64
~~~

The last line downloads Blender's libraries, several GB, from Blender's own server.

The clone leaves out the large files under `tests`, which are only needed to run Blender's tests. To add them (about
870 MB, from Blender's server):

~~~bat
git remote add blender https://projects.blender.org/blender/blender.git
git lfs fetch blender --exclude ""
git lfs checkout
~~~

The 0.9 Beta download was built from the tag `v0.9-beta`. The commits after it add only the project page, the user
guide, this section and `.lfsconfig`, which leaves the test files out of a clone.

## Build it

Use short source and build paths without spaces. Both can appear in executables and debug symbols.

Use the Visual Studio 2026 x64 C++ tools (cl 19.52.37032 and link 14.52.37032.0), CMake 4.4.4,
Ninja, Git, CUDA 13.4 (nvcc 13.4.92), OptiX SDK 9.1.0, and the DLSS SDK with the Ray Reconstruction
headers. The scripts use Python 3.10 or newer and its standard library. Make CMake, Git and
nvcc available on PATH. The Visual Studio environment supplies Ninja. Use the SDK roots that
contain the respective include directories.

In a fresh Command Prompt set SRC, BUILD, OUT, PYTHON, OPTIX and DLSS to absolute paths.
PYTHON names the interpreter executable. BUILD must be empty or new and OUT must be new.
Run the commands in order, stopping on any error.

~~~bat
"%SRC%\release\lightbender\build.cmd" configure "%SRC%" "%BUILD%" "%PYTHON%" "%OPTIX%" "%DLSS%"
"%SRC%\release\lightbender\build.cmd" install "%SRC%" "%BUILD%" "%PYTHON%" "%OPTIX%" "%DLSS%"
"%SRC%\release\lightbender\package.cmd" "%SRC%" "%BUILD%" "%OUT%" "%PYTHON%"
~~~

Configuration starts from Blender's Release Ninja defaults. The second CMake pass enables
OptiX, GPU photon caustics, DLSS and CUDA binaries for sm_75, sm_86, sm_89 and sm_120.
Keep the four targets together for validation and distribution. Changing the target count
can change compiler flags even for OptiX. The checks cover the compiler versions, SDK headers,
selected tools and release settings. Start each release in a fresh build directory.

Test the install in `%BUILD%\bin`. The `scenes\` folder holds the splash scene,
`Light_Bender_Splash.blend`. Check that Git LFS has downloaded it before packaging.

CPack stages a separate copy, removes absolute diagnostic
prefixes from the 105 OSL shaders and retains the public `blender.pdb` for crash reports.
Other PDBs, import libraries and export files stay under `%OUT%\symbols`. Packaging fails
if the driver-supplied `nvngx_dlssd.dll` is present. Distribute only
`%OUT%\LightBender-0.9-beta-windows-x64.zip`. Extract it and verify the version, branch, GPU
modules and renders before publication. Build timestamps and paths can change binary hashes.
