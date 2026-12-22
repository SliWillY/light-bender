# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Light Bender (D127). Check the tools on PATH and the ones selected by CMake."""

from pathlib import Path
import re
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def version(program, option, expected):
    run = subprocess.run([program, option], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    # The Microsoft linker returns 1100 after printing its help and version banner.
    if not (Path(program).name.lower() == "link.exe" and option == "/?" and run.returncode == 1100):
        run.check_returncode()
    output = run.stdout.decode(errors="replace")
    found = re.search(r"\b(?:Version\s+|V)(\d+(?:\.\d+)+)\b", output)
    require(found and found[1] == expected, f"Expected {program} {expected}, got {output[:240]}")
    print(program, expected)


def main():
    mode = sys.argv[1].lower()
    source, build, optix, dlss = map(Path, sys.argv[2:])
    if mode == "configure":
        require(not build.exists() or not any(build.iterdir()), f"Expected an empty folder at {build}")
        require(" " not in str(source) + str(build), "Use paths without spaces for make.bat")

    header = (optix / "include/optix.h").read_text(encoding="utf-8")
    require(re.search(r"^#define\s+OPTIX_VERSION\s+90100\b", header, re.M), "Expected OptiX 9.1.0")
    # Light Bender (D127), B13 item 2: keep the device panel in step with the SDK above.
    panel = (source / "intern/cycles/blender/addon/properties.py").read_text(encoding="utf-8")
    require(re.findall(r'^\s*optix_minimum_driver_version\s*=\s*(.+)$', panel, re.M) == ['"590"'],
            "OptiX 9.1 requires NVIDIA driver 590 in the device panel")
    for name in ("nvsdk_ngx.h", "nvsdk_ngx_defs_dlssd.h", "nvsdk_ngx_helpers_dlssd_cuda.h"):
        require((dlss / "include" / name).is_file(), f"Missing {name} in {dlss}/include")
    print("OptiX 9.1.0", optix, "DLSS", dlss)

    cache = {}
    if mode != "configure":
        for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith(("#", "//")) and "=" in line:
                key, value = line.split("=", 1)
                cache[key.split(":")[0]] = value
        for key, path in (("CMAKE_HOME_DIRECTORY", source), ("CMAKE_CACHEFILE_DIR", build),
                          ("OPTIX_INCLUDE_DIR", optix / "include"), ("DLSS_INCLUDE_DIR", dlss / "include")):
            require(path.samefile(cache[key]), f"{key} points to {cache[key]}, expected {path}")
        for key, value in {
            "CMAKE_BUILD_TYPE": "Release",
            "CMAKE_GENERATOR": "Ninja",
            "WITH_CYCLES_CUDA_BINARIES": "ON",
            "CYCLES_CUDA_BINARIES_ARCH": "sm_75;sm_86;sm_89;sm_120",
            "WITH_CYCLES_DEVICE_OPTIX": "ON",
            "WITH_CYCLES_PHOTON_CAUSTICS_GPU": "ON",
            "WITH_CYCLES_HIP_BINARIES": "OFF",
            "WITH_CYCLES_ONEAPI_BINARIES": "OFF",
            "WITH_DLSS": "ON",
            "WITH_WINDOWS_RELEASE_PDB": "ON",
        }.items():
            require(cache.get(key) == value, f"Expected {key}={value}, got {cache.get(key)}")
        for key in ("CMAKE_C_COMPILER", "CUDA_HOST_COMPILER"):
            require(Path(cache[key]).samefile(cache["CMAKE_CXX_COMPILER"]), f"Unexpected {key}")

    version(cache["CMAKE_CXX_COMPILER"] if cache else "cl.exe", "/?", "19.52.37032")
    version(cache["CMAKE_LINKER"] if cache else "link.exe", "/?", "14.52.37032.0")
    version(cache["CUDA_NVCC_EXECUTABLE"] if cache else "nvcc.exe", "--version", "13.4.92")


if __name__ == "__main__":
    main()
