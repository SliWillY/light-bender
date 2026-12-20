# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Light Bender (D127). Make diagnostic paths relative in staged OSL shaders."""

import csv
from pathlib import Path
import sys


def relative(data, prefixes):
    result = []
    for line in data.splitlines(keepends=True):
        if line.startswith(b"# ") or b'%filename{"' in line:
            for prefix in prefixes:
                if line.startswith(b"# "):
                    line = line.replace(prefix, b"")
                else:
                    line = line.replace(b'%filename{"' + prefix, b'%filename{"')
        result.append(line)
    return b"".join(result)


def main():
    stage, output, source, build = map(Path, sys.argv[1:])
    if not stage.resolve().is_relative_to((output / "_CPack_Packages").resolve()):
        raise SystemExit("Stage outside package output")
    # Compilers can record either a junction or its target.
    prefixes = sorted({(p.as_posix() + "/").encode() for p in (source, build, source.resolve(), build.resolve())})
    paths = sorted(stage.glob("5.3/scripts/addons_core/cycles/shader/*.oso"))
    if len(paths) != 105:
        raise SystemExit(f"Expected 105 shaders, found {len(paths)}")
    with (output / "metadata.tsv").open("x", encoding="utf-8", newline="") as log:
        writer = csv.writer(log, delimiter="\t")
        writer.writerow(["file", "prefixes", "before", "after"])
        for path in paths:
            original = build / "bin" / path.relative_to(stage)
            if path.samefile(original) or not path.resolve().is_relative_to(stage.resolve()):
                raise SystemExit(f"Expected a staged copy of {path}")
            data = path.read_bytes()
            if data != original.read_bytes() or not data.startswith(b"OpenShadingLanguage"):
                raise SystemExit(f"Unexpected shader input in {path}")
            clean = relative(data, prefixes)
            if any(prefix in clean for prefix in prefixes):
                raise SystemExit(f"Unexpected absolute path in {path}")
            writer.writerow([path.name, sum(data.count(p) for p in prefixes), len(data), len(clean)])
            path.write_bytes(clean)
    print(len(paths), "staged shader metadata files made relative")


if __name__ == "__main__":
    main()
