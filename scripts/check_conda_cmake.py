"""Check that the conda(-forge) CMake build is unchanged compared to a git ref.

The conda-forge recipe (recipe/recipe.yaml) calls CMake directly, in two steps:
the library output (libparallelproj) and the Python output (parallelproj-core,
built against the installed library). This script runs exactly these two CMake
invocations for the working tree and for a reference commit (default:
origin/main) and compares

1. the compile and link commands (``ninja -t commands``),
2. the installed files (install_manifest.txt),
3. the dynamic linkage of the installed binaries (NEEDED / SONAME on Linux,
   ``otool -L`` on macOS), e.g. that libparallelproj.so still links the shared
   CUDA runtime (libcudart.so.*) and parallelproj_core links libparallelproj.so,

after replacing the source / build / install paths by placeholders. It is meant
for changes to the packaging (e.g. the PyPI wheel support of issue #78), where
all three must be identical. Changes to sources legitimately show up in 1.

A CUDA build is checked when nvcc is found (e.g. ``pixi run -e cuda12
check-conda-cmake``); no GPU is needed, the binaries are only built, not run.

Usage:
    pixi run check-conda-cmake                       # CPU, vs origin/main
    pixi run -e cuda12 check-conda-cmake             # CUDA 12
    pixi run check-conda-cmake --base v3.0.0 --keep  # other ref, keep build dirs
"""

from __future__ import annotations

import argparse
import difflib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None, capture: bool = False) -> str:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return res.stdout if capture else ""


def conda_build(src: Path, work: Path, use_cuda: bool) -> dict[str, list[str]]:
    """Run the two CMake builds of recipe/recipe.yaml; return normalised build facts."""
    prefix = work / "prefix"  # stands in for $PREFIX
    destdir = work / "destdir"  # the Python module installs to the absolute Python_SITEARCH
    sp_dir = prefix / "site-packages"
    cuda = "ON" if use_cuda else "OFF"
    env = dict(os.environ, DESTDIR=str(destdir))
    staged_prefix = Path(str(destdir) + str(prefix)) if os.name != "nt" else prefix

    common = [
        "-GNinja",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        f"-DUSE_CUDA={cuda}",
        "-DBUILD_TESTS=OFF",
    ]
    builds = {
        # output libparallelproj
        "lib": [
            *common,
            "-DBUILD_LIBRARY=ON",
            "-DINSTALL_DEVEL=ON",
            "-DBUILD_PYTHON=OFF",
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ],
        # output parallelproj-core (against the library installed above)
        "py": [
            *common,
            "-DBUILD_LIBRARY=OFF",
            "-DINSTALL_DEVEL=OFF",
            "-DBUILD_PYTHON=ON",
            f"-DCMAKE_PREFIX_PATH={staged_prefix}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DPYTHON_INTERFACE_INSTALL_DIR={sp_dir}",
        ],
    }

    facts: dict[str, list[str]] = {}
    for name, flags in builds.items():
        bdir = work / f"_build_{name}"
        run(["cmake", "-S", src, "-B", bdir, *flags], env=env)
        run(["cmake", "--build", bdir], env=env)
        run(["cmake", "--install", bdir], env=env)

        env_dir = Path(sys.prefix)
        full_version = (src / "VERSION").read_text().strip()
        version = re.match(r"\d+\.\d+\.\d+", full_version).group(0)
        # CMake names object files of sources outside <SRC> after their absolute path,
        # of sources inside <SRC> after the relative one (e.g. nanobind's sources when
        # the environment is <SRC>/.pixi/envs/...). Map both to the same string.
        env_rel = "/" + env_dir.relative_to(src).as_posix() if env_dir.is_relative_to(src) else None

        def norm(text: str) -> str:
            if env_rel:
                text = text.replace(".dir" + env_rel + "/", ".dir" + str(env_dir) + "/")
            for path, tag in [
                # the build environment (e.g. .pixi/envs/default) lies inside <SRC>
                (env_dir, "<ENV>"),
                (staged_prefix, "<STAGED_PREFIX>"),
                (destdir, "<DESTDIR>"),
                (prefix, "<PREFIX>"),
                (bdir, "<BUILD>"),
                (src, "<SRC>"),
                (work, "<WORK>"),
            ]:
                text = text.replace(str(path), tag)
            # the version (VERSION file) differs between the trees, e.g. in a release PR:
            # compile definitions and the library file name (the SONAME keeps the major version)
            for v in dict.fromkeys([full_version, version]):  # full version first
                text = re.sub(rf"(?<!\d)(?<!\d\.){re.escape(v)}(?![\d.]*\d)", "<VERSION>", text)
            text = re.sub(r"(-DPROJECT_VERSION_(?:MINOR|PATCH))=\d+", r"\1=<N>", text)
            return text

        cmds = run(["ninja", "-C", bdir, "-t", "commands"], capture=True)
        # one entry per command, sorted: ninja's order is not significant
        facts[f"{name}: compile/link commands"] = sorted(norm(c) for c in cmds.splitlines())
        manifest = (bdir / "install_manifest.txt").read_text().splitlines()
        facts[f"{name}: installed files"] = sorted(norm(m) for m in manifest)
        facts[f"{name}: linkage"] = linkage(
            [Path(m) for m in manifest], env_destdir=destdir, norm=norm
        )
    return facts


def linkage(files: list[Path], env_destdir: Path, norm) -> list[str]:
    out = []
    system = platform.system()
    for f in files:
        staged = Path(str(env_destdir) + str(f)) if os.name != "nt" else f
        if not re.search(r"\.(so(\.\d+)*|dylib)$", f.name) or staged.is_symlink():
            continue
        if system == "Linux":
            dyn = run(["readelf", "-d", staged], capture=True)
            entries = re.findall(r"\((NEEDED|SONAME|RUNPATH|RPATH)\)\s+\S+.*?\[(.*)\]", dyn)
            out += [f"{norm(str(f))}: {k} {v}" for k, v in entries]
        elif system == "Darwin":
            libs = run(["otool", "-L", staged], capture=True).splitlines()[1:]
            out += [f"{norm(str(f))}: {norm(l.strip())}" for l in libs]
    return sorted(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main", help="git ref to compare with (default: origin/main)")
    parser.add_argument("--cuda", choices=["auto", "on", "off"], default="auto",
                        help="build with CUDA (auto: if nvcc is found)")
    parser.add_argument("--max-lines", type=int, default=40, help="max. diff lines shown per item")
    parser.add_argument("--keep", action="store_true", help="keep the temporary build directories")
    args = parser.parse_args()

    use_cuda = shutil.which("nvcc") is not None if args.cuda == "auto" else args.cuda == "on"
    print(f"check-conda-cmake: USE_CUDA={'ON' if use_cuda else 'OFF'}, base={args.base}")

    tmp = Path(tempfile.mkdtemp(prefix="check_conda_cmake_"))
    base_src = tmp / "base_src"
    run(["git", "-C", REPO, "worktree", "add", "--detach", base_src, args.base])
    try:
        base = conda_build(base_src, tmp / "base", use_cuda)
        head = conda_build(REPO, tmp / "head", use_cuda)
    finally:
        run(["git", "-C", REPO, "worktree", "remove", "--force", base_src])
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"build directories kept in {tmp}")

    n_diff = 0
    for key in base:
        diff = list(difflib.unified_diff(base[key], head[key], f"{args.base}", "working tree", lineterm="", n=0))
        status = "identical" if not diff else f"DIFFERENT ({sum(l[:1] in '+-' for l in diff[2:])} lines)"
        print(f"\n== {key}: {status} ({len(head[key])} entries)")
        shown = [l for l in diff[2:] if not l.startswith("@@")]
        for line in shown[: args.max_lines]:
            print("   ", line)
        if len(shown) > args.max_lines:
            print(f"    ... ({len(shown) - args.max_lines} more lines, see --max-lines)")
        n_diff += bool(diff)

    if use_cuda:
        cudart = [l for l in head["lib: linkage"] if "cudart" in l]
        print("\nCUDA runtime linkage of libparallelproj:", cudart or "NONE")
        if platform.system() == "Linux" and not any("NEEDED libcudart.so" in l for l in cudart):
            print("ERROR: libparallelproj does not link the shared CUDA runtime")
            n_diff += 1

    print("\nconda CMake build unchanged" if n_diff == 0 else f"\n{n_diff} difference(s) found")
    return 1 if n_diff else 0


if __name__ == "__main__":
    sys.exit(main())
