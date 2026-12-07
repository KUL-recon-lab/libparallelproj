"""Build a parallelproj-core(-cuda12/-cuda13) wheel (or sdist) and test it in a fresh virtual env.

Steps:
1. ``uv build --wheel`` (or ``--sdist``, then the wheel is built from the sdist
   by ``uv pip install``) into ``dist/``,
2. create a new venv (``uv venv``) in a temporary directory,
3. install the wheel + the test requirements there,
4. run the Python test suite from a directory outside the source tree, so that
   ``parallelproj_core`` can only be imported from the installed wheel, and check
   that it is.

The wheel is built with the compilers of the active environment (in
``pixi run -e wheel ...`` the conda-forge ones). For the exact CI build in the
manylinux container use ``pixi run -e wheel cibuildwheel-linux``.

``--variant cuda12`` / ``cuda13`` builds the CUDA wheel: pyproject.toml is switched
with scripts/set_wheel_variant.py for the build and restored afterwards. The CUDA
tests need an NVIDIA GPU; without one they are skipped. Pass ``--extra
"cupy-cuda12x[ctk]"`` (``cupy-cuda13x[ctk]``) to also test with CuPy arrays: the
``ctk`` extra installs the CUDA headers / NVRTC / cuRAND that CuPy itself needs
for its own kernels (the parallelproj_core wheel needs none of them).

Usage:
    pixi run -e wheel wheel-test              # build wheel, test in fresh venv
    pixi run -e wheel sdist-test              # build sdist, build wheel from it, test
    pixi run wheel-test-cuda12                # CUDA 12 wheel (+ cupy-cuda12x[ctk]), needs a GPU
    python scripts/wheel_test.py --variant cuda13 --build-only   # only build (into dist/)
    python scripts/wheel_test.py --wheel dist/parallelproj_core-...whl   # test a given wheel
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import set_wheel_variant  # noqa: E402
TEST_REQUIREMENTS = ["pytest", "numpy", "array-api-compat", "array-api-strict"]


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def newest(pattern: str, directory: Path) -> Path:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit(f"no {pattern} in {directory}")
    return files[-1]


@contextmanager
def wheel_variant(variant: str):
    """Switch pyproject.toml to ``variant`` for the duration of the block, then restore it."""
    pyproject = REPO / "pyproject.toml"
    original = pyproject.read_text()
    new = set_wheel_variant.apply(original, variant)
    if new == original:
        yield
        return
    print(f"+ pyproject.toml -> variant {variant} (restored afterwards)", flush=True)
    pyproject.write_text(new)
    try:
        yield
    finally:
        pyproject.write_text(original)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--sdist", action="store_true", help="build an sdist and install from it")
    src.add_argument("--wheel", type=Path, help="test this wheel instead of building one")
    parser.add_argument("--variant", choices=set_wheel_variant.VARIANTS, default="cpu",
                        help="wheel variant to build (default: cpu)")
    parser.add_argument("--require-cuda", action="store_true",
                        help="fail unless the module is a CUDA build and a GPU is visible to the tests")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter for the venv (default: the current one)")
    parser.add_argument("--extra", nargs="*", default=[], help="additional packages for the venv (e.g. cupy-cuda12x)")
    parser.add_argument("--dist", type=Path, default=REPO / "dist", help="output directory of uv build")
    parser.add_argument("--build-only", action="store_true",
                        help="only build the wheel / sdist of the variant, don't test it")
    parser.add_argument("--keep", action="store_true", help="keep the venv")
    parser.add_argument("pytest_args", nargs="*", help="extra arguments for pytest (after --)")
    args = parser.parse_args()

    uv = shutil.which("uv") or sys.exit("uv not found")

    # file name prefix of the distribution, e.g. parallelproj_core_cuda12
    stem = "parallelproj_core" + ("" if args.variant == "cpu" else f"_{args.variant}")
    if args.wheel:
        to_install = args.wheel.resolve()
    else:
        kind = "sdist" if args.sdist else "wheel"
        with wheel_variant(args.variant):
            run([uv, "build", f"--{kind}", "-o", args.dist, REPO])
        to_install = newest(f"{stem}-*.tar.gz" if args.sdist else f"{stem}-*.whl", args.dist)
    if args.build_only:
        print(f"\nbuilt {to_install}")
        return 0

    tmp = Path(tempfile.mkdtemp(prefix="pp_wheel_test_"))
    venv = tmp / "venv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    try:
        run([uv, "venv", "--seed", "--python", args.python, venv])
        env = dict(os.environ, VIRTUAL_ENV=str(venv))
        # keep the pixi/conda environment's packages out of the venv
        env.pop("PYTHONPATH", None)
        env.pop("CONDA_PREFIX", None)
        # --no-cache / --reinstall: always the freshly built package, never a cached one
        run([uv, "pip", "install", "--no-cache", "--reinstall", "--python", py,
             to_install, *TEST_REQUIREMENTS, *args.extra], env=env)

        # run from outside the source tree: parallelproj_core must come from the venv
        check = (
            "import pathlib, sys, parallelproj_core as pp; "
            "f = pathlib.Path(pp.__file__).resolve(); "
            "print('parallelproj_core', pp.__version__, 'cuda_enabled =', pp.cuda_enabled, 'from', f); "
            f"sys.exit(0 if pathlib.Path({str(venv.resolve())!r}) in f.parents else 1)"
        )
        run([py, "-I", "-c", check], cwd=tmp, env=env)
        if args.require_cuda:
            gpu_check = (
                "import parallelproj_core as pp, cupy; "
                "assert pp.cuda_enabled == 1, 'not a CUDA build'; "
                "n = cupy.cuda.runtime.getDeviceCount(); assert n > 0, 'no GPU'; "
                # a CuPy kernel: fails here (once) if CuPy lacks the CUDA headers / NVRTC
                "assert float(cupy.arange(4, dtype=cupy.float32).sum()) == 6.0; "
                "print('CUDA build, GPUs visible:', n, cupy.cuda.runtime.getDeviceProperties(0)['name'])"
            )
            run([py, "-I", "-c", gpu_check], cwd=tmp, env=env)
        run([py, "-m", "pytest", "-p", "no:cacheprovider", "-q", REPO / "tests", *args.pytest_args],
            cwd=tmp, env=env)
    finally:
        if args.keep:
            print(f"venv kept in {venv}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nOK: {to_install.name} tested in a fresh venv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
