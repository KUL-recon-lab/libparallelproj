"""Switch pyproject.toml between the PyPI wheel variants of parallelproj_core.

All three distributions install the same module ``parallelproj_core`` (issue #78):

==========  ==========================  =============================================
variant     distribution (project.name) build
==========  ==========================  =============================================
cpu         parallelproj-core           OpenMP (the committed pyproject.toml)
cuda12      parallelproj-core-cuda12    CUDA >= 12.8, static cudart, Linux x86_64 only
cuda13      parallelproj-core-cuda13    CUDA 13, static cudart, Linux x86_64 only
==========  ==========================  =============================================

The script rewrites, in place:

- ``project.name`` (all variants ship LICENSE and THIRD_PARTY_NOTICES, which
  covers nanobind and, for the CUDA wheels, NVIDIA's CUDA runtime),
- ``tool.scikit-build.build-dir`` (one build dir per variant, so local CPU and CUDA
  builds don't share a CMake cache),
- the table ``[tool.scikit-build.cmake.define]`` (USE_CUDA,
  PARALLELPROJ_STATIC_CUDART, a fixed CMAKE_CUDA_ARCHITECTURES list),
- the table ``[tool.cibuildwheel.linux]`` (CUDA toolkit from NVIDIA's RHEL 8
  repository in the manylinux_2_28 image, ``auditwheel repair --exclude
  libcuda.so.1``, import check instead of the GPU tests).

Both tables must stay free of blank lines (a blank line ends them). The result is
validated with tomllib. Applying ``cpu`` to a CUDA variant restores the committed
file exactly.

Usage:
    python scripts/set_wheel_variant.py cuda12            # before uv build / cibuildwheel
    python scripts/set_wheel_variant.py cpu               # back to the committed file
    python scripts/set_wheel_variant.py cuda13 --file other/pyproject.toml
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VARIANTS = ("cpu", "cuda12", "cuda13")

# CMake syntax: "-real" = SASS only, no suffix = SASS + PTX. PTX of the newest
# architecture lets future GPUs JIT-compile the kernels.
# cu12 needs CUDA >= 12.8 (first version with sm_100 / sm_120). CUDA 13 dropped
# sm_50 ... sm_72 (Maxwell, Pascal, Volta).
CUDA_ARCHITECTURES = {
    "cuda12": "70-real;75-real;80-real;86-real;89-real;90-real;100-real;120",
    "cuda13": "75-real;80-real;86-real;89-real;90-real;100-real;120",
}
# CUDA toolkit installed in the manylinux_2_28 (AlmaLinux 8) image by cibuildwheel
CUDA_TOOLKIT = {"cuda12": "12.9", "cuda13": "13.0"}

CUDA_REPO = "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo"


def define_table(variant: str) -> str:
    lines = [
        "[tool.scikit-build.cmake.define]",
        'BUILD_LIBRARY = "ON"',
        'BUILD_PYTHON = "ON"',
        'BUILD_TESTS = "OFF"',
        'INSTALL_DEVEL = "OFF"',
    ]
    if variant == "cpu":
        lines.append('USE_CUDA = "OFF"')
    else:
        lines += [
            'USE_CUDA = "ON"',
            'PARALLELPROJ_STATIC_CUDART = "ON"',
            f'CMAKE_CUDA_ARCHITECTURES = "{CUDA_ARCHITECTURES[variant]}"',
        ]
    return "\n".join(lines) + "\n"


def cibuildwheel_linux_table(variant: str) -> str:
    lines = [
        "[tool.cibuildwheel.linux]",
    ]
    if variant == "cpu":
        # CPU: the architecture of the build machine (x86_64 or aarch64 runner)
        lines += [
            'archs = ["native"]',
            'manylinux-x86_64-image = "manylinux_2_28"',
            'manylinux-aarch64-image = "manylinux_2_28"',
        ]
    else:
        # CUDA: Linux x86_64 only
        lines += [
            'archs = ["x86_64"]',
            'manylinux-x86_64-image = "manylinux_2_28"',
        ]
    if variant != "cpu":
        ver = CUDA_TOOLKIT[variant]
        pkg = ver.replace(".", "-")
        cuda_home = f"/usr/local/cuda-{ver}"
        # nvcc + static/shared cudart + headers only (no driver, no libraries we don't use)
        lines += [
            "before-all = [",
            f'  "dnf config-manager --add-repo {CUDA_REPO}",',
            f'  "dnf install -y cuda-nvcc-{pkg} cuda-cudart-devel-{pkg}",',
            "]",
            f'environment = {{ CUDA_HOME = "{cuda_home}", CUDACXX = "{cuda_home}/bin/nvcc", '
            f'PATH = "{cuda_home}/bin:$PATH" }}',
            # libcuda.so.1 is the driver: never bundle it (cudart_static dlopens it anyway)
            'repair-wheel-command = "auditwheel repair --exclude libcuda.so.1 -w {dest_dir} {wheel}"',
            # no GPU on the build machines: the GPU tests skip themselves; check the build type
            'test-command = "python -c \\"import parallelproj_core as pp; assert pp.cuda_enabled == 1, pp.cuda_enabled\\" '
            '&& pytest -p no:cacheprovider -q {project}/tests"',
        ]
    return "\n".join(lines) + "\n"


def sub_once(pattern: str, repl: str, text: str, what: str) -> str:
    new, n = re.subn(pattern, lambda _: repl, text, flags=re.MULTILINE)
    if n != 1:
        sys.exit(f"set_wheel_variant: expected exactly one {what} in pyproject.toml, found {n}")
    return new


def replace_table(text: str, header: str, table: str) -> str:
    # from the header line up to (not including) the next blank line or end of file
    pattern = r"^" + re.escape(header) + r"\n(?:[^\n]+\n)*(?:[^\n]+\Z)?"
    return sub_once(pattern, table, text, header)


def apply(text: str, variant: str) -> str:
    """Return the pyproject.toml text for ``variant``."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    cuda = variant != "cpu"
    name = "parallelproj-core" + (f"-{variant}" if cuda else "")
    build_dir = f"build-wheel/{variant}-{{wheel_tag}}" if cuda else "build-wheel/{wheel_tag}"

    text = sub_once(r'^name = "[^"]*"$', f'name = "{name}"', text, "project.name")
    text = sub_once(r'^build-dir = "[^"]*"$', f'build-dir = "{build_dir}"', text,
                    "tool.scikit-build.build-dir")
    text = replace_table(text, "[tool.scikit-build.cmake.define]", define_table(variant))
    text = replace_table(text, "[tool.cibuildwheel.linux]", cibuildwheel_linux_table(variant))

    # validate
    data = tomllib.loads(text)
    assert data["project"]["name"] == name
    assert "THIRD_PARTY_NOTICES" in data["project"]["license-files"]
    defines = data["tool"]["scikit-build"]["cmake"]["define"]
    assert defines["USE_CUDA"] == ("ON" if cuda else "OFF")
    assert defines.get("PARALLELPROJ_STATIC_CUDART", "OFF") == ("ON" if cuda else "OFF")
    assert ("repair-wheel-command" in data["tool"]["cibuildwheel"]["linux"]) == cuda
    return text


def variant_of(text: str) -> str:
    name = tomllib.loads(text)["project"]["name"]
    return {"parallelproj-core": "cpu"}.get(name, name.removeprefix("parallelproj-core-"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--file", type=Path, default=REPO / "pyproject.toml", help="pyproject.toml to rewrite")
    args = parser.parse_args()

    old = args.file.read_text()
    new = apply(old, args.variant)
    args.file.write_text(new)
    print(f"{args.file}: {variant_of(old)} -> {args.variant} ({'unchanged' if new == old else 'rewritten'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
