"""Google Colab support for the gallery examples (shared by docs/conf.py and
scripts/make_colab_notebooks.py).

- every example notebook starts with a setup cell (``setup_cell``): it installs
  parallelproj_core from PyPI if it is missing (``parallelproj-core-cuda12`` on an NVIDIA GPU
  runtime, ``parallelproj-core`` otherwise) and downloads the helper modules of the examples;
- CI (.github/workflows/colab_notebooks.yml) converts the examples to notebooks and publishes
  them to the branch ``colab-notebooks`` (folder ``main/`` for the main branch, ``vX.Y.Z/`` for
  release tags), from where Colab opens them;
- every example page of the docs links to its notebook (``colab_url``, "Open in Colab" badge).
"""

from __future__ import annotations

import os
import re

REPO = "KUL-recon-lab/libparallelproj"
NOTEBOOK_BRANCH = "colab-notebooks"
# helper modules imported by the examples (in docs/examples, next to the example folders)
HELPERS = ("utils.py", "gpu_utils.py")
# Python packages the examples need besides parallelproj_core, as (module, pip name);
# NumPy, matplotlib and PyTorch are preinstalled on Colab
EXTRA_REQUIREMENTS = (("array_api_compat", "array-api-compat"),)


def docs_ref() -> str:
    """git ref whose notebooks the docs being built should link to: the release tag for the
    docs of a release (Read the Docs "stable" / "vX.Y.Z"), otherwise main"""
    if os.environ.get("READTHEDOCS_VERSION_TYPE") == "tag":
        tag = os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "")
        if re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            return tag
    return "main"


def colab_url(ref: str, notebook: str) -> str:
    """Colab URL of a published notebook; notebook: path relative to the examples folder,
    e.g. "01_getting_started/01_non_tof_projection.ipynb\""""
    return f"https://colab.research.google.com/github/{REPO}/blob/{NOTEBOOK_BRANCH}/{ref}/{notebook}"


def setup_cell(ref: str, version: str | None = None, index_url: str | None = None) -> str:
    """source of the first notebook cell

    ref: git ref the helper modules are downloaded from (main or a release tag)
    version: pin parallelproj-core(-cuda12) to this version (release notebooks)
    index_url: install from this package index (e.g. TestPyPI, for testing)
    """
    pin = f"=={version}" if version else ""
    index_args = ""
    if index_url:
        index_args = f', "--index-url", "{index_url}", "--extra-index-url", "https://pypi.org/simple/"'
    extra = ", ".join(f'("{m}", "{p}")' for m, p in EXTRA_REQUIREMENTS)
    helpers = ", ".join(f'"{h}"' for h in HELPERS)
    return f'''\
# Setup, e.g. on Google Colab (Runtime -> Change runtime type -> GPU to run on a GPU):
# installs what is missing - parallelproj_core from PyPI (parallelproj-core-cuda12 if an
# NVIDIA GPU is available, otherwise parallelproj-core) - and downloads the helper modules
# used by the examples. See https://libparallelproj.readthedocs.io for other installations.
import importlib.util, os, shutil, subprocess, sys, urllib.request

_pkgs = [p for m, p in [{extra}] if importlib.util.find_spec(m) is None]
if importlib.util.find_spec("parallelproj_core") is None:
    _gpu = shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    _pkgs.append("parallelproj-core-cuda12{pin}" if _gpu else "parallelproj-core{pin}")
if _pkgs:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_pkgs{index_args}], check=True)
for _f in [{helpers}]:
    if not os.path.exists(_f):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/{REPO}/{ref}/docs/examples/" + _f, _f)
'''
