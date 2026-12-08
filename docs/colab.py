"""Google Colab support for the gallery examples (shared by docs/conf.py and
scripts/make_colab_notebooks.py).

- every example notebook starts with a setup cell (``setup_cell``): it installs
  parallelproj_core from PyPI (``parallelproj-core-cuda12`` on an NVIDIA GPU runtime,
  ``parallelproj-core`` otherwise) in the version the notebook belongs to, and downloads the
  helper modules of the examples from the same git ref;
- CI (.github/workflows/colab_notebooks.yml) converts the examples to notebooks and publishes
  them to the branch ``colab-notebooks``, from where Colab opens them;
- every example page of the docs links to its notebook (``colab_url``, "Open in Colab" badge).

Which version (``notebook_target``) follows from the VERSION file of the commit, so the docs,
the downloadable notebooks and the Colab notebooks always agree:

- release version X.Y.Z (a release tag; Read the Docs "stable" / "vX.Y.Z"): notebooks in
  ``vX.Y.Z/``, helper modules from tag ``vX.Y.Z``, ``parallelproj-core(-cuda12)==X.Y.Z``;
- dev version X.Y.Z.devN (main; Read the Docs "latest"): notebooks in ``main/``, helper
  modules from ``main``, the newest release on PyPI (dev versions are never uploaded).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = "KUL-recon-lab/libparallelproj"
NOTEBOOK_BRANCH = "colab-notebooks"
PYPI = "https://pypi.org/simple/"
# helper modules imported by the examples (in docs/examples, next to the example folders)
HELPERS = ("utils.py", "gpu_utils.py")
# Python packages the examples need besides parallelproj_core (pip names); NumPy, matplotlib
# and PyTorch are preinstalled on Colab
EXTRA_REQUIREMENTS = (("array_api_compat", "array-api-compat"),)
VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"


def notebook_target(version: str | None = None) -> tuple[str, str | None]:
    """(git ref, pinned version) of the notebooks for a libparallelproj version (default: the
    VERSION file): ("vX.Y.Z", "X.Y.Z") for a release, ("main", None) for a dev version"""
    version = (version or VERSION_FILE.read_text()).strip()
    if re.fullmatch(r"\d+\.\d+\.\d+", version):
        return f"v{version}", version
    return "main", None


def colab_url(ref: str, notebook: str) -> str:
    """Colab URL of a published notebook; notebook: path relative to the examples folder,
    e.g. "01_getting_started/01_non_tof_projection.ipynb\""""
    return f"https://colab.research.google.com/github/{REPO}/blob/{NOTEBOOK_BRANCH}/{ref}/{notebook}"


def setup_cell(ref: str, version: str | None = None, index_url: str = PYPI, pre: bool = False) -> str:
    """source of the first notebook cell

    ref: git ref the helper modules are downloaded from (main or a release tag)
    version: install exactly this version (release notebooks); if it is not (yet) on the index,
        the newest release is installed instead, with a note. None: newest release.
    index_url: package index (default PyPI; e.g. TestPyPI for testing the notebooks)
    pre: allow pre-releases (only for testing with dev versions on TestPyPI)
    """
    index = ["--index-url", index_url]
    if index_url != PYPI:  # dependencies (array-api-compat) are on PyPI
        index += ["--extra-index-url", PYPI]
    if pre:
        index.append("--pre")
    extra = ", ".join(repr(p) for m, p in EXTRA_REQUIREMENTS)
    extra_modules = ", ".join(repr(m) for m, p in EXTRA_REQUIREMENTS)
    return f'''\
# Setup, e.g. on Google Colab (Runtime -> Change runtime type -> GPU to run on a GPU):
# installs parallelproj_core from PyPI - parallelproj-core-cuda12 if an NVIDIA GPU is
# available, otherwise parallelproj-core - in the version of this notebook, and downloads the
# helper modules of the examples. Other installation options (conda-forge, pip):
# https://libparallelproj.readthedocs.io
import importlib.util, os, shutil, subprocess, sys, urllib.request

VERSION = {version!r}  # version of this notebook (None: newest release)
PIP = [sys.executable, "-m", "pip", "install", "-q", *{index!r}]


def installed_version():  # version of an installed parallelproj_core (without importing it here)
    r = subprocess.run([sys.executable, "-c", "import parallelproj_core as p; print(p.__version__)"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


gpu = shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
package = "parallelproj-core-cuda12" if gpu else "parallelproj-core"
have = installed_version()
if have is None or (VERSION and have != VERSION):
    if VERSION and subprocess.run([*PIP, f"{{package}}=={{VERSION}}"], capture_output=True).returncode != 0:
        print(f"NOTE: {{package}} {{VERSION}} is not available on PyPI (yet). Installing the newest release "
              "instead - the example may differ from it.")
        VERSION = None
    if not VERSION and subprocess.run([*PIP, "--upgrade", package]).returncode != 0:
        raise RuntimeError(f"{{package}} could not be installed from PyPI (pip output above). Other installation "
                           "options: https://libparallelproj.readthedocs.io")
missing = [p for m, p in zip([{extra_modules}], [{extra}]) if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([*PIP, *missing], check=True)
for f in {list(HELPERS)!r}:
    if not os.path.exists(f):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/{REPO}/{ref}/docs/examples/" + f, f)
print(f"parallelproj_core {{installed_version()}} ({{'GPU' if gpu else 'CPU'}} runtime)")
'''
