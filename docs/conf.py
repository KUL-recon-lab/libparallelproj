# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import re
import sys
from sphinx_gallery.sorting import FileNameSortKey

# Anchor all build-directory paths to conf.py's own location so sphinx-build
# can be invoked from any working directory (e.g. the project root on RTD).
# The CMake build directory with the Doxygen XML and the parallelproj_core module
# (default: docs/_build_doxygen, CMake preset "docs"). LIBPARALLELPROJ_DOCS_BUILD_DIR
# selects another one, e.g. docs/_build_doxygen_cuda13 (CUDA build, `pixi run docs-gpu`);
# relative paths are relative to the repository root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BUILD_DOXYGEN = os.path.join(
    _REPO_ROOT, os.environ.get("LIBPARALLELPROJ_DOCS_BUILD_DIR", os.path.join("docs", "_build_doxygen"))
)

# Add the build directory to the path so we can import the Python module
sys.path.insert(0, _BUILD_DOXYGEN)
# Helper modules of the gallery examples (utils.py, gpu_utils.py) live in docs/examples,
# the examples themselves in its subdirectories: make the helpers importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples"))
# Google Colab support of the examples (docs/colab.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colab  # noqa: E402

# notebooks of this docs version, from the VERSION file: vX.Y.Z (release, pinned to X.Y.Z)
# or main (dev version, newest release); see docs/colab.py
_COLAB_REF, _COLAB_VERSION = colab.notebook_target()

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "libparallelproj"
# copyright = "2026, parallelproj team"
# author = "parallelproj team"


def _resolve_release() -> str:
    # single source of truth: the VERSION file at the repo root
    version_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION"
    )
    if os.path.exists(version_file):
        with open(version_file, encoding="utf-8") as handle:
            version = handle.read().strip()
        if version:
            return version

    return "0.0.0-unknown"


release = _resolve_release()

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "breathe",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.bibtex",
    "sphinx_gallery.gen_gallery",
    "sphinx_design",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "_build_doxygen*", "Thumbs.db", ".DS_Store", "examples/README.rst"]
bibtex_bibfiles = ["refs.bib"]

sphinx_gallery_conf = {
    "examples_dirs": ["examples"],
    "gallery_dirs": ["auto_examples"],
    # examples are executed when the docs are built, except those with "gpu" in the
    # file name (no GPU on the docs build servers): they are shown without output.
    # BUILD_ALL_EXAMPLES=1 (set by `pixi run docs-gpu`) executes all of them.
    "filename_pattern": (r"[\\/]\d{2,3}_[^\\/]*\.py$" if os.environ.get("BUILD_ALL_EXAMPLES") == "1"
                         else r"[\\/]\d{2,3}_(?![^\\/]*gpu)[^\\/]*\.py$"),
    "ignore_pattern": r"(^|[\\/])(gpu_)?utils\.py$",
    "plot_gallery": True,
    "within_subsection_order": FileNameSortKey,
    # the downloadable notebooks start with the setup cell of the Colab notebooks: installs
    # parallelproj_core from PyPI if it is missing and downloads the helper modules
    "first_notebook_cell": colab.setup_cell(_COLAB_REF, _COLAB_VERSION),
}


def _add_colab_badge(app, docname, source):
    """'Open in Colab' badge below the title of every example page; links to the notebook
    published by .github/workflows/colab_notebooks.yml (branch colab-notebooks)"""
    m = re.fullmatch(r"auto_examples/(\d+_\w+)/(\d{2,3}_\w+)", docname)
    if not m:
        return
    url = colab.colab_url(_COLAB_REF, f"{m.group(1)}/{m.group(2)}.ipynb")
    badge = (
        "\n.. raw:: html\n\n"
        f'    <p><a href="{url}" target="_blank" rel="noopener">'
        '<img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a></p>\n\n'
    )
    lines = source[0].split("\n")
    for i in range(1, len(lines)):  # the first title: a line underlined with "="
        if re.fullmatch(r"={3,}", lines[i]) and lines[i - 1].strip():
            lines.insert(i + 1, badge)
            source[0] = "\n".join(lines)
            return


def setup(app):
    app.connect("source-read", _add_colab_badge)

# -- Breathe configuration ---------------------------------------------------
breathe_projects = {"parallelproj": os.path.join(_BUILD_DOXYGEN, "docs", "xml")}
breathe_default_project = "parallelproj"

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_logo = "_static/logo.png"

# Theme options
html_theme_options = {
    "navigation_with_keys": True,
    "top_of_page_buttons": ["view", "edit"],
}

suppress_warnings = ["config.cache"]
