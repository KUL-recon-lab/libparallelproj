"""Convert the gallery examples (docs/examples) to Jupyter notebooks for Google Colab.

Uses sphinx-gallery's own converter (the same as the "Download Jupyter notebook" links of the
docs), with the Colab setup cell of docs/colab.py as first cell. The notebooks keep the
folder structure of the examples:

    docs/examples/01_getting_started/01_non_tof_projection.py
    -> <out>/01_getting_started/01_non_tof_projection.ipynb

CI (.github/workflows/colab_notebooks.yml) publishes them to the branch colab-notebooks,
from where the "Open in Colab" badges of the docs open them. By default, the git ref and the
pinned version follow from the VERSION file (docs/colab.py: notebook_target):
X.Y.Z -> <out-root>/vX.Y.Z (parallelproj-core==X.Y.Z), X.Y.Z.devN -> <out-root>/main
(newest release).

Usage:
    python scripts/make_colab_notebooks.py --out-root nb          # nb/main or nb/vX.Y.Z
    # test against TestPyPI (dev versions are pre-releases: --pre):
    python scripts/make_colab_notebooks.py --out-root /tmp/nb --ref <branch> --version 3.0.1.dev5 \\
        --index-url https://test.pypi.org/simple/ --pre

Needs sphinx-gallery (pixi run -e docs python scripts/make_colab_notebooks.py ...).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "docs" / "examples"
sys.path.insert(0, str(REPO / "docs"))
import colab  # noqa: E402

# the gallery examples (as in docs/conf.py: files named NN_*.py, not the helper modules)
EXAMPLE_PATTERN = re.compile(r"^\d{2,3}_.*\.py$")
DOCS = REPO / "docs"


def rst_title(lines: list[str], start: int = 0) -> str | None:
    """first section title (a line followed by an underline of = - ~ ^) from line start on"""
    for i in range(start, len(lines) - 1):
        if lines[i].strip() and re.fullmatch(r"([=\-~^\"'`#*+])\1{2,}", lines[i + 1].strip()):
            return lines[i].strip()
    return None


class RstToMarkdown:
    """Converts the reST that sphinx-gallery's notebook converter leaves in the markdown
    cells (roles, literals, links, indented math blocks, figures) to Markdown with links into
    the documentation of the matching version."""

    def __init__(self, docs_url: str, raw_url: str):
        self.docs_url = docs_url  # e.g. https://libparallelproj.readthedocs.io/en/latest
        self.raw_url = raw_url  # e.g. https://raw.githubusercontent.com/<repo>/<ref>/docs
        self.labels = {}  # label -> (url, title)
        for rst in DOCS.rglob("*.rst"):
            if "_build" in rst.parts or "auto_examples" in rst.parts:
                continue
            lines = rst.read_text().splitlines()
            page = rst.relative_to(DOCS).with_suffix(".html").as_posix()
            for i, line in enumerate(lines):
                m = re.fullmatch(r"\.\. _([\w-]+):", line.strip())
                if m:
                    self.labels[m.group(1)] = (f"{docs_url}/{page}#{m.group(1)}", rst_title(lines, i + 1))

    def doc(self, target: str) -> tuple[str, str]:
        path = target.lstrip("/")
        rst = DOCS / f"{path}.rst"
        title = rst_title(rst.read_text().splitlines()) if rst.exists() else None
        return f"{self.docs_url}/{path}.html", title or path

    def ref(self, label: str) -> tuple[str, str]:
        m = re.fullmatch(r"sphx_glr_auto_examples_(\d+_[a-z_]+?)_(\d+_\w+)\.py", label)
        if m:  # another gallery example
            sec, name = m.groups()
            src = DOCS / "examples" / sec / f"{name}.py"
            title = rst_title(src.read_text().split('"""')[1].splitlines()) if src.exists() else name
            return f"{self.docs_url}/auto_examples/{sec}/{name}.html", title
        return self.labels.get(label, (f"{self.docs_url}/search.html?q={label}", label))

    def __call__(self, md: str) -> str:
        def role(m):  # groups: 1 role, 2 content, 3 explicit title, 4 explicit target
            kind, text = m.group(1), m.group(2)
            title, target = (m.group(3), m.group(4)) if m.group(4) else (None, text)
            if kind == "math":
                return f"${text}$"
            if kind in ("doc", "ref"):
                url, default = self.doc(target) if kind == "doc" else self.ref(target)
                return f"[{title or default}]({url})"
            name = target.lstrip("~")
            if name.startswith("parallelproj_core"):  # Python API page of the docs
                return f"[`{name}`]({self.docs_url}/python_api.html#{name})"
            return f"`{name}`"

        md = re.sub(r":(\w+):`(([^`<]*?)\s*<([^`>]+)>|[^`]+)`",
                    role, md)
        md = re.sub(r"`([^`<]+?)\s*<(https?://[^>]+)>`__?", r"[\1](\2)", md)  # external links
        md = re.sub(r"(?<!`)``([^`]+?)``(?!`)", r"`\1`", md)  # inline literals (not code fences)
        md = self._math_blocks(md)
        md = self._figures(md)
        return md

    @staticmethod
    def _math_blocks(md: str) -> str:
        out, lines, i = [], md.split("\n"), 0
        while i < len(lines):
            m = re.fullmatch(r"(\s*)\.\. math::\s*", lines[i])
            if not m:
                out.append(lines[i])
                i += 1
                continue
            indent, body, i = m.group(1), [], i + 1
            while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > len(indent)):
                body.append(lines[i].strip())
                i += 1
            out.append(f"{indent}$$ " + " ".join(b for b in body if b) + " $$")
            out.append("")
        return "\n".join(out)

    def _figures(self, md: str) -> str:
        out, lines, i = [], md.split("\n"), 0
        while i < len(lines):
            m = re.fullmatch(r"(\s*)\.\. (?:figure|image):: (\S+)\s*", lines[i])
            if not m:
                out.append(lines[i])
                i += 1
                continue
            path, alt, caption, i = m.group(2), "", [], i + 1
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith(m.group(1) + " ")):
                s = lines[i].strip()
                if s.startswith(":alt:"):
                    alt = s[5:].strip()
                elif s and not s.startswith(":"):
                    caption.append(s)
                i += 1
            url = f"{self.raw_url}/{path.lstrip('/')}" if path.startswith("/") else path
            out += [f"![{alt}]({url})", ""] + ([f"*{' '.join(caption)}*", ""] if caption else [])
        return "\n".join(out)


# code only for the docs build / for running from the source tree: ignore blocks and
# sphinx-gallery config comments (e.g. "# sphinx_gallery_thumbnail_path = ...")
IGNORE_BLOCK = re.compile(r"^# sphinx_gallery_start_ignore\n.*?^# sphinx_gallery_end_ignore\n?"
                          r"|^# sphinx_gallery_\w+ = [^\n]*\n?", re.M | re.S)


def convert(src: Path, dst: Path, gallery_conf: dict, rst2md: RstToMarkdown) -> None:
    from sphinx_gallery.notebook import jupyter_notebook, save_notebook
    from sphinx_gallery.py_source_parser import split_code_and_text_blocks

    _, blocks = split_code_and_text_blocks(str(src))
    nb = jupyter_notebook(blocks, gallery_conf, str(dst.parent))
    for cell in nb["cells"][1:]:
        text = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if cell["cell_type"] == "code":
            # local path setup for running the examples from the source tree (not needed here)
            text = IGNORE_BLOCK.sub("", text).lstrip("\n")
        else:
            text = rst2md(text)
        cell["source"] = text
    # Colab: offer a GPU runtime when opening the notebook (the CPU works as well)
    nb["metadata"]["accelerator"] = "GPU"
    nb["metadata"]["colab"] = {"provenance": [], "gpuType": "T4"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_notebook(nb, str(dst))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", type=Path, required=True,
                        help="output root; the notebooks are written to <out-root>/<ref>")
    parser.add_argument("--ref", help="git ref of the helper modules (default: from VERSION)")
    parser.add_argument("--version", help="pinned version (default: from VERSION; 'none': newest release)")
    parser.add_argument("--index-url", default=colab.PYPI, help="package index (default: PyPI)")
    parser.add_argument("--pre", action="store_true", help="allow pre-releases (testing on TestPyPI)")
    args = parser.parse_args()

    ref, version = colab.notebook_target()
    ref = args.ref or ref
    if args.version:
        version = None if args.version == "none" else args.version
    out = args.out_root / ref
    print(f"notebooks for ref {ref}, parallelproj-core {'==' + version if version else 'newest release'}, "
          f"index {args.index_url}")

    from sphinx_gallery.gen_gallery import DEFAULT_GALLERY_CONF

    gallery_conf = copy.deepcopy(DEFAULT_GALLERY_CONF)
    gallery_conf["first_notebook_cell"] = colab.setup_cell(ref, version, args.index_url, args.pre)
    gallery_conf["src_dir"] = str(REPO / "docs")

    docs_version = "latest" if ref == "main" else ref
    rst2md = RstToMarkdown(f"https://libparallelproj.readthedocs.io/en/{docs_version}",
                           f"https://raw.githubusercontent.com/{colab.REPO}/{ref}/docs")

    sources = sorted(p for p in EXAMPLES.glob("*/*.py") if EXAMPLE_PATTERN.match(p.name))
    if not sources:
        sys.exit(f"no examples found in {EXAMPLES}")
    for src in sources:
        dst = out / src.relative_to(EXAMPLES).with_suffix(".ipynb")
        convert(src, dst, gallery_conf, rst2md)
        # sanity check: valid JSON, setup cell first
        nb = json.loads(dst.read_text())
        assert "parallelproj_core" in "".join(nb["cells"][0]["source"]), dst
        print(f"{src.relative_to(REPO)} -> {dst} ({len(nb['cells'])} cells)")
    print(f"\n{len(sources)} notebooks in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
