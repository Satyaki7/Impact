"""Automated documentation quality check for ImpactTrace CI.

Checks:
1. All Python modules and functions/methods in `backend/impacttrace/` have non-empty
   docstrings with zero generic placeholder phrases.
2. All relative Markdown links in `README.md` and `docs/*.md` resolve to existing files,
   and no stale absolute developer paths (`C:\\RESEARCH`, `C:\\Users`) remain.
3. All documented `/api/v1/*` paths in `docs/API_ENDPOINTS.md` exist in the live
   FastAPI OpenAPI schema.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "backend" / "impacttrace"
DOCS_DIR = REPO_ROOT / "docs"

PLACEHOLDER_PHRASES = (
    "Input value for `",
    "Computed output value.",
    "Execute internal helper routine",
)
STALE_PATH_PATTERNS = (
    r"C:\\RESEARCH",
    r"C:/RESEARCH",
    r"C:\\Users",
    r"C:/Users",
)


def check_python_docstrings() -> list[str]:
    """Verify module/function docstring coverage and reject placeholder phrases."""
    errors: list[str] = []
    for path in sorted(PY_ROOT.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mod_doc = ast.get_docstring(tree)
        if not mod_doc or not mod_doc.strip():
            errors.append(f"[DOC] Missing module docstring: {rel}")

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ds = ast.get_docstring(node)
                if not ds or not ds.strip():
                    errors.append(f"[DOC] Missing docstring on `{node.name}` in {rel}:{node.lineno}")
                    continue
                for phrase in PLACEHOLDER_PHRASES:
                    if phrase in ds:
                        errors.append(
                            f"[DOC] Placeholder phrase '{phrase}' in `{node.name}` ({rel}:{node.lineno})"
                        )
    return errors


def check_markdown_docs() -> list[str]:
    """Verify relative links resolve on disk and no personal machine paths appear."""
    errors: list[str] = []
    md_files = [REPO_ROOT / "README.md", *sorted(DOCS_DIR.glob("*.md"))]
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")

    for md in md_files:
        if not md.exists():
            continue
        rel = md.relative_to(REPO_ROOT)
        text = md.read_text(encoding="utf-8")

        for pat in STALE_PATH_PATTERNS:
            if re.search(pat, text, re.IGNORECASE):
                errors.append(f"[MD] Stale local path matching `{pat}` in {rel}")

        for match in link_re.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                errors.append(f"[MD] Broken relative link `{target}` in {rel}")
    return errors


def check_openapi_parity() -> list[str]:
    """Verify `/api/v1/*` paths referenced in `docs/API_ENDPOINTS.md` exist in FastAPI OpenAPI."""
    sys.path.insert(0, str(REPO_ROOT / "backend"))
    from impacttrace.api.main import app

    openapi_paths = set(app.openapi().get("paths", {}).keys())
    api_doc = (DOCS_DIR / "API_ENDPOINTS.md").read_text(encoding="utf-8")
    errors: list[str] = []

    # Match headings like ### `GET /api/v1/health` or ### `POST /api/v1/profiles`
    route_re = re.compile(r"`(?:GET|POST|PUT|DELETE|PATCH)\s+(/api/v1/[^\s?`]+)")
    checked = 0
    for m in route_re.finditer(api_doc):
        route = m.group(1).rstrip("*")
        if route not in openapi_paths:
            errors.append(f"[API] Documented route `{route}` not found in FastAPI OpenAPI schema")
        checked += 1

    if checked == 0:
        errors.append("[API] No `/api/v1/*` routes found in docs/API_ENDPOINTS.md")
    return errors


def main() -> None:
    """Run all documentation checks and exit non-zero if any check fails."""
    errors: list[str] = []
    errors.extend(check_python_docstrings())
    errors.extend(check_markdown_docs())
    errors.extend(check_openapi_parity())

    if errors:
        print(f"Documentation check FAILED with {len(errors)} issue(s):")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print("Documentation check PASSED: 0 missing/placeholder docstrings, 0 broken links, OpenAPI verified.")


if __name__ == "__main__":
    main()
