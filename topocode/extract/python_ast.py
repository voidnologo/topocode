"""Python source analyzer: files in, CodeGraph out.

This is the only stage that knows Python. A new language needs an object with
the same `analyze(root, files)` signature and nothing downstream changes.
"""
from __future__ import annotations

import ast
import warnings
from pathlib import Path

from ..model import CodeGraph, Module

# AST nodes that introduce a branch, counted as a cyclomatic-complexity proxy.
BRANCH_NODES = (
    ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
    ast.With, ast.AsyncWith, ast.IfExp, ast.Assert, ast.match_case,
)
DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def dotted_name(rel_path: str) -> str:
    """Repo-relative path to the dotted module name Python would import it by."""
    stem = rel_path[:-3] if rel_path.endswith(".py") else rel_path
    if stem.endswith("/__init__"):
        stem = stem[: -len("/__init__")]
    return stem.replace("/", ".")


def docstring_lines(tree: ast.AST) -> set[int]:
    """Line numbers occupied by docstrings, so prose is not counted as code."""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        first = node.body[0] if getattr(node, "body", None) else None
        is_doc = (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                  and isinstance(first.value.value, str))
        if is_doc:
            lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return lines


def count_metrics(source: str, tree: ast.AST) -> tuple[int, int, int]:
    """Return (loc, defs, complexity) for one parsed module."""
    skip = docstring_lines(tree)
    loc = 0
    for number, text in enumerate(source.splitlines(), start=1):
        stripped = text.strip()
        if stripped and not stripped.startswith("#") and number not in skip:
            loc += 1

    defs = complexity = 0
    for node in ast.walk(tree):
        defs += isinstance(node, DEF_NODES)
        complexity += isinstance(node, BRANCH_NODES)
        if isinstance(node, ast.BoolOp):
            complexity += len(node.values) - 1
        if isinstance(node, ast.comprehension):
            complexity += 1 + len(node.ifs)
    return loc, defs, complexity


class ImportCollector(ast.NodeVisitor):
    """Collect (dotted target, symbol count) pairs for every import statement."""

    def __init__(self, own_package: str):
        self.own_package = own_package
        self.found: list[tuple[str, int]] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.found.append((alias.name, 1))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = node.module or ""
        if node.level:
            # Relative import: walk up from this module's own package.
            parts = self.own_package.split(".") if self.own_package else []
            upper = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
            base = ".".join([p for p in upper if p] + ([base] if base else []))
        # Record the package itself and each imported name, since `from pkg import
        # mod` may name a submodule rather than a symbol inside pkg.
        self.found.append((base, len(node.names)))
        for alias in node.names:
            self.found.append((f"{base}.{alias.name}" if base else alias.name, 1))


class PythonAnalyzer:
    name = "python"
    extensions = (".py",)

    def analyze(self, root: Path, files: list[str], min_loc: int = 0) -> CodeGraph:
        graph = CodeGraph()
        trees: dict[str, ast.AST] = {}

        for rel in files:
            parsed = self._parse(root / rel)
            if parsed is None:
                continue
            source, tree = parsed
            loc, defs, complexity = count_metrics(source, tree)
            if loc < min_loc:
                continue
            graph.modules[rel] = Module(path=rel, loc=loc, defs=defs, complexity=complexity)
            trees[rel] = tree

        index = {dotted_name(rel): rel for rel in graph.modules}
        for rel, tree in trees.items():
            self._link(graph, index, rel, tree)
        graph.compute_degrees()
        return graph

    @staticmethod
    def _parse(path: Path) -> tuple[str, ast.AST] | None:
        """Unparseable or unreadable files are skipped rather than failing a run."""
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
            with warnings.catch_warnings():
                # Older snapshots contain invalid escape sequences; compiling
                # them warns, and a long replay would print thousands of lines.
                warnings.simplefilter("ignore", SyntaxWarning)
                return source, ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            return None

    @staticmethod
    def _link(graph: CodeGraph, index: dict[str, str], rel: str, tree: ast.AST) -> None:
        collector = ImportCollector(dotted_name(rel).rsplit(".", 1)[0])
        collector.visit(tree)
        for target, weight in collector.found:
            hit = resolve(index, target)
            if hit:
                graph.add_edge(rel, hit, weight)


def resolve(index: dict[str, str], dotted: str) -> str | None:
    """Longest-prefix match of a dotted import against known internal modules.

    `from a.b.c import thing` may name module a.b.c, or a symbol inside a.b, so
    the longest match that exists wins.
    """
    parts = dotted.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in index:
            return index[candidate]
        parts.pop()
    return None
