"""Language-neutral code graph that every downstream stage operates on.

Extraction is the only stage that knows about a particular language; it emits
these structures and nothing further in the pipeline needs to change to support
a new one.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Module:
    """One source file and the metrics that drive its landform."""

    path: str                 # repo-relative, e.g. "app/lib/billing.py"
    loc: int = 0              # lines that are neither blank nor comment-only
    defs: int = 0             # function and class definitions
    complexity: int = 0       # branch points; a cyclomatic proxy
    fan_in: int = 0           # distinct internal modules importing this one
    fan_out: int = 0          # distinct internal modules this one imports

    @property
    def parts(self) -> tuple[str, ...]:
        """Path split into tree components, used to build the package hierarchy."""
        return tuple(self.path.split("/"))

    @property
    def package(self) -> str:
        return "/".join(self.parts[:-1])

    @property
    def roughness(self) -> float:
        """Branch points per line: how dissected this module's terrain should be."""
        return self.complexity / max(self.loc, 1)


@dataclass
class CodeGraph:
    """Modules plus weighted directed edges between them."""

    modules: dict[str, Module] = field(default_factory=dict)
    edges: dict[tuple[str, str], int] = field(default_factory=dict)
    label: str = ""           # commit or snapshot identifier
    when: str = ""            # ISO date of the snapshot

    @property
    def total_loc(self) -> int:
        return sum(m.loc for m in self.modules.values())

    def add_edge(self, src: str, dst: str, weight: int = 1) -> None:
        if src == dst or src not in self.modules or dst not in self.modules:
            return
        self.edges[(src, dst)] = self.edges.get((src, dst), 0) + weight

    def compute_degrees(self) -> None:
        """Recount fan-in/fan-out from edges; height depends on fan-in."""
        for module in self.modules.values():
            module.fan_in = 0
            module.fan_out = 0
        for (src, dst) in self.edges:
            self.modules[src].fan_out += 1
            self.modules[dst].fan_in += 1

    def summary(self) -> dict:
        return {
            "modules": len(self.modules),
            "edges": len(self.edges),
            "loc": self.total_loc,
            "label": self.label,
            "when": self.when,
        }
