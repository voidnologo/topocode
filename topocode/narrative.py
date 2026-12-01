"""What happened between two surveys, in words.

The terrain shows that something changed; the log says what. Everything here is
derived from the shape of the code — a package appearing, a package losing half
its lines — and stays at that level. Commit subjects, ticket references and
revision hashes are deliberately not carried into the log: the map is for
reading the shape of a codebase over time, not for reconstructing who changed
what on which day.
"""
from __future__ import annotations

from .atlas import Atlas

def package_of(path: str, depth: int = 2) -> str:
    """The directory a module belongs to. A filename is never a package."""
    folders = path.split("/")[:-1]
    return "/".join(folders[:depth]) if folders else "(root)"


def _arrivals(deltas: dict[str, int], atlas: Atlas, stamp: str) -> list[tuple[str, int, int]]:
    """Packages whose first module landed in this window, with their size."""
    born: dict[str, list[int]] = {}
    for path, delta in deltas.items():
        node = atlas.nodes.get(path)
        if delta > 0 and node and node.first_seen == stamp:
            born.setdefault(package_of(path), []).append(delta)
    fresh = []
    for name, sizes in born.items():
        package = atlas.nodes.get(name)
        if package and package.first_seen == stamp and (len(sizes) >= 2 or sum(sizes) >= 400):
            fresh.append((name, len(sizes), sum(sizes)))
    return sorted(fresh, key=lambda item: -item[2])


def structural_events(deltas: dict[str, int], atlas: Atlas, stamp: str,
                      limit: int = 6) -> list[str]:
    """Landform-scale changes: new country first, then the biggest gains and losses."""
    events: list[str] = []
    new_packages = _arrivals(deltas, atlas, stamp)
    for name, count, lines in new_packages[:2]:
        plural = "module" if count == 1 else "modules"
        events.append(f"{name} appears — {count} {plural}, {lines:,} lines")

    named = {name for name, _, _ in new_packages}
    totals: dict[str, int] = {}
    for path, delta in deltas.items():
        key = package_of(path)
        totals[key] = totals.get(key, 0) + delta

    for name, delta in sorted(totals.items(), key=lambda kv: -abs(kv[1])):
        if len(events) >= limit or abs(delta) < 500 or name in named:
            continue
        verb = "grows" if delta > 0 else "loses"
        events.append(f"{name} {verb} {abs(delta):,} lines")
    return events


def shape_note(census: dict, deltas: dict[str, int]) -> str:
    """One aggregate line about where the period's work landed."""
    touched = {package_of(path) for path in deltas}
    net = census.get("gained", 0) - census.get("lost", 0)
    if not touched:
        return "No measurable change in the mapped source."
    direction = "net growth" if net > 0 else "net reduction" if net < 0 else "level"
    return (f"{len(touched)} package{'s' if len(touched) != 1 else ''} changed, "
            f"{direction} of {abs(net):,} lines")


def summarize(events: list[str], census: dict) -> str:
    """One line for the scrubber, preferring a structural fact over a total."""
    if events:
        return events[0]
    net = census.get("gained", 0) - census.get("lost", 0)
    return f"{net:+,} lines across {census.get('modules', 0):,} modules"
