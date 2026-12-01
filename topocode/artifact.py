"""Package a rendered history into a shareable, self-contained viewer.

The output is a directory holding one HTML page, its survey data and one image
per frame — ready to publish as an artifact or to serve from anywhere.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image

PLACEHOLDER = "/*__TOPOCODE_DATA__*/"
TEMPLATE = Path(__file__).parent / "viewer" / "index.html"


def encode_frame(source: Path, target: Path, width: int, quality: int) -> int:
    """Downscale one sheet to a web-sized WebP and return its byte size."""
    with Image.open(source) as sheet:
        scaled = sheet.convert("RGB").resize(
            (width, round(sheet.height * width / sheet.width)), Image.LANCZOS)
        scaled.save(target, "WEBP", quality=quality, method=5)
    return target.stat().st_size


def trim(frame: dict) -> dict:
    """Fields the viewer shows. Commit subjects, tickets and revision hashes are
    dropped here as well as at collection, so an older manifest cannot leak
    them into a page that gets shared."""
    return {
        "index": frame["index"], "date": frame["date"],
        "image": frame["image"], "modules": frame["modules"], "loc": frame["loc"],
        "gained": frame["gained"], "lost": frame["lost"],
        "commit_count": frame.get("commit_count", 0),
        "camera": frame.get("camera"),
        "headline": frame["headline"][:120],
        "events": frame["events"][:6],
        "note": frame.get("note", ""),
    }


def frame_name(frame: dict, taken: set[str]) -> str:
    """Stable per-survey filename.

    Named for the survey rather than its position, so inserting or dropping a
    survey does not silently repoint every packaged image at different ground.
    """
    stem = frame["date"]
    name = f"{stem}.webp"
    suffix = 2
    while name in taken:
        name = f"{stem}-{suffix}.webp"
        suffix += 1
    taken.add(name)
    return name


def build(manifest_path: Path, sheets_dir: Path, out_dir: Path, width: int = 2000,
          quality: int = 80, rebuild: bool = False) -> dict:
    manifest = json.loads(manifest_path.read_text())
    frames_dir = out_dir / "frames"
    if rebuild:
        shutil.rmtree(out_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    total = encoded = reused = 0
    prepared, taken, keep = [], set(), set()
    for frame in manifest["frames"]:
        name = frame_name(frame, taken)
        target = frames_dir / name
        source = sheets_dir / frame["sheet"]
        keep.add(name)

        if target.exists() and not _stale(source, target):
            reused += 1
            total += target.stat().st_size
        elif source.exists():
            total += encode_frame(source, target, width, quality)
            encoded += 1
        else:
            raise SystemExit(
                f"survey {frame['date']} has neither a rendered sheet nor a "
                f"packaged frame; re-run history for it")
        prepared.append(trim({**frame, "image": f"frames/{name}"}))

    for stale in frames_dir.glob("*.webp"):
        if stale.name not in keep:
            stale.unlink()

    payload = json.dumps({"project": manifest["project"], "frames": prepared},
                         separators=(",", ":"))
    # The <title> names the artifact wherever it is listed, so it carries the
    # project rather than the template's placeholder.
    name = manifest["project"].replace("-", " ").replace("_", " ").title()
    page = (TEMPLATE.read_text()
            .replace("<title>Code Topography</title>", f"<title>{name} Code Topography</title>")
            .replace(PLACEHOLDER, payload))
    (out_dir / "index.html").write_text(page)

    return {"frames": len(prepared), "encoded": encoded, "reused": reused,
            "images_bytes": total, "page_bytes": len(page.encode()),
            "out": str(out_dir)}


def _stale(source: Path, target: Path) -> bool:
    """A packaged frame needs redoing only if its sheet was rendered later."""
    return source.exists() and source.stat().st_mtime > target.stat().st_mtime
