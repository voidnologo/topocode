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


def build(manifest_path: Path, sheets_dir: Path, out_dir: Path, width: int = 2000,
          quality: int = 80) -> dict:
    manifest = json.loads(manifest_path.read_text())
    frames_dir = out_dir / "frames"
    shutil.rmtree(out_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)

    total = 0
    prepared = []
    for frame in manifest["frames"]:
        name = f"{frame['index']:04d}.webp"
        total += encode_frame(sheets_dir / frame["sheet"], frames_dir / name, width, quality)
        prepared.append(trim({**frame, "image": f"frames/{name}"}))

    payload = json.dumps({"project": manifest["project"], "frames": prepared},
                         separators=(",", ":"))
    # The <title> names the artifact wherever it is listed, so it carries the
    # project rather than the template's placeholder.
    name = manifest["project"].replace("-", " ").replace("_", " ").title()
    page = (TEMPLATE.read_text()
            .replace("<title>Code Topography</title>", f"<title>{name} Code Topography</title>")
            .replace(PLACEHOLDER, payload))
    (out_dir / "index.html").write_text(page)

    return {"frames": len(prepared), "images_bytes": total,
            "page_bytes": len(page.encode()), "out": str(out_dir)}
