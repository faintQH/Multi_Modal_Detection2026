"""Audit a results.zip and print a compact JSON summary.

Usage: python scripts/audit_zip.py runs/pred/final/results.zip [expected_stems.txt]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmd.submission import audit_zip  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    zip_path = Path(sys.argv[1])
    expected = None
    if len(sys.argv) > 2:
        arg = Path(sys.argv[2])
        if arg.is_dir():
            ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
            expected = sorted(p.stem for p in arg.iterdir() if p.is_file() and p.suffix.lower() in ext)
        else:
            expected = [Path(x.strip()).stem for x in arg.read_text(encoding="utf-8").splitlines() if x.strip()]
    res = audit_zip(zip_path, expected_stems=expected)
    compact = {k: v for k, v in res.items() if k != "bad_lines"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    print(f"bad_lines: {len(res['bad_lines'])}")
    for item in res["bad_lines"][:5]:
        print("  ", item)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
