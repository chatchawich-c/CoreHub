"""Sync verified benchmark artifacts from CoreHub/artifacts/<spoke>/ to each spoke's docs/benchmarks/synced/."""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path


def main() -> None:
    eco = tomllib.loads(Path("ecosystem.toml").read_text(encoding="utf-8"))
    for name, info in eco["spokes"].items():
        src = Path("artifacts") / name
        spoke_root = Path(info["local_path"])
        if not src.exists() or not spoke_root.exists():
            print(f"SYNC_SKIP: {name}")
            continue
        dst = spoke_root / "docs" / "benchmarks" / "synced"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"SYNC_OK: {src} -> {dst}")


if __name__ == "__main__":
    main()
