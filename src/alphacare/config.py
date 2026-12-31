"""Load the YAML settings and the project's folders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    root: Path
    settings: dict[str, Any]

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    def __getitem__(self, key: str) -> Any:
        return self.settings[key]


def load_config(path: Path | str = "configs/default.yaml", root: Path | None = None) -> Config:
    """Read settings. Folders sit next to `configs/` unless `root` says otherwise."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}. Run from the repository folder.")
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = {"seed", "source", "portfolio", "tests", "model", "pricing"} - set(settings)
    if missing:
        raise ValueError(f"Config is missing sections: {sorted(missing)}")
    return Config(root=root or path.parents[1], settings=settings)
