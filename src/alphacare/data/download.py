"""Fetch the public source files and refuse any file whose checksum is wrong."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

from alphacare.config import Config

log = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(config: Config) -> dict[str, Path]:
    source = config["source"]
    config.raw.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, spec in source["files"].items():
        target = config.raw / spec["name"]
        if not target.exists() or sha256(target) != spec["sha256"]:
            log.info("Downloading %s", spec["name"])
            partial = target.with_suffix(".part")
            urllib.request.urlretrieve(f"{source['base_url']}/{spec['name']}", partial)
            if (actual := sha256(partial)) != spec["sha256"]:
                partial.unlink()
                raise ValueError(f"{spec['name']} has checksum {actual}, not {spec['sha256']}")
            partial.replace(target)
        paths[key] = target
    return paths
