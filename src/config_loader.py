"""Configuration loader for the Raspberry Pi Object Monitoring System."""

from pathlib import Path
from typing import Any, Dict
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration from disk and resolve relative paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        config: Dict[str, Any] = yaml.safe_load(handle) or {}
    config["_root_dir"] = str(path.resolve().parent.parent)
    return config
