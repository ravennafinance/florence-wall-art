"""Load the TOML settings. Every visual choice lives in config/ so Sam can tweak it."""
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def load(name: str = "project") -> dict:
    with open(ROOT / "config" / f"{name}.toml", "rb") as f:
        return tomllib.load(f)
