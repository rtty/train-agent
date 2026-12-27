"""Load resources once at import time, independently of the working directory."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESOURCES = ROOT / "resources"
LANGUAGE = tomllib.loads((RESOURCES / "language.toml").read_text(encoding="utf-8"))
MESSAGES = tomllib.loads((RESOURCES / "messages.toml").read_text(encoding="utf-8"))
QUESTIONS: dict[str, str] = MESSAGES["questions"]
MODEL: dict[str, str] = MESSAGES["model"]
INSTRUCTION = (RESOURCES / "extraction.txt").read_text(encoding="utf-8").strip()
