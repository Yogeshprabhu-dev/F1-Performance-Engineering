
from pathlib import Path
import yaml


ROOT = Path(__file__).resolve().parents[2]


def load_settings():
    config_path = ROOT / "config" / "settings.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_directories(settings):
    paths = settings["paths"]

    for path in paths.values():
        directory = ROOT / path
        directory.mkdir(parents=True, exist_ok=True)

    cache_path = ROOT / settings["fastf1"]["cache_path"]
    cache_path.mkdir(parents=True, exist_ok=True)
