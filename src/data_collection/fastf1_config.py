
import fastf1
from src.utils.file_manager import load_settings, ROOT


def configure_fastf1():
    settings = load_settings()

    cache_path = ROOT / settings["fastf1"]["cache_path"]
    cache_path.mkdir(parents=True, exist_ok=True)

    if settings["fastf1"]["cache_enabled"]:
        fastf1.Cache.configure(cache_dir=str(cache_path))

    return True
