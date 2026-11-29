
from src.utils.file_manager import load_settings, ensure_directories
from src.utils.logger import setup_logger
from src.data_collection.fastf1_config import configure_fastf1


def main():
    logger = setup_logger()

    logger.info("Starting environment verification")

    settings = load_settings()
    logger.info("Settings loaded successfully")

    ensure_directories(settings)
    logger.info("Project directories verified")

    configure_fastf1()
    logger.info("FastF1 cache configured")

    logger.info("Environment configuration completed successfully")


if __name__ == "__main__":
    main()
