
import pandas as pd

from src.utils.file_manager import ROOT
from src.utils.logger import setup_logger
from src.visualization.telemetry_plots import (
    create_telemetry_plots
)


def main():
    logger = setup_logger("telemetry_visualization")

    comparison_file = (
        ROOT / "reports" / "comparisons"
        / "bahrain_2024_ver_vs_lec.csv"
    )

    output_dir = (
        ROOT / "reports" / "comparisons"
        / "plots"
    )

    logger.info("Loading driver comparison dataset")

    comparison = pd.read_csv(comparison_file)

    logger.info(
        "Loaded %s comparison points",
        len(comparison)
    )

    create_telemetry_plots(
        comparison,
        output_dir
    )

    logger.info("Visualization generation completed")


if __name__ == "__main__":
    main()
