import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "bank-additional-full.csv.zip"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Bank Marketing ML experiments.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to bank-additional-full.csv.zip",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Folder where results will be saved.",
    )
    parser.add_argument(
        "--run-hyperopt",
        action="store_true",
        help="Enable Hyperopt tuning for XGBoost.",
    )
    parser.add_argument(
        "--save-shap",
        action="store_true",
        help="Export SHAP summary bar plot for best XGBoost model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        csv_path=args.data,
        output_dir=args.output_dir,
        run_hyperopt=args.run_hyperopt,
        save_shap=args.save_shap,
    )


if __name__ == "__main__":
    main()
