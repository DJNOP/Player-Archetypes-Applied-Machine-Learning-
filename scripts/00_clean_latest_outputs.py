import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.output_cleaner import clean_latest_outputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean or archive outputs/latest.")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete old outputs/latest contents instead of archiving them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    actions = clean_latest_outputs(PROJECT_ROOT, delete=args.delete)
    print("Latest output cleanup complete.")
    for action in actions:
        print(f"- {action}")


if __name__ == "__main__":
    main()
