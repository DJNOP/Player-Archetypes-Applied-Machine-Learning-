import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import review_code_comments  # noqa: E402


def main() -> None:
    report = review_code_comments()
    flagged = int(report["recommendation"].eq("review").sum()) if not report.empty else 0
    print(f"Code comment review written. Files flagged for future manual review: {flagged}.")


if __name__ == "__main__":
    main()
