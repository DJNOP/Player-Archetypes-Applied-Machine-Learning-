import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import final_git_readiness_after_cleanup  # noqa: E402


def main() -> None:
    report = final_git_readiness_after_cleanup()
    failures = int(report["status"].eq("fail").sum()) if not report.empty else 0
    print(f"Final Git readiness report written. Failing checks: {failures}.")


if __name__ == "__main__":
    main()
