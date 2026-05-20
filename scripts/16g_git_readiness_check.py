import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import git_readiness_check  # noqa: E402


def main() -> None:
    report = git_readiness_check()
    failed = int(report["status"].eq("fail").sum()) if not report.empty else 0
    print(f"Git readiness report written. Failing checks: {failed}.")


if __name__ == "__main__":
    main()
