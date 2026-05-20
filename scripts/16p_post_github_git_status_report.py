import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import post_github_status_report  # noqa: E402


def main() -> None:
    completed = subprocess.run(["python", "-m", "pytest", "-q"], cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    first_line = completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else "pytest produced no stdout"
    status = f"`python -m pytest -q` exit code {completed.returncode}; {first_line}"
    post_github_status_report(test_result=status)
    print("Post-GitHub cleanup report written.")
    print(status)


if __name__ == "__main__":
    main()
