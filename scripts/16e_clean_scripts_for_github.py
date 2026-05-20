import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import parse_apply_arg, write_script_cleanup_plan  # noqa: E402


def main() -> None:
    args = parse_apply_arg("Plan or apply script cleanup for a GitHub-ready repository.")
    plan = write_script_cleanup_plan(apply=args.apply)
    print(f"Script cleanup plan written with {len(plan)} rows.")
    print("Apply mode used." if args.apply else "Safe default: no scripts moved.")


if __name__ == "__main__":
    main()
