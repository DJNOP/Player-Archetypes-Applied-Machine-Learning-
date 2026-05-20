import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pre_github_cleanup import parse_apply_arg, write_output_cleanup_plan  # noqa: E402


def main() -> None:
    args = parse_apply_arg("Plan or apply output cleanup for a GitHub-ready repository.")
    plan = write_output_cleanup_plan(apply=args.apply)
    moved = int(plan["applied"].iloc[0]) if not plan.empty else 0
    print(f"Output cleanup plan written with {len(plan)} rows.")
    print("Apply mode used." if moved else "Safe default: no output folders moved.")


if __name__ == "__main__":
    main()
