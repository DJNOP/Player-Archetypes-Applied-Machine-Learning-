from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path


PROTECTED_RELATIVE_PARTS = {
    ("data", "raw"),
    ("data", "external"),
    ("data", "processed"),
}


def clean_latest_outputs(
    project_root: Path,
    delete: bool = False,
    timestamp: str | None = None,
) -> list[str]:
    project_root = Path(project_root)
    latest_dir = project_root / "outputs" / "latest"
    archive_dir = project_root / "outputs" / "archive"
    table_dir = latest_dir / "tables"
    figure_dir = latest_dir / "figures"
    report_dir = latest_dir / "reports"

    for path in [table_dir, figure_dir, report_dir]:
        path.mkdir(parents=True, exist_ok=True)

    actions: list[str] = []
    existing_items = [item for item in latest_dir.iterdir() if item.name not in {"tables", "figures", "reports"}]
    existing_items.extend(_children(table_dir))
    existing_items.extend(_children(figure_dir))
    existing_items.extend(_children(report_dir))

    if not existing_items:
        actions.append(f"No existing latest outputs to {'delete' if delete else 'archive'}.")
    else:
        if delete:
            for item in existing_items:
                _assert_not_protected(project_root, item)
                _remove(item)
                actions.append(f"Deleted {item}")
        else:
            timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
            target_root = archive_dir / timestamp
            target_root.mkdir(parents=True, exist_ok=True)
            for item in existing_items:
                _assert_not_protected(project_root, item)
                relative = item.relative_to(latest_dir)
                target = target_root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(target))
                actions.append(f"Moved {item} -> {target}")

    for path in [table_dir, figure_dir, report_dir]:
        path.mkdir(parents=True, exist_ok=True)
        actions.append(f"Ensured {path}")

    return actions


def _children(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return [item for item in path.iterdir()]


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _assert_not_protected(project_root: Path, path: Path) -> None:
    resolved = path.resolve()
    relative = resolved.relative_to(project_root.resolve())
    parts = tuple(relative.parts[:2])
    if parts in PROTECTED_RELATIVE_PARTS:
        raise ValueError(f"Refusing to clean protected data path: {path}")
