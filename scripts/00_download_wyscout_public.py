import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import WYSCOUT_EXTERNAL_DIR  # noqa: E402


try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tiny fallback for partial environments
    tqdm = None


DOWNLOADS = {
    "players": {
        "url": "https://ndownloader.figshare.com/files/15073721",
        "path": WYSCOUT_EXTERNAL_DIR / "players.json",
        "kind": "json",
    },
    "teams": {
        "url": "https://ndownloader.figshare.com/files/15073697",
        "path": WYSCOUT_EXTERNAL_DIR / "teams.json",
        "kind": "json",
    },
    "matches": {
        "url": "https://ndownloader.figshare.com/files/14464622",
        "path": WYSCOUT_EXTERNAL_DIR / "matches.zip",
        "kind": "zip",
        "extract_to": WYSCOUT_EXTERNAL_DIR / "matches",
    },
    "events": {
        "url": "https://ndownloader.figshare.com/files/14464685",
        "path": WYSCOUT_EXTERNAL_DIR / "events.zip",
        "kind": "zip",
        "extract_to": WYSCOUT_EXTERNAL_DIR / "events",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the public Wyscout soccer event dataset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload and re-extract files even if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    WYSCOUT_EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

    for name, item in DOWNLOADS.items():
        download_file(item["url"], item["path"], force=args.force)
        if item["kind"] == "zip":
            extract_zip(item["path"], item["extract_to"], force=args.force)

    print("\nWyscout public-data files present:")
    for path in list_present_files(WYSCOUT_EXTERNAL_DIR):
        print(f"- {path}")


def download_file(url: str, path: Path, force: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0 and not force:
        print(f"Skipping existing file: {path}")
        return

    print(f"Downloading {url} -> {path}")
    with urllib.request.urlopen(url) as response:
        total = int(response.headers.get("Content-Length", 0))
        progress = _make_progress(total, path.name)
        with path.open("wb") as file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                file.write(chunk)
                if progress is not None:
                    progress.update(len(chunk))
        if progress is not None:
            progress.close()

    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Download failed or produced an empty file: {path}")


def _make_progress(total: int, name: str):
    if tqdm is None:
        return None
    return tqdm(total=total if total > 0 else None, unit="B", unit_scale=True, desc=name)


def extract_zip(zip_path: Path, output_dir: Path, force: bool = False) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"Cannot extract missing zip file: {zip_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing_json = list(output_dir.glob("*.json"))
    if existing_json and not force:
        print(f"Skipping already extracted directory: {output_dir}")
        return

    print(f"Extracting {zip_path} -> {output_dir}")
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            destination = output_dir / member.filename
            resolved_destination = destination.resolve()
            if not str(resolved_destination).startswith(str(output_dir.resolve())):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
            archive.extract(member, output_dir)


def list_present_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path.relative_to(PROJECT_ROOT) for path in root.rglob("*") if path.is_file())


if __name__ == "__main__":
    main()

