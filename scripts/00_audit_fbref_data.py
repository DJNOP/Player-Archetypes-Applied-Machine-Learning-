import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DOCS_DIR,
    FBREF_PLAYER_SEASON_FEATURES_PATH,
    LATEST_TABLES_DIR,
)


def main() -> None:
    if not FBREF_PLAYER_SEASON_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing FBref feature table: {FBREF_PLAYER_SEASON_FEATURES_PATH}. "
            "Run python scripts/01d_build_fbref_player_season_features.py first."
        )

    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FBREF_PLAYER_SEASON_FEATURES_PATH)
    audit = build_audit_table(df)
    audit.to_csv(LATEST_TABLES_DIR / "fbref_data_audit.csv", index=False)
    write_report(df, audit)

    print("FBref data audit complete.\n")
    print(f"Rows: {len(df)}")
    print(f"Unique players: {df['player'].nunique() if 'player' in df.columns else 'unknown'}")
    print(f"Seasons: {sorted(df['season'].dropna().astype(str).unique()) if 'season' in df.columns else []}")
    print(f"Leagues: {df['league'].nunique() if 'league' in df.columns else 'unknown'}")
    print(f"Teams: {df['team'].nunique() if 'team' in df.columns else 'unknown'}")
    if "minutes" in df.columns:
        print("Minutes distribution:")
        print(df["minutes"].describe().to_string())
    print(f"Saved: {LATEST_TABLES_DIR / 'fbref_data_audit.csv'}")
    print(f"Saved: {DOCS_DIR / 'FBREF_DATA_AUDIT.md'}")


def build_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    categories = {
        "defensive": ["tkl", "int", "block", "clr", "aerial"],
        "passing": ["pass", "cmp", "att", "prgp", "ppa", "xag", "kp"],
        "attacking": ["sh", "sot", "xg", "gls", "sca", "gca", "ast"],
        "possession": ["touch", "carry", "take", "prgc", "att_pen"],
    }
    rows = []
    for column in df.columns:
        lower = column.lower()
        category = "other"
        for name, tokens in categories.items():
            if any(token in lower for token in tokens):
                category = name
                break
        rows.append(
            {
                "column": column,
                "category": category,
                "missing_count": int(df[column].isna().sum()),
                "missing_pct": round(float(df[column].isna().mean() * 100), 2),
                "unique_non_missing": int(df[column].nunique(dropna=True)),
                "has_usable_values": bool(df[column].notna().sum() > 0 and df[column].nunique(dropna=True) > 1),
            }
        )
    return pd.DataFrame(rows).sort_values(["category", "column"])


def write_report(df: pd.DataFrame, audit: pd.DataFrame) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    minutes_summary = (
        df["minutes"].describe().to_string() if "minutes" in df.columns else "minutes unavailable"
    )
    report = f"""# FBref Data Audit

## Scope

- Rows: {len(df)}
- Unique players: {df['player'].nunique() if 'player' in df.columns else 'unknown'}
- Seasons: {', '.join(sorted(df['season'].dropna().astype(str).unique())) if 'season' in df.columns else 'unknown'}
- Leagues: {df['league'].nunique() if 'league' in df.columns else 'unknown'}
- Teams: {df['team'].nunique() if 'team' in df.columns else 'unknown'}

## Minutes Distribution

```text
{minutes_summary}
```

## Feature Groups

- Defensive feature columns: {count_category(audit, 'defensive')}
- Passing feature columns: {count_category(audit, 'passing')}
- Attacking feature columns: {count_category(audit, 'attacking')}
- Possession feature columns: {count_category(audit, 'possession')}

## Usable Non-Constant Columns

- Defensive usable columns: {count_usable_category(audit, 'defensive')}
- Passing usable columns: {count_usable_category(audit, 'passing')}
- Attacking usable columns: {count_usable_category(audit, 'attacking')}
- Possession usable columns: {count_usable_category(audit, 'possession')}

## Notes

FBref gives aggregate player-season statistics across many seasons. This is larger than the current Wyscout public event sample, but it is not raw event data. Use it for broader historical validation and clustering experiments, not as a direct row-level merge with Wyscout.

Detailed audit table: `outputs/latest/tables/fbref_data_audit.csv`.
"""
    (DOCS_DIR / "FBREF_DATA_AUDIT.md").write_text(report, encoding="utf-8")


def count_category(audit: pd.DataFrame, category: str) -> int:
    return int((audit["category"] == category).sum())


def count_usable_category(audit: pd.DataFrame, category: str) -> int:
    subset = audit[audit["category"] == category]
    return int(subset["has_usable_values"].fillna(False).sum())


if __name__ == "__main__":
    main()
