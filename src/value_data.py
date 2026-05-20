from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DATA_DIR, DOCS_DIR, OUTPUTS_DIR


VALUE_OUTPUT_DIR = OUTPUTS_DIR / "value_efficiency"
VALUE_TABLES_DIR = VALUE_OUTPUT_DIR / "tables"
VALUE_FIGURES_DIR = VALUE_OUTPUT_DIR / "figures"
VALUE_REPORTS_DIR = VALUE_OUTPUT_DIR / "reports"
VALUE_DOCS_DIR = DOCS_DIR / "value_efficiency"
VALUE_EXTERNAL_DIR = DATA_DIR / "external" / "value_data"
VALUE_PROCESSED_DIR = DATA_DIR / "processed" / "value_data"


@dataclass(frozen=True)
class ValueInputSpec:
    dataset: str
    filename: str
    required_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    currency_columns: tuple[str, ...]
    duplicate_key: tuple[str, ...] = ("player", "team", "season")

    @property
    def path(self) -> Path:
        return VALUE_EXTERNAL_DIR / self.filename


MARKET_VALUE_SPEC = ValueInputSpec(
    dataset="market_value",
    filename="player_market_values.csv",
    required_columns=(
        "player",
        "team",
        "league",
        "season",
        "market_value",
        "market_value_currency",
        "source",
        "source_date",
    ),
    numeric_columns=("market_value",),
    currency_columns=("market_value_currency",),
)

SALARY_SPEC = ValueInputSpec(
    dataset="salary",
    filename="player_salaries.csv",
    required_columns=(
        "player",
        "team",
        "league",
        "season",
        "salary",
        "salary_currency",
        "salary_type",
        "source",
        "source_date",
    ),
    numeric_columns=("salary",),
    currency_columns=("salary_currency",),
)

SOFIFA_SPEC = ValueInputSpec(
    dataset="sofifa_attributes",
    filename="player_attributes_sofifa.csv",
    required_columns=(
        "player",
        "team",
        "league",
        "season",
        "position",
        "age",
        "height",
        "weight",
        "foot",
        "overall",
        "potential",
        "value",
        "wage",
        "source",
        "source_date",
    ),
    numeric_columns=("age", "height", "weight", "overall", "potential", "value", "wage"),
    currency_columns=(),
)

INPUT_SPECS = (MARKET_VALUE_SPEC, SALARY_SPEC, SOFIFA_SPEC)

CONVERSION_PATH = VALUE_EXTERNAL_DIR / "currency_conversion_table.csv"
CONVERSION_COLUMNS = ("currency", "target_currency", "conversion_rate", "conversion_date", "source")


def prepare_value_efficiency_dirs() -> None:
    for path in [VALUE_TABLES_DIR, VALUE_FIGURES_DIR, VALUE_REPORTS_DIR, VALUE_DOCS_DIR, VALUE_PROCESSED_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    VALUE_EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace(".", " ").replace("-", " ").replace("_", " ")
    return " ".join(text.split())


def extract_season_year(value: object) -> float:
    text = str(value)
    matches = re.findall(r"(?:19|20)\d{2}", text)
    if not matches:
        return np.nan
    return float(matches[0])


def parse_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def markdown_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No rows._"
    view = df.head(max_rows).fillna("")
    headers = list(view.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_Showing {max_rows} of {len(df)} rows._")
    return "\n".join(lines)


def ensure_templates() -> None:
    prepare_value_efficiency_dirs()
    for spec in INPUT_SPECS:
        if not spec.path.exists():
            pd.DataFrame(columns=list(spec.required_columns)).to_csv(spec.path, index=False)


def _empty_missingness_rows(spec: ValueInputSpec, status: str) -> list[dict[str, object]]:
    return [
        {
            "dataset": spec.dataset,
            "column": column,
            "missing_count": 0,
            "missing_pct": np.nan,
            "status": status,
        }
        for column in spec.required_columns
    ]


def validate_value_file(spec: ValueInputSpec) -> tuple[dict[str, object], list[dict[str, object]]]:
    if not spec.path.exists():
        row = {
            "dataset": spec.dataset,
            "path": spec.path.as_posix(),
            "exists": False,
            "status": "missing",
            "valid_columns": False,
            "analysis_ready": False,
            "row_count": 0,
            "missing_required_columns": "; ".join(spec.required_columns),
            "duplicate_key_rows": 0,
            "numeric_parse_failures": 0,
            "negative_value_rows": 0,
            "impossible_age_rows": 0,
            "missing_currency_rows": 0,
            "missing_source_rows": 0,
            "caveat": "File is missing. Populate the template with sourced data before running value-efficiency analysis.",
        }
        return row, _empty_missingness_rows(spec, "file_missing")

    try:
        df = pd.read_csv(spec.path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=list(spec.required_columns))
    missing_cols = [column for column in spec.required_columns if column not in df.columns]
    valid_columns = not missing_cols
    row_count = len(df)

    duplicate_rows = 0
    if valid_columns and row_count:
        duplicate_rows = int(df.duplicated(list(spec.duplicate_key), keep=False).sum())

    numeric_parse_failures = 0
    negative_rows = 0
    impossible_age_rows = 0
    if valid_columns and row_count:
        for column in spec.numeric_columns:
            numeric = parse_numeric(df[column])
            original_non_missing = df[column].notna() & df[column].astype(str).str.strip().ne("")
            numeric_parse_failures += int((original_non_missing & numeric.isna()).sum())
            if column in {"market_value", "salary", "value", "wage"}:
                negative_rows += int((numeric < 0).sum())
            if column == "age":
                impossible_age_rows += int(((numeric < 15) | (numeric > 55)).sum())

    missing_currency_rows = 0
    if valid_columns and row_count:
        for column in spec.currency_columns:
            missing_currency_rows += int(df[column].isna().sum() + df[column].astype(str).str.strip().eq("").sum())
    missing_source_rows = 0
    if "source" in df.columns and "source_date" in df.columns and row_count:
        missing_source_rows = int(
            df["source"].isna().sum()
            + df["source"].astype(str).str.strip().eq("").sum()
            + df["source_date"].isna().sum()
            + df["source_date"].astype(str).str.strip().eq("").sum()
        )

    if not valid_columns:
        status = "invalid_missing_columns"
        caveat = "Required columns are missing; no analysis will use this file."
    elif row_count == 0:
        status = "template_empty"
        caveat = "Template exists but contains no sourced rows."
    elif numeric_parse_failures or negative_rows or impossible_age_rows:
        status = "invalid_values_flagged"
        caveat = "Rows exist, but suspicious numeric values must be reviewed before conclusions."
    else:
        status = "ready"
        caveat = "File has required columns and can be used, subject to source/currency caveats."

    row = {
        "dataset": spec.dataset,
        "path": spec.path.as_posix(),
        "exists": True,
        "status": status,
        "valid_columns": valid_columns,
        "analysis_ready": valid_columns and row_count > 0 and status in {"ready", "invalid_values_flagged"},
        "row_count": row_count,
        "missing_required_columns": "; ".join(missing_cols),
        "duplicate_key_rows": duplicate_rows,
        "numeric_parse_failures": numeric_parse_failures,
        "negative_value_rows": negative_rows,
        "impossible_age_rows": impossible_age_rows,
        "missing_currency_rows": missing_currency_rows,
        "missing_source_rows": missing_source_rows,
        "caveat": caveat,
    }

    missingness_rows: list[dict[str, object]] = []
    columns = list(spec.required_columns) if valid_columns else list(spec.required_columns)
    for column in columns:
        if column in df.columns and row_count:
            missing_count = int(df[column].isna().sum() + df[column].astype(str).str.strip().eq("").sum())
            missing_pct = missing_count / row_count
        elif column in df.columns:
            missing_count = 0
            missing_pct = np.nan
        else:
            missing_count = row_count
            missing_pct = 1.0 if row_count else np.nan
        missingness_rows.append(
            {
                "dataset": spec.dataset,
                "column": column,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "status": status,
            }
        )
    return row, missingness_rows


def validate_all_value_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_templates()
    rows: list[dict[str, object]] = []
    missingness: list[dict[str, object]] = []
    for spec in INPUT_SPECS:
        row, miss = validate_value_file(spec)
        rows.append(row)
        missingness.extend(miss)
    return pd.DataFrame(rows), pd.DataFrame(missingness)


def read_valid_input(spec: ValueInputSpec) -> pd.DataFrame:
    if not spec.path.exists():
        return pd.DataFrame(columns=list(spec.required_columns))
    df = pd.read_csv(spec.path)
    missing = [column for column in spec.required_columns if column not in df.columns]
    if missing:
        return pd.DataFrame(columns=list(spec.required_columns))
    return df.copy()


def load_currency_conversion() -> tuple[pd.DataFrame, str]:
    if not CONVERSION_PATH.exists():
        return pd.DataFrame(columns=CONVERSION_COLUMNS), "missing"
    table = pd.read_csv(CONVERSION_PATH)
    missing = [column for column in CONVERSION_COLUMNS if column not in table.columns]
    if missing:
        return pd.DataFrame(columns=CONVERSION_COLUMNS), f"invalid_missing_columns: {'; '.join(missing)}"
    table = table.copy()
    table["conversion_rate"] = parse_numeric(table["conversion_rate"])
    table["currency_norm"] = table["currency"].map(normalize_text)
    return table, "ready"


def clean_value_dataframe(spec: ValueInputSpec, conversion: pd.DataFrame | None = None) -> pd.DataFrame:
    df = read_valid_input(spec)
    for column in spec.required_columns:
        if column not in df.columns:
            df[column] = pd.NA
    df = df[list(dict.fromkeys(list(spec.required_columns) + [column for column in df.columns if column not in spec.required_columns]))].copy()
    df["value_dataset"] = spec.dataset
    df["normalized_player"] = df["player"].map(normalize_text)
    df["normalized_team"] = df["team"].map(normalize_text)
    df["normalized_league"] = df["league"].map(normalize_text)
    df["season_year"] = df["season"].map(extract_season_year)
    for column in spec.numeric_columns:
        df[column] = parse_numeric(df[column])

    if conversion is not None and not conversion.empty:
        if spec.dataset == "market_value" and "market_value_currency" in df.columns:
            df["market_value_converted"] = np.nan
            df["target_currency"] = pd.NA
            for idx, row in df.iterrows():
                cur = normalize_text(row.get("market_value_currency", ""))
                match = conversion[conversion["currency_norm"].eq(cur)]
                if not match.empty and pd.notna(row.get("market_value")):
                    rate = float(match.iloc[0]["conversion_rate"])
                    df.loc[idx, "market_value_converted"] = float(row["market_value"]) * rate
                    df.loc[idx, "target_currency"] = match.iloc[0]["target_currency"]
        if spec.dataset == "salary" and "salary_currency" in df.columns:
            df["salary_converted"] = np.nan
            df["target_currency"] = pd.NA
            for idx, row in df.iterrows():
                cur = normalize_text(row.get("salary_currency", ""))
                match = conversion[conversion["currency_norm"].eq(cur)]
                if not match.empty and pd.notna(row.get("salary")):
                    rate = float(match.iloc[0]["conversion_rate"])
                    df.loc[idx, "salary_converted"] = float(row["salary"]) * rate
                    df.loc[idx, "target_currency"] = match.iloc[0]["target_currency"]
    return df


def safe_divide(numerator: pd.Series | float, denominator: pd.Series | float) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        result = num / den
    if isinstance(result, pd.Series):
        result = result.replace([np.inf, -np.inf], np.nan)
    return result


def no_forbidden_columns(columns: Iterable[str]) -> bool:
    blocked = ("betting", "odds", "bookmaker", "wager")
    return not any(any(token in str(column).lower() for token in blocked) for column in columns)
