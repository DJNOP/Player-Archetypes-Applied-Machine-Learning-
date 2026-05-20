from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from lxml import etree, html


BIG5_LEAGUE = "Big 5 European Leagues Combined"
DEFAULT_FBREF_LEAGUES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "FRA-Ligue 1",
    "GER-Bundesliga",
    "ITA-Serie A",
]
DEFAULT_FBREF_SEASONS = [
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
]
PLAYER_STAT_TYPES = [
    "standard",
    "shooting",
    "passing",
    "passing_types",
    "goal_shot_creation",
    "defense",
    "possession",
    "playing_time",
    "misc",
]

SOCCERDATA_NATIVE_PLAYER_STAT_TYPES = {
    "standard",
    "shooting",
    "playing_time",
    "misc",
    "keeper",
}
STAT_TYPE_CODE = {
    "standard": "standard",
    "shooting": "shooting",
    "passing": "passing",
    "passing_types": "passing_types",
    "goal_shot_creation": "gca",
    "defense": "defense",
    "possession": "possession",
    "playing_time": "playing_time",
    "misc": "misc",
}
STAT_TYPE_PAGE = {
    "standard": "stats",
    "shooting": "shooting",
    "passing": "passing",
    "passing_types": "passing_types",
    "goal_shot_creation": "gca",
    "defense": "defense",
    "possession": "possession",
    "playing_time": "playingtime",
    "misc": "misc",
}
STAT_TYPE_PREFIX = {
    "standard": "standard",
    "shooting": "shooting",
    "passing": "passing",
    "passing_types": "passing_types",
    "goal_shot_creation": "gca",
    "defense": "defense",
    "possession": "possession",
    "playing_time": "playing_time",
    "misc": "misc",
}

MERGE_KEYS = ["league", "season", "team", "player"]
METADATA_COLUMNS = ["league", "season", "team", "player", "nation", "pos", "age", "born"]


def make_fbref_reader(
    seasons: list[str] | None,
    cache_dir: Path,
    force: bool = False,
    leagues: str | list[str] | None = None,
):
    try:
        import soccerdata as sd
    except ImportError as exc:
        raise ImportError(
            "soccerdata is not installed. Install requirements.txt to build FBref data."
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        return sd.FBref(
            leagues=leagues or BIG5_LEAGUE,
            seasons=seasons or DEFAULT_FBREF_SEASONS,
            no_cache=force,
            no_store=False,
            data_dir=cache_dir,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize soccerdata.FBref for leagues={leagues or BIG5_LEAGUE}. "
            f"Original error: {exc}"
        ) from exc


def read_player_stat_table(reader, stat_type: str) -> pd.DataFrame:
    if stat_type not in PLAYER_STAT_TYPES and stat_type != "keeper":
        raise ValueError(f"Unsupported FBref stat_type: {stat_type}")

    try:
        if stat_type in SOCCERDATA_NATIVE_PLAYER_STAT_TYPES:
            raw = reader.read_player_season_stats(stat_type=stat_type)
        else:
            raw = read_player_season_stats_manual(reader, stat_type)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read FBref player-season stat_type='{stat_type}'. "
            "This can happen if FBref blocks a request, the stat table changed, "
            f"or soccerdata cache is stale. Original error: {exc}"
        ) from exc

    if raw.empty:
        raise ValueError(f"FBref returned no rows for stat_type='{stat_type}'.")

    flat = flatten_fbref_columns(raw, stat_type=stat_type)
    if "partial_failures" in raw.attrs:
        flat.attrs["partial_failures"] = list(raw.attrs["partial_failures"])
    return flat


def read_player_season_stats_manual(reader, stat_type: str) -> pd.DataFrame:
    """Fallback parser for FBref player-season pages not exposed by soccerdata 1.9."""
    from soccerdata.fbref import (  # imported lazily to keep tests light
        BIG_FIVE_DICT,
        FBREF_API,
        TEAMNAME_REPLACEMENTS,
        _concat,
        _fix_nation_col,
        _parse_table,
        standardize_colnames,
    )

    stat_code = STAT_TYPE_CODE[stat_type]
    page = STAT_TYPE_PAGE[stat_type]
    filemask = "players_{}_{}_{}.html"
    seasons = reader.read_seasons()
    frames = []
    failures = []

    for (league_key, season_key), season in seasons.iterrows():
        big_five = league_key == BIG5_LEAGUE
        filepath = reader.data_dir / filemask.format(league_key, season_key, stat_code)
        url = (
            FBREF_API
            + "/".join(season.url.split("/")[:-1])
            + f"/{page}"
            + ("/players/" if big_five else "/")
            + season.url.split("/")[-1]
        )
        try:
            reader_obj = reader.get(url, filepath)
            tree = html.parse(reader_obj)
            for elem in tree.xpath("//td[@data-stat='comp_level']//span"):
                elem.getparent().remove(elem)
            html_table = _find_stat_table(tree, stat_code)
            if html_table is None:
                raise ValueError(f"No table with id stats_{stat_code} found at {url}")
            df_table = _parse_table(html_table)
            if big_five:
                if isinstance(df_table.columns, pd.MultiIndex) and "Comp" in set(
                    df_table.columns.get_level_values(1)
                ):
                    df_table[("Unnamed: league", "league")] = (
                        df_table.xs("Comp", axis=1, level=1).squeeze().map(BIG_FIVE_DICT)
                    )
                    df_table.drop("Comp", axis=1, level=1, inplace=True)
                else:
                    df_table[("Unnamed: league", "league")] = league_key
                df_table[("Unnamed: season", "season")] = season_key
            else:
                df_table[("Unnamed: league", "league")] = league_key
                df_table[("Unnamed: season", "season")] = season_key
            df_table = _fix_nation_col(df_table)
            frames.append(df_table)
        except Exception as exc:  # keep other season/league rows alive
            failures.append(f"{league_key}/{season_key}: {type(exc).__name__}: {exc}")

    if not frames:
        raise RuntimeError("; ".join(failures) if failures else f"No {stat_type} tables parsed.")

    df = _concat(frames, key=["league", "season"])
    df = _drop_column_if_present(df, "Matches")
    df = _drop_column_if_present(df, "Rk")
    df = df.rename(columns={"Squad": "team"})
    df = df.replace({"team": TEAMNAME_REPLACEMENTS})
    df = standardize_colnames(df, cols=["Player", "Nation", "Pos", "Age", "Born"])
    if "Player" in df.columns:
        df = df[df["Player"] != "Player"]
    if "player" in df.columns:
        df = df[df["player"] != "Player"]
    df = df.set_index(["league", "season", "team", "player"]).sort_index()
    if failures:
        df.attrs["partial_failures"] = failures
    return df


def flatten_fbref_columns(df: pd.DataFrame, stat_type: str | None = None) -> pd.DataFrame:
    source_attrs = dict(df.attrs)
    work = df.copy()
    if isinstance(work.index, pd.MultiIndex) or work.index.name is not None:
        work = work.reset_index()

    original_columns = [repr(column) for column in work.columns]
    base_columns = [_flatten_column(column) for column in work.columns]
    normalized_columns = [normalize_column_name(column) for column in base_columns]
    flat_columns = _dedupe_columns(normalized_columns)
    work.columns = flat_columns

    mapping_rows = []
    for original, base, flat in zip(original_columns, base_columns, flat_columns):
        mapping_rows.append(
            {
                "stat_type": stat_type or "",
                "original_column": original,
                "flattened_without_prefix": flat,
                "final_column": flat,
            }
        )

    if stat_type is not None:
        prefix = STAT_TYPE_PREFIX.get(stat_type, normalize_column_name(stat_type))
        renamed = {}
        for idx, column in enumerate(work.columns):
            if column in METADATA_COLUMNS:
                mapping_rows[idx]["final_column"] = column
                continue
            if column.startswith(f"{prefix}_"):
                renamed[column] = column
                mapping_rows[idx]["final_column"] = column
            else:
                renamed[column] = f"{prefix}_{column}"
                mapping_rows[idx]["final_column"] = f"{prefix}_{column}"
        work = work.rename(columns=renamed)

    work.attrs.update(source_attrs)
    work.attrs["column_mapping"] = pd.DataFrame(mapping_rows)
    return work


def merge_player_stat_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not tables:
        raise ValueError("No FBref stat tables were loaded.")
    if "standard" not in tables:
        raise ValueError("The standard FBref table is required as the merge base.")

    ordered = {"standard": tables["standard"]}
    ordered.update({name: table for name, table in tables.items() if name != "standard"})

    merged: pd.DataFrame | None = None
    for stat_type, table in ordered.items():
        missing_keys = [column for column in MERGE_KEYS if column not in table.columns]
        if missing_keys:
            raise ValueError(f"{stat_type} table missing merge keys: {missing_keys}")
        table = table.drop_duplicates(subset=MERGE_KEYS, keep="first").copy()
        table.attrs = {}

        if merged is None:
            merged = table.copy()
            merged.attrs = {}
            continue

        metadata_to_drop = [
            column
            for column in ["nation", "pos", "age", "born"]
            if column in table.columns and column in merged.columns
        ]
        merge_table = table.drop(columns=metadata_to_drop)
        merge_table.attrs = {}
        merged.attrs = {}
        merged = merged.merge(
            merge_table,
            on=MERGE_KEYS,
            how="left",
            validate="one_to_one",
        )

    if merged is None or merged.empty:
        raise ValueError("Merged FBref player-season table is empty.")
    return merged


def collect_column_mapping(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    mappings = []
    for stat_type, table in tables.items():
        mapping = table.attrs.get("column_mapping")
        if isinstance(mapping, pd.DataFrame):
            mappings.append(mapping.copy())
    if not mappings:
        return pd.DataFrame(
            columns=[
                "stat_type",
                "original_column",
                "flattened_without_prefix",
                "final_column",
            ]
        )
    return pd.concat(mappings, ignore_index=True)


def normalize_column_name(value: object) -> str:
    text = str(value).strip()
    text = text.replace("%", "pct")
    text = text.replace("+", "_plus_")
    text = text.replace("-", "_")
    text = text.replace("/", "_per_")
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_").lower()
    if not text:
        text = "unnamed"
    if text and text[0].isdigit():
        text = f"n_{text}"
    return text


def _flatten_column(column: object) -> str:
    if isinstance(column, tuple):
        parts = [str(part).strip() for part in column if str(part).strip() and str(part) != "nan"]
        return "_".join(parts)
    return str(column)


def _dedupe_columns(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for column in columns:
        if column not in seen:
            seen[column] = 0
            result.append(column)
            continue
        seen[column] += 1
        result.append(f"{column}_{seen[column]}")
    return result


def _find_stat_table(tree, stat_code: str):
    table_ids = [f"stats_{stat_code}"]
    for table_id in table_ids:
        matches = tree.xpath(f"//table[@id='{table_id}']")
        if matches:
            return matches[0]
    comments = tree.xpath(f"//comment()[contains(., 'stats_{stat_code}')]")
    parser = etree.HTMLParser(recover=True)
    for comment in comments:
        parsed = etree.fromstring(comment.text, parser)
        matches = parsed.xpath(f"//table[@id='stats_{stat_code}' or contains(@id, 'stats_{stat_code}')]")
        if matches:
            return matches[0]
    return None


def _drop_column_if_present(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        if label in set(df.columns.get_level_values(0)):
            return df.drop(label, axis=1, level=0)
        if label in set(df.columns.get_level_values(-1)):
            return df.drop(label, axis=1, level=-1)
        return df
    if label in df.columns:
        return df.drop(columns=[label])
    return df
