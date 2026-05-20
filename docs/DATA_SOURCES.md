# Data Sources

## StatsBomb Open Data

Phase 1 uses StatsBomb Open Data through the Python package `statsbombpy`.

Current competition:

- Competition: FIFA World Cup
- Season: 2022

The pipeline caches downloaded open-data responses locally in:

- `data/raw/statsbomb_open_data/`

Raw cached files are ignored by version control.

## Excluded Data

Betting odds and gambling-related data are not used in this project.

## Optional Wyscout Metadata

Phase 1.5 adds support for a local Wyscout player metadata file:

- `data/external/wyscout_players.json`

This file is not required for the current StatsBomb pipeline. If added later, it can provide player metadata such as birth date, preferred foot, height, weight, nationality/passport area, role, and team ids.

Wyscout metadata is not automatically merged into StatsBomb features because StatsBomb player ids and Wyscout `wyId` values are different systems. Name-match candidates can be generated for manual review, but fuzzy matches should not be trusted without checking.

## Wyscout Public Event Dataset

Phase 1.6 adds the public Wyscout soccer match event dataset by Pappalardo et al. as the preferred source for the historical player-archetype dataset.

Direct Figshare files used by `scripts/00_download_wyscout_public.py`:

- Players JSON: `https://ndownloader.figshare.com/files/15073721`
- Teams JSON: `https://ndownloader.figshare.com/files/15073697`
- Matches zip: `https://ndownloader.figshare.com/files/14464622`
- Events zip: `https://ndownloader.figshare.com/files/14464685`

Local storage:

- Downloaded/extracted source files: `data/external/wyscout/`
- Processed feature files: `data/processed/wyscout/`

Available competitions after download:

- England
- European_Championship
- France
- Germany
- Italy
- Spain
- World_Cup

The initial Wyscout feature table uses England by default because it is available and gives a full domestic season.
