# Optional Visual Assets

Safe local asset convention:

- Player headshots: `data/external/visual_assets/player_headshots/`
- Team icons: `data/external/visual_assets/team_icons/`

No local player headshots or team icons were found, so plots fall back to text labels, team names, and role-coloured markers.

Do not scrape or auto-download web images for this project. If you add assets,
use clear filenames such as `lionel_messi.png` or `manchester_city.png`, keep a
license/source note separately, then rerun:

```bash
python scripts/15q_prepare_optional_visual_assets.py
python scripts/15m_create_named_player_report_plots.py
```

The current fallback is deliberate: text labels and coloured markers are safe,
clear, and reproducible.
