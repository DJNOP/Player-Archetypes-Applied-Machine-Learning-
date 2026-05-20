# Historical Tests

The old phase-by-phase regression tests were moved to `tests/historical/`.

The default GitHub test suite is intentionally smaller:

```bash
python -m pytest -q
```

It runs `tests/core/` and checks the frozen Wyscout row count, frozen archetype count, stable RF LOGO R2, final plot package, Git ignore policy, and README wording.

Historical tests are preserved for local archaeology. They may require artifacts and scripts now stored under `local_archive/`.
