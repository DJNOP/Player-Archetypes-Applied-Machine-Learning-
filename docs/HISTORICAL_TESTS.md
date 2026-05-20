# Historical Tests

The default GitHub test suite is `tests/core/`.

Run it with:

```bash
python -m pytest -q
```

Old phase-by-phase tests were moved to `tests/historical/` during local cleanup. That folder is ignored by Git and may not exist in a fresh clone.

Historical tests are preserved only for local archaeology. They can depend on old scripts, old outputs, and archived branch artifacts under `local_archive/`. They are not the default project-quality gate.
