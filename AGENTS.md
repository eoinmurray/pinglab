Follow [the publishing instructions](README.md#publishing) and read [Pinglab compute instructions](notes/compute.md) for experiments and compute access.

Write at senior undergraduate level.

<!-- Demolab -->
For Demolab work, read `.demolab/AGENTS.md` and use `.demolab/` for platform paths.
To restore a missing installation or update Demolab, follow https://demolab.eoinmurray.info/AGENTS.md.
If the public guide is unavailable, use `uv run --no-project --python 3.12 ../demolab/demolab/tools/install.py` from the Pinglab root when the sibling checkout is available. Append `--update` for an upgrade.
Platform updates leave existing template instances alone. For an explicit template upgrade, preserve content and customisations and follow the migration rules in `../demolab/demolab/UPDATE.md` when available.
