# Local data

`raw/` holds downloaded source archives and extracted traces, `interim/` holds normalized
jobs and calibrated event calendars, and `results/` holds run outputs. Their contents are
ignored by Git.

## Helios trace

- Source: https://github.com/S-Lab-System-Group/HeliosData, licensed CC BY 4.0. Cite the
  Helios paper (Hu et al., SC'21) when using it.
- Pinned archive: `data.zip` at upstream commit `159f0caeec16600b9b6017862952a36aae01c43f`,
  36,437,672 bytes, SHA-256
  `3d22a5f6c0ae669e2fcbfe4200fa9c48664507bc397c677bad8f085222c032ac`.
- Fetch and verify: `uv run python scripts/fetch_helios.py`. The script refuses an archive
  whose size or checksum differs and extracts only paths inside `raw/helios/`.
- Profile: `notebooks/01_helios_profile.ipynb`, run with the `analysis` dependency group.
  It writes its tables to `interim/`.
- Drop and merge lists for Venus come from HeliosArtifact (MIT licence).
