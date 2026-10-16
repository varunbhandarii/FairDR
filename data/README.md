# Local data

`raw/` contains downloaded source archives and extracted traces, `interim/` contains
normalized jobs and calibrated event calendars, and `results/` contains run outputs.
Their contents are ignored by Git. No trace has been downloaded by the scaffold.

The Helios adapter owner supplies `scripts/fetch_helios.py`. Record the source URL,
license, archive SHA-256, extraction rules, and transformation parameters here when
that adapter is integrated. Do not invent a checksum before downloading the archive.
Helios data source: https://github.com/S-Lab-System-Group/HeliosData (CC BY 4.0).
