"""Download, verify and extract the public HeliosData archive into data/raw/helios.

The archive is pinned to one upstream commit and one SHA-256, so every member replays the
same bytes. Nothing under data/raw is committed. Source: S-Lab-System-Group/HeliosData,
licensed CC BY 4.0.
"""

import argparse
import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "159f0caeec16600b9b6017862952a36aae01c43f"
URL = f"https://github.com/S-Lab-System-Group/HeliosData/raw/{COMMIT}/data.zip"
EXPECTED_SHA256 = "3d22a5f6c0ae669e2fcbfe4200fa9c48664507bc397c677bad8f085222c032ac"
EXPECTED_BYTES = 36_437_672
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "helios"


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(archive: Path) -> None:
    """Download to a temporary file in the same folder, verify it, then rename it."""
    descriptor, temporary = tempfile.mkstemp(dir=archive.parent, suffix=".part")
    os.close(descriptor)
    partial = Path(temporary)
    try:
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        verify(partial)
        os.replace(partial, archive)
    finally:
        partial.unlink(missing_ok=True)


def verify(path: Path) -> None:
    size = path.stat().st_size
    digest = sha256_of(path)
    if size != EXPECTED_BYTES or digest != EXPECTED_SHA256:
        raise SystemExit(
            f"{path} does not match the pinned archive: {size} bytes, SHA-256 {digest}. "
            "Delete it and download again."
        )


def extract(archive: Path) -> None:
    root = DEST.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (DEST / member.filename).resolve()
            if not target.is_relative_to(root):
                raise SystemExit(f"Refusing unsafe path in archive: {member.filename}")
        bundle.extractall(DEST)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download again even if present")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / "data.zip"
    if args.force or not archive.exists():
        download(archive)
    verify(archive)
    extract(archive)
    print(f"Verified SHA-256 {EXPECTED_SHA256}")
    print(f"Extracted to {DEST}")


if __name__ == "__main__":
    main()
