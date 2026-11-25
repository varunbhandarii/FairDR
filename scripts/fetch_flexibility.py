"""Download and verify the Beyond Scalar Flexibility statistics into data/raw/alibaba-flexibility.

The sufficient-statistics table of the Alibaba cluster-trace-gpu-v2026 pod table, the server
inventory aggregate, the power-model configuration and the published results used for
validation are pinned to release v1.1.0 of meiyilutaustin/asi-trace-power (commit below) and
to one SHA-256 each. The release asset's digest is the one GitHub publishes for it and the
``input_agg_sha256`` recorded in the paper's provenance files. Nothing under data/raw is
committed. Code is MIT; derived data is CC BY-NC 4.0 with the trace's research-use terms.
"""

import argparse
import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RELEASE = "v1.1.0"
COMMIT = "bc39574d2c3c33d9d356c590a48db2e8dd2f96e1"
REPOSITORY = "https://github.com/meiyilutaustin/asi-trace-power"
RAW = f"https://raw.githubusercontent.com/meiyilutaustin/asi-trace-power/{COMMIT}"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "alibaba-flexibility"


@dataclass(frozen=True, slots=True)
class Pinned:
    name: str
    url: str
    size: int
    sha256: str


FILES = (
    Pinned(
        "pod_hourly_agg.parquet",
        f"{REPOSITORY}/releases/download/{RELEASE}/pod_hourly_agg.parquet",
        50_769_491,
        "46e99955d9c3db8cb2ad5c8ae8296a9fc00932f99a7ef4f5ab72212f966b85f7",
    ),
    Pinned(
        "server_hourly_agg.parquet",
        f"{RAW}/data/products/server_hourly_agg.parquet",
        493_644,
        "380d6fcb8eb4f9d6029682fe0b5a4e476a49874dbab2620fa65a8666b93fe3ee",
    ),
    Pinned(
        "fleet_hourly_power.parquet",
        f"{RAW}/data/products/fleet_hourly_power.parquet",
        243_765,
        "5b83cbc1a785038769210b388b2434686f2aa68ba0e19619d1ccefb43bc3795e",
    ),
    Pinned(
        "k_surface.parquet",
        f"{RAW}/data/products/k_surface.parquet",
        45_746,
        "cb5f82210d7717cbaf11b69cdd168a8bc7046876a37bc5c46ab2d5e0dc2bb670",
    ),
    Pinned(
        "power_curves.yaml",
        f"{RAW}/configs/power_curves.yaml",
        2_928,
        "72807f216fb8e305043393b39ed4ce7c9bde58b9ddd15376ec4884357233b526",
    ),
    Pinned(
        "capacity_grid.csv",
        f"{RAW}/results/a5_envelope/capacity_grid.csv",
        132_438,
        "fd71fe18de20cc42a78743180a1109f23fc629211eea569590b37bcfeba0ff2f",
    ),
    Pinned(
        "a1_load_summary.json",
        f"{RAW}/results/a1_load/summary.json",
        1_984,
        "0fa52eb94cda5f4579a8bca7f853a2f2e946746e4cc6d700f672dae0a712e5b1",
    ),
    Pinned(
        "a5_envelope_summary.json",
        f"{RAW}/results/a5_envelope/summary.json",
        2_148,
        "c70dac3ce02dadd6324a75f05f4360f06b779dce26e2ffa5a68a328e9f677fc3",
    ),
)


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path: Path, pinned: Pinned) -> None:
    size = path.stat().st_size
    digest = sha256_of(path)
    if size != pinned.size or digest != pinned.sha256:
        raise SystemExit(
            f"{path} does not match the pinned file: {size} bytes, SHA-256 {digest}. "
            "Delete it and download again."
        )


def download(pinned: Pinned, target: Path) -> None:
    """Download to a temporary file in the same folder, verify it, then rename it."""
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, suffix=".part")
    os.close(descriptor)
    partial = Path(temporary)
    try:
        print(f"Downloading {pinned.url}")
        with urllib.request.urlopen(pinned.url, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        verify(partial, pinned)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download again even if present")
    parser.add_argument("--dest", type=Path, default=DEST, help="Folder for the pinned files")
    args = parser.parse_args()
    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    for pinned in FILES:
        target = dest / pinned.name
        if args.force or not target.exists():
            download(pinned, target)
        verify(target, pinned)
        print(f"Verified {pinned.name} SHA-256 {pinned.sha256}")
    print(f"Release {RELEASE} (commit {COMMIT}) in {dest}")


if __name__ == "__main__":
    main()
