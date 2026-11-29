"""Check that the same configurations swept on two machines reached the same final state.

Each side is a comma-separated list of tar archives of run folders (manifest.json files),
each optionally followed by ``@TEXT`` to keep only members whose path contains TEXT. Runs
are keyed by root seed and policy settings, and the final digests of keys present on both
sides must be equal. Run identities include the sweep file's hash, so the same
configuration swept from two sweep files has two identities but the same final digest.
Exits non-zero on a mismatch.
"""

import argparse
import json
import tarfile
from collections.abc import Sequence


def digests(spec: str) -> dict[tuple[int, str], str]:
    found: dict[tuple[int, str], str] = {}
    for item in spec.split(","):
        path, _, only = item.partition("@")
        with tarfile.open(path) as tar:
            for member in tar.getmembers():
                if not member.isfile() or not member.name.endswith("/manifest.json"):
                    continue
                if only not in member.name:
                    continue
                stream = tar.extractfile(member)
                assert stream is not None
                manifest = json.load(stream)
                config = manifest["configuration"]
                key = (config["root_seed"], json.dumps(config["policy"], sort_keys=True))
                if key in found and found[key] != manifest["final_digest"]:
                    raise ValueError(f"{path}: two runs of seed {key[0]} differ")
                found[key] = manifest["final_digest"]
    return found


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="Archives of one machine's runs")
    parser.add_argument("second", help="Archives of the other machine's runs")
    args = parser.parse_args(argv)
    a, b = digests(args.first), digests(args.second)
    both = sorted(set(a) & set(b))
    bad = [key for key in both if a[key] != b[key]]
    print(f"{len(a)} and {len(b)} runs; {len(both)} configurations on both; {len(bad)} differ")
    if bad:
        raise SystemExit(f"Final digests differ for seeds {sorted({k[0] for k in bad})}")


if __name__ == "__main__":
    main()
