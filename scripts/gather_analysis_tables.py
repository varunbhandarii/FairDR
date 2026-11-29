"""Collect the per-run tables of analysis archives into one folder per analysis.

Each SOURCE is a tar archive of analysis folders (as the analyses were archived on the
compute nodes, members ending in ``<NAME>/runs.csv``) or an analysis folder holding
runs.csv. OUT/<NAME>/runs.csv receives each analysis's table; tenants.csv is copied too for
the analyses named by --tenants (prefix match), which secondary_comparisons.py needs for the
largest tenant fair-share slowdown. When one name comes from several sources the copies
must be byte-identical. OUT/sources.csv lists each name, its row count, the first 16 hex
digits of its SHA-256 and its sources.
"""

import argparse
import hashlib
import tarfile
from collections.abc import Sequence
from pathlib import Path


def gather(
    sources: Sequence[Path], tenants: Sequence[str]
) -> tuple[dict[str, tuple[bytes, list[str]]], dict[str, bytes]]:
    found: dict[str, tuple[bytes, list[str]]] = {}
    extra: dict[str, bytes] = {}

    def add(name: str, data: bytes, source: str) -> None:
        if name in found:
            if found[name][0] != data:
                raise ValueError(f"{name}: {source} differs from {found[name][1][0]}")
            found[name][1].append(source)
        else:
            found[name] = (data, [source])

    for source in sources:
        if source.is_dir():
            add(source.name, (source / "runs.csv").read_bytes(), str(source))
            if source.name.startswith(tuple(tenants)) and (source / "tenants.csv").exists():
                extra[source.name] = (source / "tenants.csv").read_bytes()
            continue
        with tarfile.open(source) as tar:
            for member in tar.getmembers():
                parts = member.name.split("/")
                if not member.isfile() or len(parts) < 2:
                    continue
                stream = tar.extractfile(member)
                assert stream is not None
                if parts[-1] == "runs.csv":
                    add(parts[-2], stream.read(), str(source))
                elif parts[-1] == "tenants.csv" and parts[-2].startswith(tuple(tenants)):
                    extra[parts[-2]] = stream.read()
    return found, extra


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Output folder")
    parser.add_argument("sources", type=Path, nargs="+", help="Analysis archives or folders")
    parser.add_argument(
        "--tenants", nargs="*", default=["A-", "B"], help="Name prefixes that keep tenants.csv"
    )
    args = parser.parse_args(argv)
    try:
        found, extra = gather(args.sources, args.tenants)
    except (ValueError, OSError, tarfile.TarError) as error:
        parser.exit(2, f"Gathering refused: {error}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    lines = ["name,rows,sha256,sources"]
    for name in sorted(found):
        data, sources = found[name]
        (args.out / name).mkdir(exist_ok=True)
        (args.out / name / "runs.csv").write_bytes(data)
        if name in extra:
            (args.out / name / "tenants.csv").write_bytes(extra[name])
        digest = hashlib.sha256(data).hexdigest()[:16]
        lines.append(f"{name},{data.count(b'\n') - 1},{digest},{' '.join(sources)}")
    (args.out / "sources.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(found)} analyses gathered into {args.out}")


if __name__ == "__main__":
    main()
