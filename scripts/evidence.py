"""Pack or restore portable, data-free experiment records, then re-audit them."""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

from analysis.components import decompose
from analysis.loss_case import examine
from analysis.noise_case import run_case
from analysis.seed_sensitivity import sensitivity
from audit import audit
from rsi.config import read_json, sha256_file, write_json
from scripts.policy_probe import probe

SUPPLEMENTS = {
    "probes": ("_policy", probe),
    "sensitivity": ("_sensitivity", sensitivity),
    "loss": ("_loss_probe", examine),
    "noise": ("_noise_probe", run_case),
    "components": ("_components", decompose),
}


def files(folder):
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if any(part.startswith((".", "tmp")) or part == "__pycache__" for part in rel.parts):
            continue
        if p.is_symlink():
            raise ValueError(f"Refusing symlink: {p}")
        if p.is_file() and p.suffix in {".json", ".jsonl", ".md", ".patch", ".yaml", ".py"}:
            yield p


def audited(paths, workers):
    if workers == 1:
        return [audit(path) for path in paths]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(audit, paths))


def pack(paths, output, enabled=(), workers=1):
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Duplicate experiment names")
    folders = {}
    reports = audited(paths, workers)
    for run in paths:
        folders[run.name] = run
        for key in enabled:
            name, check = SUPPLEMENTS[key]
            extra = run.parent / name / run.name
            if extra.is_dir():
                check(run, extra, verify=True)
                folders[name + "/" + run.name] = extra
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:xz", preset=6) as archive:
        for name, folder in folders.items():
            for p in files(folder):
                entry = tarfile.TarInfo(f"{name}/{p.relative_to(folder).as_posix()}")
                entry.size = p.stat().st_size
                entry.mode = 0o644
                with p.open("rb") as file:
                    archive.addfile(entry, file)
    manifest = {
        "sha256": sha256_file(output),
        "size": output.stat().st_size,
        "audits": reports,
        "seals": {
            run.name + "/" + key: sha256_file(run / key)
            for run in paths
            for key in ("summary.json", "final_test.json")
            if (run / key).exists()
        },
        **{
            key: [name for name in folders if name.startswith(prefix + "/")]
            for key, (prefix, _) in SUPPLEMENTS.items()
        },
    }
    write_json(output.with_suffix(".json"), manifest)
    print(f"{output}  {manifest['size']:,} bytes  {manifest['sha256']}")


def verify(folder, manifest, workers=1):
    paths = [folder / record["run"] for record in manifest["audits"]]
    for record, current in zip(manifest["audits"], audited(paths, workers), strict=True):
        if current != record:
            raise ValueError(f"Audit mismatch: {current}")
        print("Verified", current["run"], current["nodes"], "nodes")
    for key, (_, check) in SUPPLEMENTS.items():
        for rel in manifest.get(key, []):
            check(folder / Path(rel).name, folder / rel, verify=True)
    for rel, digest in manifest.get("seals", {}).items():
        if sha256_file(folder / rel) != digest:
            raise ValueError(f"Unexpected trial summary: {rel}")


def restore(archive, into, workers=1):
    manifest = read_json(archive.with_suffix(".json"))
    if archive.stat().st_size != manifest["size"] or sha256_file(archive) != manifest["sha256"]:
        raise ValueError("Evidence archive checksum mismatch")
    names = [item["run"] for item in manifest["audits"]]
    if any(Path(name).name != name or name in (".", "..", "") for name in names):
        raise ValueError("Invalid experiment name")
    for key, (prefix, _) in SUPPLEMENTS.items():
        if any(p not in {prefix + "/" + name for name in names} for p in manifest.get(key, [])):
            raise ValueError(f"Invalid {key} path")
    seals = {name + "/" + file for name in names for file in ("summary.json", "final_test.json")}
    if not set(manifest.get("seals", {})).issubset(seals):
        raise ValueError("Invalid summary paths")
    if into.exists():
        print("Destination exists. Verifying in place without overwriting.")
        verify(into, manifest, workers)
        return
    into.parent.mkdir(parents=True, exist_ok=True)
    allowed = set(names) | {name for name, _ in SUPPLEMENTS.values()}
    with tempfile.TemporaryDirectory(dir=into.parent) as tmp:
        tree = Path(tmp) / "records"
        total = 0
        with tarfile.open(archive, "r:xz") as tar:
            for member in tar:
                rel = PurePosixPath(member.name)
                total += member.size
                if (
                    not member.isfile()
                    or rel.is_absolute()
                    or ".." in rel.parts
                    or "\\" in member.name
                    or len(rel.parts) < 2
                    or rel.parts[0] not in allowed
                    or total > 2 * 1024**3
                    or member.size > 32 * 1024**2
                ):
                    raise ValueError("Invalid archive entry")
                p = tree / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, p.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        verify(tree, manifest, workers)
        tree.rename(into)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    a = commands.add_parser("pack")
    a.add_argument("runs", nargs="+", type=Path)
    a.add_argument("--output", type=Path, required=True)
    for key in SUPPLEMENTS:
        a.add_argument("--" + key, action="store_true")
    b = commands.add_parser("restore")
    b.add_argument("archive", type=Path)
    b.add_argument("--into", type=Path, required=True)
    for parser in (a, b):
        parser.add_argument("--workers", type=int, default=1, help="Parallel trace audits")
    args = ap.parse_args()
    if args.action == "pack":
        pack(
            args.runs, args.output, [key for key in SUPPLEMENTS if getattr(args, key)], args.workers
        )
    else:
        restore(args.archive, args.into, args.workers)


if __name__ == "__main__":
    main()
