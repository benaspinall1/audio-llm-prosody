"""Rebuild the standalone updated-top10-baselines-v1 Sol kit from this repo (stdlib only).

    python kits/updated-top10-baselines-v1/materialize_kit.py --out DIR [--archive kit.tar.gz]
                                                              [--verify-archive original/kit.tar.gz]

``kit/`` here holds only the files the kit added (``src/padded_kit/``,
``src/tests/test_padded_kit.py``, ``sol/``, ``smoke_ids_eval.txt``, ``README.md``)
plus its ``KIT_INFO.json`` and ``MANIFEST.sha256``. Every other kit file is read
from the git objects of the pinned commit (``KIT_INFO.json`` ``code_commit``):
the baselines/dialogue_data/hcrc code, data_loader/data_writer, the baseline
tests, and the HCRC moves, timed-units and corpus-resources XML. No audio or
other data is in the kit.

Writes ``DIR/updated-top10-baselines-v1-kit/`` and checks every file against
``MANIFEST.sha256``, so the result is byte-identical to the kit that was sent to
Sol. Exit status 1 on any mismatch.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE / "kit"
ROOT = "updated-top10-baselines-v1-kit"
PROVENANCE = ("KIT_INFO.json", "MANIFEST.sha256")
# The original kit tree was ``git archive`` output on Windows (core.autocrlf=true);
# its build turned these suffixes back to LF but left the XML/HTML with CRLF.
CRLF_SUFFIXES = (".xml", ".html")
EXECUTABLE_SUFFIXES = (".sh", ".sbatch")
TAR_MTIME = 1796688000  # what the original build stamped on every member


class KitError(RuntimeError):
    pass


def read_manifest(path):
    manifest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        manifest[name] = digest
    return manifest


def local_files():
    """Kit-added files tracked under kit/, LF line endings whatever the checkout did."""
    files = {}
    for path in sorted(KIT.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            files[path.relative_to(KIT).as_posix()] = path.read_bytes().replace(b"\r\n", b"\n")
    return files


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout


def git_blobs(repo, commit, names):
    """{name: bytes} for ``commit:name``, read through one ``git cat-file --batch``."""
    request = "".join(f"{commit}:{name}\n" for name in names).encode()
    out = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"], input=request,
                         capture_output=True, check=True).stdout
    blobs, pos = {}, 0
    for name in names:
        end = out.index(b"\n", pos)
        header = out[pos:end].decode()
        if header.endswith(" missing"):
            raise KitError(f"{commit}:{name} is not in the repository")
        size = int(header.split()[2])
        blobs[name] = out[end + 1:end + 1 + size]
        pos = end + 1 + size + 1
    return blobs


def build(repo):
    """{kit path: bytes} for the whole kit, plus a summary. Raises KitError on any mismatch."""
    local = local_files()
    missing = [name for name in PROVENANCE if name not in local]
    if missing:
        raise KitError(f"missing from {KIT}: {missing}")
    info = json.loads(local["KIT_INFO.json"])
    manifest = read_manifest(KIT / "MANIFEST.sha256")
    commit = info["code_commit"]
    tree = git(repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    if tree != info["code_tree"]:
        raise KitError(f"{commit} tree is {tree}, KIT_INFO says {info['code_tree']}")
    extra = sorted(set(local) - set(manifest) - set(PROVENANCE))
    if extra:
        raise KitError(f"files under kit/ that are not in MANIFEST.sha256: {extra}")
    from_git = sorted(name for name in manifest if name not in local)
    outside = [name for name in from_git if not name.startswith("src/")]
    if outside:
        raise KitError(f"kit files neither under kit/ nor in src/: {outside}")
    blobs = git_blobs(repo, commit, [name[len("src/"):] for name in from_git])
    files = {}
    for name in from_git:
        data = blobs[name[len("src/"):]]
        if name.endswith(CRLF_SUFFIXES):
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        files[name] = data
    for name in manifest:
        if name in local:
            files[name] = local[name]
    bad = sorted(name for name in manifest if hashlib.sha256(files[name]).hexdigest() != manifest[name])
    if bad:
        raise KitError(f"{len(bad)} files differ from MANIFEST.sha256: {bad[:10]}")
    if len(manifest) != info["files"]:
        raise KitError(f"MANIFEST.sha256 lists {len(manifest)} files, KIT_INFO says {info['files']}")
    for name in PROVENANCE:
        files[name] = local[name]
    summary = {"kit": info["kit"], "code_commit": commit, "code_tree": tree, "manifest_files": len(manifest),
               "from_git": len(from_git), "from_kit_dir": len(manifest) - len(from_git),
               "provenance_files": list(PROVENANCE), "manifest_mismatches": 0}
    return files, summary


def write_tree(files, out):
    target = out / ROOT
    if target.exists():
        raise KitError(f"{target} exists; choose a new --out")
    for name, data in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if name.endswith(EXECUTABLE_SUFFIXES):
            os.chmod(path, 0o755)
    return target


def write_archive(files, path):
    """Deterministic tar.gz (fixed member and gzip mtimes) with the original's layout."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tar:
        order = sorted(n for n in files if n not in PROVENANCE) + list(PROVENANCE)
        for name in order:
            data = files[name]
            item = tarfile.TarInfo(f"{ROOT}/{name}")
            item.size, item.mtime, item.uid, item.gid, item.uname, item.gname = len(data), TAR_MTIME, 0, 0, "", ""
            item.mode = 0o755 if name.endswith(EXECUTABLE_SUFFIXES) else 0o644
            tar.addfile(item, io.BytesIO(data))
    with open(path, "wb") as handle, gzip.GzipFile(filename="", mode="wb", fileobj=handle,
                                                  compresslevel=9, mtime=0) as gz:
        gz.write(raw.getvalue())
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    Path(f"{path}.sha256").write_bytes(f"{digest}  {Path(path).name}\n".encode())
    return digest


def compare_archive(files, path):
    """Member-by-member comparison with another kit archive (e.g. the one sent to Sol)."""
    theirs = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                name = member.name.split("/", 1)[1] if member.name.startswith(f"{ROOT}/") else member.name
                theirs[name] = tar.extractfile(member).read()
    return {"archive": Path(path).name, "members": len(theirs),
            "only_in_archive": sorted(set(theirs) - set(files)),
            "only_in_rebuild": sorted(set(files) - set(theirs)),
            "differing": sorted(n for n in set(files) & set(theirs) if files[n] != theirs[n])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="folder to write updated-top10-baselines-v1-kit/ into")
    parser.add_argument("--repo", type=Path, default=HERE, help="git checkout with the pinned commit (default: this one)")
    parser.add_argument("--archive", type=Path, help="also write this tar.gz (+ .sha256)")
    parser.add_argument("--verify-archive", type=Path, help="compare the rebuilt kit with an existing kit tar.gz")
    args = parser.parse_args(argv)
    try:
        files, summary = build(args.repo)
        if args.out:
            summary["kit_dir"] = write_tree(files, args.out).name
        if args.archive:
            summary["archive_sha256"] = write_archive(files, args.archive)
        if args.verify_archive:
            summary["verify_archive"] = compare_archive(files, args.verify_archive)
    except (KitError, OSError, subprocess.CalledProcessError) as error:
        detail = error.stderr.decode(errors="replace").strip() if isinstance(error, subprocess.CalledProcessError) \
            else str(error)
        if isinstance(error, FileNotFoundError) and os.name == "nt":
            detail += " (kit paths reach 120 characters below --out; on Windows use a shorter --out)"
        print(f"kit rebuild failed: {detail}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    check = summary.get("verify_archive")
    return 1 if check and (check["only_in_archive"] or check["only_in_rebuild"] or check["differing"]) else 0


if __name__ == "__main__":
    sys.exit(main())
