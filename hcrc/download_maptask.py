#!/usr/bin/env python3
"""Download HCRC Map Task audio from https://groups.inf.ed.ac.uk/maptask/signals/dialogues/

Examples:
    python -m hcrc.download_maptask --list             # show all 128 dialogue files on the page
    python -m hcrc.download_maptask q1ec3 q2nc1        # download specific dialogues by ID
    python -m hcrc.download_maptask "q3ec*"            # download everything matching a pattern
    python -m hcrc.download_maptask --all              # download every file (several GB)
    python -m hcrc.download_maptask q1ec3 -o /some/dir # save somewhere else
"""

import argparse
import fnmatch
import re
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://groups.inf.ed.ac.uk/maptask/signals/dialogues/"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals"


def list_remote_files():
    with urllib.request.urlopen(BASE_URL) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    return sorted(set(re.findall(r'href="([^"?/][^"]*\.wav)"', html)))


def resolve(names, available):
    selected = []
    for name in names:
        # Allow "q1ec1" as shorthand for "q1ec1.mix.wav".
        pattern = name if name.endswith(".wav") else f"{name}.mix.wav"
        matches = fnmatch.filter(available, pattern)
        if not matches:
            print(f"warning: no file matches '{name}'", file=sys.stderr)
        selected.extend(m for m in matches if m not in selected)
    return selected


def download(filename, out_dir, overwrite):
    dest = out_dir / filename
    if dest.exists() and not overwrite:
        print(f"skip {filename} (already exists)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    # The Map Task server rejects Python-urllib's default user agent with 403.
    request = urllib.request.Request(
        BASE_URL + filename,
        headers={"User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )},
    )
    with urllib.request.urlopen(request) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 16):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{filename}: {done / total:6.1%} of {total / 1e6:.1f} MB", end="", flush=True)
    tmp.rename(dest)
    print(f"\r{filename}: done ({done / 1e6:.1f} MB)          ")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="dialogue IDs (q1ec1), filenames, or glob patterns (q2*)")
    parser.add_argument("--all", action="store_true", help="download every file on the page")
    parser.add_argument("--list", action="store_true", help="list available files and exit")
    parser.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--overwrite", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()

    available = list_remote_files()

    if args.list:
        print("\n".join(available))
        return
    if not args.all and not args.names:
        parser.error("give dialogue names/patterns, --all, or --list")

    selected = available if args.all else resolve(args.names, available)
    if not selected:
        sys.exit("nothing to download")

    args.out.mkdir(parents=True, exist_ok=True)
    for filename in selected:
        download(filename, args.out, args.overwrite)


if __name__ == "__main__":
    main()
