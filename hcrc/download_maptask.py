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
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://groups.inf.ed.ac.uk/maptask/signals/dialogues/"
PAUSE = 3.0  # seconds between downloads
RETRIES = 6
BACKOFF = 15.0  # seconds before the first retry; doubles each time (15s .. 8 min)
RETRY_CODES = {403, 429, 500, 502, 503, 504}
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals"
PAUSE = 5          # seconds between files
RETRIES = 6        # attempts per file
RETRY_WAIT = 30    # first retry wait in seconds, doubled each time
RETRY_CODES = {403, 429, 500, 502, 503, 504}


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
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    # The Map Task server rejects Python-urllib's default user agent with 403.
    request = urllib.request.Request(
        BASE_URL + filename,
        headers={"User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )},
    )
    # The server starts refusing (403/429/5xx) when files are fetched back to back,
    # so a refused or dropped download waits and tries again.
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length", 0))
                done = 0
                while chunk := resp.read(1 << 16):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r{filename}: {done / total:6.1%} of {total / 1e6:.1f} MB", end="", flush=True)
            if total and done != total:
                raise OSError(f"incomplete download: {done} of {total} bytes")
            break
        except (urllib.error.HTTPError, urllib.error.URLError, OSError) as error:
            code = getattr(error, "code", None)
            if code is not None and code not in RETRY_CODES or attempt == RETRIES:
                tmp.unlink(missing_ok=True)
                raise
            wait = RETRY_WAIT * 2 ** (attempt - 1)
            print(f"\n{filename}: {error}; retry {attempt}/{RETRIES - 1} in {wait}s", flush=True)
            time.sleep(wait)
    tmp.rename(dest)
    print(f"\r{filename}: done ({done / 1e6:.1f} MB)          ")
    return True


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
    failed = []
    for filename in selected:
        try:
            if download(filename, args.out, args.overwrite):
                time.sleep(PAUSE)
        except (urllib.error.URLError, OSError) as error:
            print(f"\n{filename}: FAILED ({error})", file=sys.stderr)
            failed.append(filename)
    if failed:
        sys.exit(f"{len(failed)} of {len(selected)} files failed; rerun the same command to retry them: "
                 + ", ".join(failed))


if __name__ == "__main__":
    main()
