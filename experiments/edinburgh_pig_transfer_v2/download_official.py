"""Download the official gzip archive via validated, resumable HTTP ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
from pathlib import Path
import shutil
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from official_probe import OFFICIAL

TOTAL = 4412311721
BLOCK = 16 * 2**20


def fetch(index):
    start = index * BLOCK
    end = min(start + BLOCK, TOTAL) - 1
    requested_range = f"bytes={start}-{end}"
    for attempt in range(8):
        try:
            url = OFFICIAL if attempt % 2 == 0 else OFFICIAL + "&authuser=0"
            request = Request(url, headers={"Range": requested_range})
            with urlopen(request, timeout=35) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{TOTAL}":
                    raise ValueError(f"Invalid range response for {requested_range}: HTTP {response.status}, Content-Range {response.headers.get('Content-Range')}, type {response.headers.get_content_type()}")
                data = response.read()
                if len(data) != end - start + 1:
                    raise ValueError(f"Incomplete range {requested_range}")
                return index, data
        except (OSError, URLError, HTTPException, ValueError) as exc:
            if attempt == 7:
                raise
            print(f"Retry {index} attempt {attempt+2}: {exc}", flush=True)
            time.sleep(min(15, 2 ** attempt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    archive = args.output
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if archive.stat().st_size != TOTAL:
            raise ValueError("Existing archive has unexpected size")
        return
    partial = archive.with_name(archive.name + ".part")
    journal = archive.with_name(archive.name + ".ranges")
    if not partial.exists():
        if shutil.disk_usage(archive.parent).free < TOTAL + 128 * 2**20:
            raise OSError("Insufficient free space to preserve the complete official archive")
        with partial.open("xb") as out:
            out.truncate(TOTAL)
    if partial.stat().st_size != TOTAL:
        raise ValueError("Unexpected partial archive size")
    count = (TOTAL + BLOCK - 1) // BLOCK
    completed = set()
    with partial.open("r+b") as out:
        if journal.exists():
            for line in journal.read_text().splitlines():
                index_text, expected = line.split()
                index = int(index_text)
                if not 0 <= index < count:
                    raise ValueError("Range checkpoint outside archive")
                out.seek(index * BLOCK)
                data = out.read(min(BLOCK, TOTAL - index * BLOCK))
                if hashlib.sha256(data).hexdigest() == expected:
                    completed.add(index)
        remaining = [index for index in range(count) if index not in completed]
        print(f"Resuming with {len(completed)}/{count} verified ranges", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as workers, journal.open("a", encoding="ascii") as log:
            for first in range(0, len(remaining), args.workers * 2):
                for index, data in workers.map(fetch, remaining[first:first + args.workers * 2]):
                    out.seek(index * BLOCK)
                    out.write(data)
                    out.flush()
                    log.write(f"{index} {hashlib.sha256(data).hexdigest()}\n")
                    log.flush()
                    completed.add(index)
                    if len(completed) % 8 == 0 or len(completed) == count:
                        print(f"Verified {len(completed)}/{count} ranges", flush=True)
    if len(completed) != count:
        raise ValueError("Archive still incomplete")
    partial.replace(archive)


if __name__ == "__main__":
    main()
