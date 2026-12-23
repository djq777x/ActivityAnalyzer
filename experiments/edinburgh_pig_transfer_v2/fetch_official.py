"""Stream official predictions, preserving only the manually annotated source clips."""
import argparse
import csv
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import Request, urlopen

from audit_inputs import SESSION_CLIP, OFFICIAL_FILES
from official_probe import OFFICIAL


class DriveRanges:
    """Validate each byte range before passing it to the streaming tar reader."""

    def __init__(self):
        self.offset = 0
        self.total = 4412311721
        self.buffer = b""

    def read(self, size):
        while len(self.buffer) < size and self.offset < self.total:
            start = self.offset
            end = min(start + 16 * 2**20, self.total) - 1
            request = Request(OFFICIAL, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=90) as response:
                actual = response.headers.get("Content-Range")
                if response.status != 206 or actual != f"bytes {start}-{end}/{self.total}":
                    raise ValueError(f"Unexpected download response {response.status}, range {actual}")
                chunk = response.read()
            if len(chunk) != end - start + 1:
                raise ValueError("Truncated download range")
            self.offset += len(chunk)
            self.buffer += chunk
            if self.offset % (256 * 2**20) == 0:
                print(f"Downloaded {self.offset:,}/{self.total:,} bytes", flush=True)
        result, self.buffer = self.buffer[:size], self.buffer[size:]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Use an existing compressed archive")
    args = parser.parse_args()
    keys = set()
    for label_path in args.annotated.glob("*/*/output.json"):
        annotation = json.loads(label_path.read_text(encoding="utf-8-sig"))
        keys.add(SESSION_CLIP.search(annotation["fullVideoFilePath"]).groups())
    if len(keys) != 12:
        parser.error("Expected 12 distinct annotation clip identities")
    args.cache.mkdir(parents=True, exist_ok=True)
    index = args.cache / "archive_index.csv"
    with (args.archive.open("rb") if args.archive else nullcontext(DriveRanges())) as stream:
        seen = set()
        with tarfile.open(fileobj=stream, mode="r|gz") as archive, index.with_suffix(".part").open(
            "w", encoding="utf-8", newline=""
        ) as listing:
            writer = csv.writer(listing)
            writer.writerow(["member", "session", "clip", "type", "bytes", "selected", "sha256"])
            for member in archive:
                if not member.isfile():
                    continue
                filename = PurePosixPath(member.name).name
                match = SESSION_CLIP.search(member.name)
                key = match.groups() if match else ("", "")
                selected = filename in OFFICIAL_FILES and key in keys
                digest = ""
                if selected:
                    identity = key + (filename,)
                    if identity in seen:
                        raise ValueError(f"Duplicate official prediction: {identity}")
                    seen.add(identity)
                    destination = args.cache / key[0].replace(":", "-") / key[1] / filename
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, destination.with_suffix(".part").open("wb") as out:
                        shutil.copyfileobj(source, out)
                    digest = hashlib.sha256(destination.with_suffix(".part").read_bytes()).hexdigest()
                    destination.with_suffix(".part").replace(destination)
                    print(identity, flush=True)
                writer.writerow([member.name, *key, filename, member.size, int(selected), digest])
                if member.isfile() and filename == "behaviour_20.npy" and len(seen) == 0 and member.offset % 10000000 < 40000:
                    print(f"Archive offset {member.offset:,}", flush=True)
        index.with_suffix(".part").replace(index)
        print(f"Complete archive index, {len(seen)} members extracted", flush=True)


if __name__ == "__main__":
    main()
