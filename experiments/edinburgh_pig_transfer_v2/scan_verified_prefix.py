"""Index complete tar headers readable from the locally verified contiguous prefix."""
import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import tarfile

from audit_inputs import SESSION_CLIP
from download_official import BLOCK


class Prefix:
    def __init__(self, file, size):
        self.file = file
        self.remaining = size

    def read(self, count):
        data = self.file.read(min(count, self.remaining))
        self.remaining -= len(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    hashes = dict(line.split() for line in args.journal.read_text().splitlines())
    total = 0
    with args.partial.open("rb") as file:
        while str(total // BLOCK) in hashes:
            data = file.read(BLOCK)
            if hashlib.sha256(data).hexdigest() != hashes[str(total // BLOCK)]:
                raise ValueError("Checksum mismatch in contiguous archive prefix")
            total += len(data)
        file.seek(0)
        with args.index.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["member", "session", "clip", "type", "bytes", "selected", "sha256"])
            try:
                with tarfile.open(fileobj=Prefix(file, total), mode="r|gz") as archive:
                    for member in archive:
                        if member.isfile():
                            name = PurePosixPath(member.name).name
                            match = SESSION_CLIP.search(member.name)
                            key = match.groups() if match else ("", "")
                            writer.writerow([member.name, *key, name, member.size, "", ""])
            except tarfile.ReadError as exc:
                if "unexpected end of data" not in str(exc):
                    raise
    print(f"Verified contiguous compressed prefix: {total:,} bytes")


if __name__ == "__main__":
    main()
