"""Compare the completely scanned official archive with annotated clip identities."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from audit_inputs import OFFICIAL_FILES, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Label all unmatched identities as unverified")
    args = parser.parse_args()
    if args.index.name != "archive_index.csv" and not args.partial:
        parser.error("A completed archive index is required")
    with args.index.open(encoding="utf-8", newline="") as f:
        members = list(csv.DictReader(f))
    with (args.audit_dir / "clip_audit.csv").open(encoding="utf-8", newline="") as f:
        clips = list(csv.DictReader(f))
    counts = defaultdict(Counter)
    sessions = defaultdict(set)
    aliases = defaultdict(set)
    for row in members:
        if row["type"] in OFFICIAL_FILES and row["session"] and row["clip"]:
            key = row["session"], row["clip"]
            counts[key][row["type"]] += 1
            sessions[row["session"]].add(row["clip"])
            aliases[row["clip"]].add(row["session"])
    result = []
    for clip in clips:
        session, number = clip["session"], clip["clip"]
        matched = counts.get((session, number), Counter())
        clip["archive_status"] = ("unverified_archive_prefix" if args.partial and not matched else
                                  "candidate_member_found" if matched["behaviour_20.npy"] == 1
                                  else "no_official_members" if not matched else "missing_or_duplicate")
        clip["behaviour20_member_count"] = matched["behaviour_20.npy"]
        same_session = sessions[session]
        lower = max((i for i in same_session if i < number), default="")
        upper = min((i for i in same_session if i > number), default="")
        result.append(dict(
            acquisition_date=clip["capture_first"][:10], annotation_date_folder=clip["date_folder"],
            session=session, clip=number,
            session_clips=len(same_session), previous_clip=lower, next_clip=upper,
            clip_other_sessions="|".join(sorted(aliases[number] - {session})),
            **{Path(name).stem: matched[name] for name in sorted(OFFICIAL_FILES)}
        ))
    write_csv(args.audit_dir / "archive_matches.csv", result)
    write_csv(args.audit_dir / "archive_sessions.csv", [
        dict(session=session, clip_keys=len(keys), first_clip=min(keys), last_clip=max(keys))
        for session, keys in sorted(sessions.items()) if keys
    ])
    summary = dict(
        archive_complete=not args.partial,
        archive_file_members=len(members),
        recognized_prediction_members=sum(sum(count.values()) for count in counts.values()),
        recognized_prediction_clip_keys=len(counts),
        matched_clip_keys=sum(bool(counts.get((r["session"], r["clip"]))) for r in clips),
        unique_behaviour20=sum(r["behaviour_20"] == 1 for r in result),
        verified_frame_timestamp_matches=0,
    )
    (args.audit_dir / "archive_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(args.audit_dir / "clip_audit.csv", clips)
    status_path = args.audit_dir / "audit_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(archive_inspected=not args.partial,
                  archive_prefix_inspected=args.partial,
                  prediction_members=summary["recognized_prediction_members"])
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
