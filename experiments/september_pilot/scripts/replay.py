"""Replay the published selection into a fresh directory using the repository pipeline."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT.parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((PILOT / 'experiment_config.json').read_text(encoding='utf-8'))
    if cfg['methods'] != ['global', 'local', 'fusion'] or cfg.get('enabled_methods') is not None:
        parser.error('Use the published Global/Local/Fusion configuration.')
    if any(cfg[k] for k in ['export_clips', 'export_preview', 'review_count', 'random_review_count']):
        parser.error('Clip, preview and internal review exports must be disabled.')
    root = args.video_root.resolve(strict=True)
    with (PILOT / 'results/september_pilot_selection.csv').open(encoding='utf-8-sig') as file:
        selected = list(csv.DictReader(file))
    paths = {}
    wanted = {row['file_name'] for row in selected}
    for path in root.rglob('*'):
        if path.name in wanted and path.is_file():
            if path.name in paths:
                parser.error(f'Ambiguous file name: {path.name}')
            paths[path.name] = path
    if wanted != paths.keys():
        parser.error(f'Missing selected files: {sorted(wanted - paths.keys())}')
    args.output.mkdir(parents=True, exist_ok=False)
    cfg['video_root'] = str(root)
    from src.experiment_manager import run_experiment
    for row in selected:
        if shutil.disk_usage(args.output).free < 10 * 2**30:
            raise RuntimeError('Insufficient output disk space')
        if float(row['analysis_start_sec']) != 0:
            raise ValueError('Expected a segment starting at zero')
        run_experiment(str(paths[row['file_name']]), cfg, str(args.output),
                       float(row['analysis_end_sec']))


if __name__ == '__main__':
    main()
