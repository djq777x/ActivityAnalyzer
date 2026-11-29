"""命令行：索引、分析、断点续跑与安全控制。"""
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description='ActivityAnalyzer 无训练运动基线')
 sub=p.add_subparsers(dest='command',required=True)
 a=sub.add_parser('analyze'); a.add_argument('--video',required=True); a.add_argument('--config'); a.add_argument('--output-root',default=str(Path(__file__).parent/'outputs')); a.add_argument('--limit-seconds',type=float)
 r=sub.add_parser('resume'); r.add_argument('experiment_dir')
 c=sub.add_parser('control'); c.add_argument('experiment_dir'); c.add_argument('action',choices=['pause','resume','stop'])
 i=sub.add_parser('index'); i.add_argument('--root',default=r'E:\djq\JIANKONG')
 args=p.parse_args()
 if args.command=='index':
  from src.video_index import index_videos
  print(json.dumps(index_videos(args.root),ensure_ascii=False,indent=2)); return
 from src.experiment_manager import run_experiment,write_json
 if args.command=='control': write_json(Path(args.experiment_dir)/'control.json',dict(action=args.action))
 elif args.command=='resume': print(run_experiment(resume_dir=args.experiment_dir))
 else: print(run_experiment(args.video,args.config,args.output_root,args.limit_seconds))
if __name__=='__main__': main()
