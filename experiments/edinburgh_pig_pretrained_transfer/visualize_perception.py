"""Render frame-level confusion and fixed first-frame diagnostic examples."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from evaluate_perception import MAPPING, box, csv_rows, ground_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotated", "predictions", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args=parser.parse_args()
    records=csv_rows(args.output/"confusion_counts.csv")
    ground=sorted({r["ground"] for r in records})
    predicted=sorted({r["predicted"] for r in records})
    values=np.zeros((len(ground),len(predicted)))
    for row in records:
        values[ground.index(row["ground"]),predicted.index(row["predicted"])]=int(row["count"])
    fractions=np.divide(values,values.sum(1,keepdims=True),out=np.zeros_like(values),where=values.sum(1,keepdims=True)>0)
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(fractions,cmap="Blues",vmin=0,vmax=1)
    ax.set_xticks(range(len(predicted)),predicted,rotation=45,ha="right")
    ax.set_yticks(range(len(ground)),ground)
    ax.set(xlabel="Prediction",ylabel="Reference",title="Frame-level confusion at confidence 0.25")
    fig.colorbar(im,ax=ax,label="Fraction within reference label")
    for i,j in zip(*np.nonzero(values)):
        ax.text(j,i,f"{int(values[i,j]):,}",ha="center",va="center",fontsize=7,
                color="white" if fractions[i,j]>.55 else "black")
    fig.tight_layout()
    fig.savefig(args.output/"confusion_matrix.png",dpi=185)
    plt.close(fig)
    folder=args.output/"qualitative_examples"
    folder.mkdir(exist_ok=True)
    # Three fixed examples: first, fourth, and last by source date/id.
    paths=sorted(args.predictions.glob("*/*/run.json"))
    for index in [0,3,len(paths)-1]:
        path=paths[index]
        relative=path.parent.relative_to(args.predictions)
        target=args.annotated/relative
        grid,_=ground_grid(target/"output.json")
        cap=cv2.VideoCapture(str(target/"color.mp4"))
        try:
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError("First frame unavailable")
        finally:
            cap.release()
        rows=[row for row in csv_rows(path.with_name("tracks.csv")) if row["frame_id"]=="0"]
        fig,axes=plt.subplots(1,2,figsize=(13,4))
        for ax,title,items in [(axes[0],"Reference",[(r[1],r[2]) for r in grid[0]]),
                               (axes[1],"ByteTrack at confidence 0.25",[(r["behavior"],box(r)) for r in rows])]:
            ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.axis("off")
            for label,(x,y,u,v) in items:
                ax.add_patch(Rectangle((x,y),u-x,v-y,fill=False,edgecolor="#4cfa89",linewidth=1))
                ax.text(x,y,label,fontsize=6,color="white",backgroundcolor="#20332d")
        fig.suptitle(f"{relative.as_posix()} / frame 0")
        fig.tight_layout()
        fig.savefig(folder/(relative.parent.name+"_"+relative.name+".png"),dpi=140)
        plt.close(fig)


if __name__=="__main__":
    main()
