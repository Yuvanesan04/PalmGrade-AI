"""Render the recorded validator training curves and held-out confusion matrix."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"results/validator_v1";out.mkdir(parents=True,exist_ok=True)
with (ROOT/"runs/validator_v1/history.csv").open(encoding="utf-8",newline="") as f: h=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for ax,key in zip(axes,("loss","accuracy")):
    for stage in ("head","fine"):
        rows=[r for r in h if r["stage"]==stage]
        x=[i+1 for i in range(len(rows))]
        ax.plot(x,[float(r[key]) for r in rows],label=stage+" train")
        ax.plot(x,[float(r["val_"+key]) for r in rows],linestyle="--",label=stage+" validation")
    ax.set(title=key.capitalize(),xlabel="Epoch within stage");ax.legend(fontsize=7);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/"training_curves.png",dpi=150);plt.close(fig)
m=json.loads((out/"metrics.json").read_text(encoding="utf-8"))
fig,ax=plt.subplots(figsize=(4.5,3.7))
cm=m["binary"]["confusion_matrix"];ax.imshow(cm,cmap="Greens")
for i in range(2):
    for j in range(2): ax.text(j,i,str(cm[i][j]),ha="center",va="center",color="white" if cm[i][j]>max(map(max,cm))*.6 else "black")
ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Invalid","Valid"],yticklabels=["Invalid","Valid"],xlabel="Predicted",ylabel="Actual",title="Held-out validator")
fig.tight_layout();fig.savefig(out/"confusion.png",dpi=150);plt.close(fig)
