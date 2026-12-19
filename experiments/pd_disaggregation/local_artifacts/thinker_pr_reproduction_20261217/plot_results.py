"""Export real matched PR comparisons; never substitute for missing results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("summary",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
data=json.loads(args.summary.read_text())
points=[p for p in data["comparisons"] if p["name"] in ("11806 joint staging+rotation","11995 encoder child")]
if not points:
    print("No complete matched PR comparison yet")
    raise SystemExit(0)
args.output.mkdir(parents=True,exist_ok=True)
labels=[("PR11806 staging + rotation" if p["control"].startswith("11806") else "PR11995 encoder child")
        +f" / C{p['concurrency']}" for p in points]
fields=[("append_first_audio_ms","Client first audio (lower better)"),
        ("paced_session_rps","Paced clip rate (higher better)"),
        ("busy_rtf","PR claim metric: busyRTF (lower better)")]
fig,axes=plt.subplots(1,3,figsize=(14,max(4.2,len(points)*.65)),sharey=True)
y=np.arange(len(points))
for ax,(key,title) in zip(axes,fields):
    ratios=[]
    for p in points:
        off=p["off"][key]
        on=p["on"][key]
        if isinstance(off,dict):
            off,on=off["mean"],on["mean"]
        ratios.append(on/off if off is not None and on is not None and off>0 else None)
    valid=[r for r in ratios if r is not None]
    ax.set_xlim(0,max([1.3,*[r*1.25 for r in valid]]))
    for i,ratio in enumerate(ratios):
        if ratio is None:
            ax.text(.1,i,"Not measured",va="center",fontsize=9,color="#666666")
            continue
        better=ratio>1 if key=="paced_session_rps" else ratio<1
        color="#3e719e" if key=="busy_rtf" else "#2d8070" if better else "#b44d45"
        ax.barh(i,ratio,color=color,height=.62)
        ax.text(ratio+.02,i,f"{ratio:.3f}×",va="center",fontsize=9,
                bbox={"facecolor":"white","edgecolor":"none","pad":1})
    ax.axvline(1,color="#333f48",linestyle="--",linewidth=1.2)
    ax.set_title(title,fontsize=10,fontweight="bold")
    ax.set_xlabel("On / same-head off control",fontsize=9)
    ax.grid(axis="x",alpha=.15)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_yticks(y,labels)
axes[0].invert_yaxis()
fig.suptitle("Current PR heads · MiniCPM-o 4.5 native full pipeline · one L20X · KV 36/8 GiB",fontweight="bold",fontsize=13)
state="Both start orders complete" if all(p["both_start_orders"] for p in points) else "Provisional: reverse start order not complete for every point"
fig.text(.5,.035,state+". BusyRTF compares recorded stage wall spans per audio second; client impact and quality are separate results.",ha="center",fontsize=8,color="#4f5860")
coverage='; '.join(f"{label}: {p['off']['busy_rtf']['samples']}/{p['on']['busy_rtf']['samples']}" for label,p in zip(labels,points))
fig.text(.5,.008,'BusyRTF samples, off/on — '+coverage,ha='center',fontsize=8,color='#4f5860')
fig.tight_layout(rect=(0,.08,1,.92))
for extension in ("png","svg"):
    fig.savefig(args.output/f"primary_comparison.{extension}",dpi=170,bbox_inches="tight")
plt.close(fig)

names=list(dict.fromkeys(p["name"] for p in points))
fig,axes=plt.subplots(1,len(names),figsize=(6*len(names),4.6),squeeze=False)
for ax,name in zip(axes[0],names):
    selected=sorted([p for p in points if p["name"]==name],key=lambda p:p["concurrency"])
    for arm,label,color in (("off","Off control","#50677e"),("on","On","#29806f")):
        ax.plot([p["concurrency"] for p in selected],[p[arm]["paced_session_rps"] for p in selected],
                marker="o",linewidth=2,label=label,color=color)
    ax.set_title(name,fontweight="bold",fontsize=11)
    ax.set_xlabel("Concurrent sessions")
    ax.set_ylabel("Completed clips / measured second")
    ax.set_xticks([16,32])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend()
fig.suptitle("Paced session throughput · full pipeline · matched one-GPU controls",fontweight="bold")
fig.text(.5,.02,state+". Quality judging must accompany these measurements.",ha="center",fontsize=8,color="#4f5860")
fig.tight_layout(rect=(0,.06,1,.91))
for extension in ("png","svg"):
    fig.savefig(args.output/f"throughput_by_concurrency.{extension}",dpi=170,bbox_inches="tight")
