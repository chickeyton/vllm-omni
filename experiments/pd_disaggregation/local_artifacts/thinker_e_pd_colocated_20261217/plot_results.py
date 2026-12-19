"""Standalone report figures from accepted paired native measurements."""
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
args.output.mkdir(parents=True,exist_ok=True)
data=json.loads(args.summary.read_text())
points=[p for p in data["pairs"] if p["concurrency"]==32]
labels={"eager":"Eager", "eager_batched":"+ batching", "eager_batched_frames":"+ early frames",
        "graphs_batched":"+ decode graphs", "graphs_speculative_batched":"+ speculation",
        "tuned_full_prefill":"Tuned full graphs", "tuned_full_prefill_mps":"Tuned full graphs + MPS"}
if points:
    fig,axes=plt.subplots(1,2,figsize=(12,max(4,len(points)*.53)),sharey=True)
    y=np.arange(len(points))
    for ax,metric,title in zip(axes,("ttft_ms","rps"),("First text (lower is better)","Clip throughput (higher is better)")):
        ratios=[p["gpu"][metric]/p["combined"][metric] for p in points]
        colors=["#b44d45" if ((r>1) if metric=="ttft_ms" else (r<1)) else "#2d8070" for r in ratios]
        ax.barh(y,ratios,color=colors,height=.64)
        ax.axvline(1,color="#303a44",linestyle="--",linewidth=1.3)
        ax.set_title(title,fontweight="bold",fontsize=11)
        ax.set_xlabel("Colocated E→PD / matched combined")
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
        ax.set_xlim(0,max(1.25,max(ratios)*1.23))
        for i,r in enumerate(ratios):
            ax.text(r+.015,i,f"{r:.2f}×",va="center",fontsize=9,
                    bbox={"facecolor":"white","edgecolor":"none","pad":1})
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_yticks(y,[labels[p["profile"]]+" / "+p["input"] for p in points])
    axes[0].invert_yaxis()
    fig.suptitle("Native /v1/duplex · Thinker only · 32 concurrent sessions\n2 colocated E+PD pairs vs 2 combined replicas · same two L20X GPUs",fontsize=13,fontweight="bold")
    fig.text(.5,.01,"Three measured bursts per point; quality equivalence and statistical significance are not established.",ha="center",fontsize=8,color="#515964")
    fig.tight_layout(rect=(0,.04,1,.92))
    for suffix in ("png","svg"):
        fig.savefig(args.output/f"c32_comparison.{suffix}",dpi=170,bbox_inches="tight")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    profiles=list(dict.fromkeys(p["profile"] for p in data["pairs"]))
    for ax,workload in zip(axes,("short","long")):
        for profile in profiles:
            samples=sorted([p for p in data["pairs"] if p["profile"]==profile and p["input"]==workload],key=lambda p:p["concurrency"])
            ax.plot([p["concurrency"] for p in samples],[p["gpu"]["rps"]/p["combined"]["rps"] for p in samples],marker="o",label=labels[profile])
        ax.axhline(1,color="#303a44",linestyle="--",linewidth=1.2)
        ax.set_title(workload.capitalize()+" input",fontweight="bold")
        ax.set_xlabel("Concurrent sessions")
        ax.set_xticks([8,16,32])
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Colocated E→PD / combined clip RPS")
    axes[1].legend(loc="best",fontsize=8)
    fig.suptitle("Throughput ratio by concurrency · same two-GPU budget",fontweight="bold")
    fig.tight_layout(rect=(0,0,1,.93))
    for suffix in ("png","svg"):
        fig.savefig(args.output/f"concurrency_rps.{suffix}",dpi=170,bbox_inches="tight")
    plt.close(fig)
