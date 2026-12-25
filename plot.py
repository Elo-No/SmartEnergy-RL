"""Generate comparison, dispatch and learning-curve figures from CSV logs."""
import argparse
import csv
from pathlib import Path
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args=p.parse_args()
    with (args.results/"metrics.csv").open() as f:
        rows=list(csv.DictReader(f))
    groups=collections.defaultdict(list)
    for r in rows:
        groups[r["policy"]].append(r)
    labels=list(groups)
    fig, axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,key,title,unit in zip(axs,["objective_cost","peak_kw"],["Total objective cost","Peak grid import"],["Currency units / episode","kW"]):
        data=[[float(r[key]) for r in groups[k]] for k in labels]
        ax.bar(labels,[np.mean(x) for x in data],yerr=[np.std(x) for x in data],capsize=4,color="#197d83")
        ax.set(title=title,ylabel=unit)
        ax.tick_params(axis="x",rotation=25)
    fig.suptitle("Held-out synthetic scenarios — mean ± SD")
    fig.tight_layout()
    fig.savefig(args.results/"comparison.png",dpi=160)
    plt.close(fig)
    with (args.results/"dispatch.csv").open() as f:
        dispatch=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
    first_seed={}
    for n in labels:
        rs=[r for r in dispatch if r["policy"]==n]
        first_seed[n]=rs[0]["training_seed"]
        rs=[r for r in rs if r["training_seed"]==first_seed[n]][:72]
        t=[float(r["hour"]) for r in rs]
        axs[0].plot(t,[float(r["soc_kwh"]) for r in rs],label=n)
        axs[1].plot(t,[float(r["import_kwh"]) for r in rs],label=n)
    axs[0].set_ylabel("Battery energy (kWh)")
    axs[1].set(ylabel="Grid import (kW)",xlabel="Hour")
    axs[0].legend(ncol=3,fontsize=8)
    fig.tight_layout()
    fig.savefig(args.results/"dispatch.png",dpi=160)
    plt.close(fig)
    logs=sorted(args.runs.glob("*/*/train.monitor.csv"))
    if logs:
        fig,ax=plt.subplots(figsize=(9,5))
        for log in logs:
            with log.open() as f:
                next(f)
                records=list(csv.DictReader(f))
            if not records: continue
            y=np.asarray([float(r["r"]) for r in records])
            x=np.cumsum([int(r["l"]) for r in records])
            ax.plot(x,y,alpha=.8,label=f"{log.parent.parent.name}/{log.parent.name}")
        ax.set(xlabel="Environment steps",ylabel="Episode reward",title="Training learning curves")
        if ax.lines: ax.legend()
        fig.tight_layout()
        fig.savefig(args.results/"learning.png",dpi=160)
        plt.close(fig)

if __name__=="__main__":
    main()
