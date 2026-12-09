"""Plot paired safety changes and reproduce representative same-stream replays."""

import argparse
import json
import subprocess

from matplotlib.patches import Patch
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image

from ads.common.cross_domain_playback import frame_table, render
from ads.common.native_policy_evaluation import ARMS, entries, weights_for
from ads.common.native_repair_world import execute
from ads.common.new_ads_admission import RUNS, make_adapter, world_assets
from ads.common.new_ads_cases import freeze
from normalizing_flow.src.curved_conditions import Observations, domain_run
from process_dataset.src.recording_split import sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD
from tools.figure_paths import save_research_figure, research_figure_directory
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import GENERATED_COLOR, REAL_COLOR, get_pyplot


def plot(directory, dataset, purpose):
    report = json.loads((directory/"paired_results.json").read_text())
    sources = list(report["counts"])
    plt = get_pyplot()
    for path in subprocess.check_output(["fc-list", "Times New Roman", "-f", "%{file}\\n"], text=True).splitlines():
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman"],"font.size":9,
                         "xtick.labelsize":8,"ytick.labelsize":9,"axes.titlesize":10,"axes.labelsize":9,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,len(sources),figsize=(3.45*len(sources),2.95),sharex=True)
    fig.subplots_adjust(left=.18 if len(sources)==2 else .12,right=.98,bottom=.30,top=.78,wspace=.20)
    fig.text(.03,.95,f"{dataset}  |  Paired safety change on " + ("development instances" if purpose=="development" else "frozen evaluation instances"),
             va="top",fontsize=12,weight="bold")
    values = []
    extent = 0.
    for ax,source in zip(axes,sources,strict=True):
        title={"tail":"Long tail","natural":"Regular","recorded":"Held-out recordings"}[source]
        ax.set_title(f"{title}  (n = {report['counts'][source]:,})", loc="left")
        for j,endpoint in enumerate(("violation","collision","offroad")):
            for i,(arm,color) in enumerate(zip(ARMS[:2],(REAL_COLOR,GENERATED_COLOR),strict=True)):
                rec = report["statistics"][source][arm]["endpoints"][endpoint]
                lo,hi = np.array(rec["confidence_interval"])*100
                x = rec["difference_after_minus_before"]*100
                y = 2-j+.14*(1-2*i)
                ax.barh(y, x, height=.20, color=color, linewidth=0)
                extent = max(extent, abs(x))
                values.append({"layer":source,"reference":arm,"endpoint":endpoint,"change_pp":x,
                               "lower_95_pp":lo,"upper_95_pp":hi})
        ax.axvline(0.,color="#909090",ls="--",lw=.7,zorder=0)
        ax.set_yticks(range(3),["Road departure","Collision","Any violation"] if ax is axes[0] else [])
        ax.set_ylim(-.5,2.5)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_xlabel("Repaired minus reference (pp)")
    limit = max(extent * 1.12, 1.)
    axes[0].set_xlim(-limit, limit)
    handles=[Patch(facecolor=c,label=l) for c,l in
             [(REAL_COLOR,"Versus Base"),(GENERATED_COLOR,"Versus Natural-Keep-Only")]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .047),
               ncol=2, frameon=False, fontsize=8)
    fig.text(.5, .028, "Paired 95% intervals are reported in the source table.", ha="center", fontsize=7.5)
    fig.canvas.draw()
    require_panel_alignment(fig,axes=list(axes),panel_ids=list("abc"[:len(axes)]),
                            json_out=directory/"figure_alignment.json",strict=True)
    qa = audit_manuscript_render(fig,dataset+"_paired_safety")
    pd.DataFrame(values).to_csv(directory / "paired_figure_values.csv", index=False)
    figure = save_research_figure(fig, directory / "paired_safety.png", bbox_inches=fig.bbox_inches)
    qa["paired_results_sha256"] = sha256(directory / "paired_results.json")
    qa["figure_sha256"] = sha256(figure)
    (directory / "figure_qa.json").write_text(json.dumps(qa, indent=2) + "\n")
    plt.close(fig)


def paired_examples(base, repaired):
    valid = base.world_valid_prefix & repaired.world_valid_prefix
    choices = {}
    for (source,before,after),group in base[valid].groupby(["source",base.violation,repaired.violation]):
        length = np.minimum(group.physical_steps,repaired.loc[group.index,"physical_steps"])
        identity = (length-length.median()).abs().idxmin()
        category = {(True,False):"eliminated",(False,True):"added",(True,True):"persistent",(False,False):"both_safe"}[before,after]
        choices[identity] = f"{source}_{category}"
    return choices


def playback(dataset, stage, purpose, device, *, root=None, baseline=None, factory=make_adapter, all_recorded=False):
    root = root or domain_run(dataset,RUNS[dataset])
    dest=root/stage/"development" if purpose=="development" else root/"independent"
    plot(dest,dataset,purpose)
    tables = {arm:pd.read_csv(dest/(arm+".csv")).set_index("instance_id",verify_integrity=True).sort_index() for arm in (ARMS[0],ARMS[2])}
    cases = paired_examples(*tables.values())
    adapters={arm:factory(dataset,device,checkpoint=weights_for(root,dataset,stage,arm,baseline=baseline)) for arm in tables}
    obs=Observations(dataset,domain_run(dataset,MAPPED_EXIT_WORLD))
    assets=world_assets(obs)
    figs=research_figure_directory(dest/"playbacks")
    figs.mkdir(parents=True,exist_ok=True)
    numeric=dest/"playbacks"
    numeric.mkdir(exist_ok=True)
    manifest=[]
    for entry in entries(obs,purpose,root=root,all_recorded=all_recorded):
        identity = entry[0]["instance_id"]
        if identity not in cases:
            continue
        label=cases[identity]
        worlds={}
        for arm in tables:
            w,_=execute(entry,assets,adapters[arm],mode=purpose)
            expected=tables[arm].loc[identity]
            if (w.frame!=expected.physical_steps or bool(w.first_violation is not None)!=bool(expected.violation)
                    or bool(w.offroad[0])!=bool(expected.offroad) or bool(w.first_contact_frame[0]>=0)!=bool(expected.collision)):
                raise ValueError("Replay differs from the sealed numerical evidence")
            worlds[arm]=w
        file=figs/(label+".gif")
        n=render(worlds,file,case_title=label.replace("_"," ").capitalize(),arm_colors={ARMS[0]:REAL_COLOR,ARMS[2]:GENERATED_COLOR})
        csv=numeric/(label+".csv")
        frame_table(identity,worlds).to_csv(csv,index=False)
        with Image.open(file) as gif:
            if gif.n_frames!=n or any(gif.seek(i) or gif.info["duration"]!=40 for i in range(n)):
                raise ValueError("Replay frame timing differs from physics")
        manifest.append({"label":label,"instance_id":identity,"frames":n,"gif":str(file),"gif_sha256":sha256(file),
                         "csv_sha256":sha256(csv)})
        if len(manifest)==len(cases):
            break
    freeze(numeric/"manifest.json",{"purpose":purpose,"fps":25,"examples":manifest})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=RUNS)
    parser.add_argument("--stage",choices=("repair","targeted_repair"),default="repair")
    parser.add_argument("--purpose",choices=("development","final_test"),default="development")
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    playback(args.dataset,args.stage,args.purpose,args.device)
