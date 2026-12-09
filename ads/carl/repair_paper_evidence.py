"""Outcome-category/lexicographic paired GIFs and per-physics-frame CSV evidence."""

import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from ads.carl.repair_protocol import KINDS, OUTPUT, SUBSET_METADATA, SUBSETS, read, reference, save_once, verify
from ads.common.instances import GeneratedInstance
from ads.common.setup import REPO_ROOT
from ads.diffusion_planner.repair_paper_evidence import source_context
from tools.playback_style import generated_lane_edges,road_panel


def render(case):
    instance=GeneratedInstance.load(case["input"]["path"])
    data=[]
    for row in (case["before"],case["after"]):
        with np.load(verify(row["trace"])) as z:
            arrays={k:z[k] for k in z.files}
        np.testing.assert_array_equal(arrays["states"][0],instance.event.initial_states)
        data.append(arrays)
    root=OUTPUT/"independent/paper_evidence"
    gifs=REPO_ROOT/"figures/ads/highD/carl/corner_cases"
    root.mkdir(parents=True,exist_ok=True)
    gifs.mkdir(parents=True,exist_ok=True)
    name=case["name"]
    csv_path=root/(name+".csv")
    with csv_path.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("policy","physics_frame","t_s","slot","x_m","y_m","vx_mps","vy_mps","ax_mps2","ay_mps2",
                         "ego_request_acceleration_mps2","ego_request_yaw_rps","crashed","offroad"))
        for label,arrays in zip(("official",case["arm"]),data,strict=True):
            for frame,state in enumerate(arrays["states"]):
                flags={k:arrays["diagnostic_"+k][frame-1] if frame else np.zeros(7,bool) for k in ("crashed","offroad")}
                controls=arrays["controls"][frame-1] if frame else (None,None)
                for slot in np.flatnonzero(instance.event.valid):
                    writer.writerow((label,frame,frame*.04,int(slot),*state[slot],
                                     *(controls if slot==0 else (None,None)),bool(flags["crashed"][slot]),bool(flags["offroad"][slot])))
    ticks=sorted({*range(0,max(len(a["states"]) for a in data),3),
                  *[len(a["states"])-1 for a in data]})
    frames=[]
    font_path=Path.home()/".local/share/fonts/MicrosoftTimesNewRoman/Times.TTF"
    font=ImageFont.truetype(str(font_path),20)
    focus_slots=sorted({slot for slots in case['input_context']['actors'].values() for slot in slots})
    for tick in ticks:
        image=Image.new("RGB",(1440,740),"white")
        draw=ImageDraw.Draw(image)
        draw.text((24,10),f"CaRL | {case['scope']} | {case['kind']} | {case['category']} | {case['input']['instance_id'][:12]}",font=font,fill="#222222")
        for i,(label,a,row) in enumerate(zip(("Official",case["arm"]),data,(case["before"],case["after"]),strict=True)):
            frame=min(tick,len(a["states"])-1)
            ended=' | trace ended' if frame!=tick else ''
            crashed=a["diagnostic_crashed"][frame-1] if frame else np.zeros(7,bool)
            pairs=np.argwhere(np.triu(a["diagnostic_collision_pairs"][frame-1],1)) if frame else []
            panel=road_panel(a["states"],frame,instance.event.valid,instance.event.vehicle_dimensions,
                generated_lane_edges(instance.event.geometry),size=(1440,320),view_width=120,crashed=crashed,pairs=pairs,
                focus=focus_slots[0] if focus_slots else None,secondary=focus_slots[1:],
                title=f"{label} | t={frame*.04:.2f} s | episode collision={row['record']['collision']} | episode offroad={row['record']['offroad']}{ended}")
            image.paste(panel,(0,45+345*i))
        frames.append(image)
    destination=gifs/(name+".gif")
    frames[0].save(destination,save_all=True,append_images=frames[1:],duration=120,loop=0,optimize=False)
    return dict(name=name,gif=reference(destination),csv=reference(csv_path),initial_states_bitwise_equal=True,
                 input=case["input"],scope=case["scope"],arm=case["arm"],category=case["category"])


def independent():
    from ads.carl.repair_independent import CATEGORIES, DIRECTORY, event_category
    report=read(DIRECTORY/'report.json')
    frozen=read(verify(report['freeze']))
    seal=read(verify(frozen['cohorts']))
    directory=Path(frozen['execution_root'])
    selected,coverage=[],[]
    for panel,kind in enumerate(KINDS):
        pools={s:{k:[] for k in (*CATEGORIES,'other_traffic_failure')} for s in SUBSETS}
        identities=sorted(read(verify(seal['purpose_manifests']['final_test'][kind])),key=lambda r:r['instance_id'])
        for identity in identities:
            before=read(directory/kind/'official'/(identity['instance_id']+'.json'))
            for subset in SUBSETS:
                after=read(directory/kind/subset/(identity['instance_id']+'.json'))
                category=event_category(before['record'],after['record'])
                pools[subset][category].append((identity,before,after))
        for subset in SUBSETS:
            coverage.append(dict(kind=kind,arm=subset,available={k:len(v) for k,v in pools[subset].items()}))
        used=set()
        for category_index,category in enumerate(CATEGORIES):
            for slot in range(2):
                preferred=(panel*8+2*category_index+slot)%len(SUBSETS)
                chosen=None
                for offset in range(len(SUBSETS)):
                    subset=SUBSETS[(preferred+offset)%len(SUBSETS)]
                    chosen=next((r for r in pools[subset][category] if r[0]['instance_id'] not in used),None)
                    if chosen:
                        break
                if chosen is None:
                    continue
                identity,before,after=chosen
                used.add(identity['instance_id'])
                if before['input']!=after['input'] or before['record']['policy_stream_id']!=after['record']['policy_stream_id']:
                    raise ValueError('Independent GIF pair has different input/noise')
                selected.append(dict(name=f"{kind}_{subset}_{category}_{identity['instance_id'][:12]}",
                                     scope='independent',kind=kind,arm=subset,input=identity,before=before,after=after,
                                     category=category,input_context=source_context(identity)))
    path=DIRECTORY/'paper_evidence/selection.json'
    save_once(path,dict(coverage=coverage,selection=frozen['gif_selection'],
                        cases=[{k:v for k,v in c.items() if k not in ('before','after')} for c in selected]))
    results=[]
    for case in selected:
        results.append(render(case))
        print('Rendered',case['name'],flush=True)
    save_once(DIRECTORY/'paper_evidence/report.json',dict(scope='independent',cases=results,coverage=coverage,
              selection=reference(path),renderer=reference(__file__),paired_initial_validity=1.))
    root=DIRECTORY/'paper_evidence'
    lines=[
        '# CaRL 三子集独立评价配对回放',
        '',
        '按面板与修复、保持、持续失效、新增回归四类结局各选最多两例，在候选间轮转并取实例身份字典序首例。'
        '缺失类别保留为零。回放只显示实际执行状态；较早终止的轨迹标记为 trace ended。',
        '',
        '[完整逐例配对结果](../paired.csv) · [选择清单](selection.json) · [数值与回放核验](report.json)',
        '',
        '| 面板 | 候选 | 类别 | 实例 | GIF | 逐帧 CSV |',
        '| --- | --- | --- | --- | --- | --- |',
    ]
    for case,result in zip(selected,results,strict=True):
        gif=os.path.relpath(verify(result['gif']),root)
        csv_path=os.path.relpath(verify(result['csv']),root)
        meta=SUBSET_METADATA[case['arm']]
        lines.append(f"| {case['kind']} | {meta['title_zh']}（`{meta['scientific_id']}`） | {case['category']} | "
                     f"{case['input']['instance_id'][:12]} | [回放]({gif}) | [数值]({csv_path}) |")
    lines.extend(('',
        '所有候选的持续失效、新增事故、失效类型转换及进度变化均保留于完整逐例表，GIF 是按固定规则选取的审阅样例。',
        '',
        '| 面板 | 候选 | 修复 | 保持 | 持续失效 | 新增回归 | 其他交通失效 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |'))
    for row in coverage:
        counts=row['available']
        meta=SUBSET_METADATA[row['arm']]
        lines.append(f"| {row['kind']} | {meta['title_zh']}（`{meta['scientific_id']}`） | "
                     + ' | '.join(str(counts[k]) for k in (*CATEGORIES,'other_traffic_failure'))+' |')
    (root/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return results


if __name__=="__main__":
    independent()
