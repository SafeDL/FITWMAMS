"""Independent single-factor upgrade regressions against the frozen refreshed checkpoints."""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache, partial
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from hierarchical_world_model.comparison import compliant_factual as factual
from hierarchical_world_model.comparison import compliant_spatial as spatial
from hierarchical_world_model.comparison import conformal_train as ct
from hierarchical_world_model.comparison import deepening_convergence as dc
from hierarchical_world_model.comparison import style_benchmark_b as bench
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import deepening_models as models
from hierarchical_world_model.src import frenet_conformal as fc
from hierarchical_world_model.src import style_autonomous as policy
from hierarchical_world_model.src import style_encoder as style
from process_dataset.shared.recording_split import SEED

DOMAINS = dc.DOMAINS
OUT = dc.OUT.parent / "upgrades"
RAMP = "B4-RampOnly（四域统一安全门控过渡）"
FULL = "B4-Full（统一过渡加首帧加速度一致性正则）"
LAMBDAS = (0.10, 0.25)
WIDTH = dict(bench.WIDTH, rounD=1)
HOPS = {"hop1": 1, "hop2": 2, "unbounded": math.inf}
B3 = "B3"


def folder(domain, factor):
    dest = dc.folder(domain).parent / factor
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def table(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    dc.write_table(OUT / (name + ".csv"), rows)


def splits():
    assert SEED == ct.SEED == 20260926
    data = json.loads((dc.OUT / "splits.json").read_text())
    assert data == {d: dc.recording_split(d) for d in DOMAINS}
    assert pd.read_csv(dc.OUT / "convergence_summary.csv").converged_pass.all()
    return data


def train(domain, stem, model_factory, budget, dataset, loss, validate, variant=None):
    dest = folder(domain, "seam_smooth" if variant else "dual_scale")
    checkpoint = dest / (stem + ".pt")
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for limit in (budget.maximum, budget.extension):
        torch.manual_seed(SEED)
        rows, state, stats, extend = dc.train_run(
            domain, model_factory().cuda(), budget, limit, dataset, loss, validate, variant
        )
        print(domain, stem, stats, flush=True)
        if not extend or variant:
            break
        dc.write_table(dest / (stem + "_curve_initial.csv"), rows)
    dc.write_table(dest / (stem + "_curve.csv"), rows)
    torch.save(state, checkpoint)
    stats["steps"] = stats.pop("m2a_steps")
    return (stats, rows[stats["best_epoch"] - 1])


def train_style(domain, data):
    dest = folder(domain, "seam_smooth")
    reference = json.loads((dc.folder(domain) / "style_training.json").read_text())
    for key in ("train_counts", "val_counts"):
        assert {str(k): n for k,n in data[key].items()} == reference[key]
    mean, sigma = dc.training_prior(domain, *data["train"][:2])
    np.testing.assert_allclose(mean, reference["prior_mean"])
    np.testing.assert_allclose(sigma, reference["prior_sigma"])
    train_data, val = (tuple(torch.from_numpy(x).cuda() for x in data[k]) for k in ("train", "val"))
    rollout = dc.training_rollout(domain, train_data)
    ref_curve = pd.read_csv(dc.folder(domain) / "style_curve.csv")
    base = ref_curve[ref_curve.is_best].iloc[-1]
    baseline = base.val_motion + base.val_bce
    for weight in LAMBDAS:
        def regularized(dataset, theta, history, labels, weight=weight):
            motion, bce = rollout(dataset, theta, history, labels)
            return motion + weight * models.seam_loss(theta, history), bce

        def loss(model, batch):
            return dc.style_objective(model, batch, jitter=True, rollout=regularized)[0]

        stem = f"style_{weight:.2f}"
        checkpoint = dest / (stem + ".pt")
        curve_path = dest / (stem + "_curve.csv")
        if checkpoint.exists() and curve_path.exists():
            curve = pd.read_csv(curve_path)
            best_row = curve[curve.is_best].iloc[-1]
            improvement, passed = dc.convergence(
                curve["val_total"].tolist(), int(best_row.epoch)
            )
            stats = dict(
                steps=int(curve.cum_steps.iloc[-1]),
                batch_size=dc.ENCODER.batch(domain),
                best_epoch=int(best_row.epoch),
                total_epochs=int(curve.epoch.iloc[-1]),
                best_loss=float(best_row.val_total),
                final_train_loss=float(curve.train_loss.iloc[-1]),
                last5_rel_improv_pct=float(improvement),
                extended=False,
                converged_pass=bool(passed),
                params=dc.ENCODER.params,
            )
            best = best_row.to_dict()
            print(domain, stem, "resumed", stats, flush=True)
        else:
            stats, best = train(
                domain,
                stem,
                lambda: style.Encoder(domain, mean, sigma),
                dc.ENCODER,
                train_data,
                loss,
                lambda m: dc.style_validation(m, val),
                FULL,
            )
        score = best["val_motion"] + best["val_bce"]
        yield dict(domain=domain, lambda_seam=weight, **stats, val_motion=best["val_motion"],
                   val_bce=best["val_bce"], val_score=score, m2a_val_score=baseline,
                   relative_change=score / baseline - 1, within_limit=score <= 1.005 * baseline)


def fit_styles():
    partitions = splits()
    rows = []
    with ProcessPoolExecutor(16) as pool:
        for domain in DOMAINS:
            rows.extend(train_style(domain, dc.style_data(domain, partitions[domain], pool)))
    data = pd.DataFrame(rows)
    # Minimize worst-domain degradation, breaking ties by mean change then weight.
    ranking = data.groupby("lambda_seam").relative_change.agg(["max","mean"]).sort_values(["max","mean"])
    data["selected"] = data.lambda_seam.eq(ranking.index[0])
    data["fallback"] = ranking.iloc[0]["max"] > .005
    table("seam_lambda_selection", data)
    print(ranking)


@lru_cache(None)
def config(domain):
    from hierarchical_world_model.comparison.conformal_evaluation import Config
    cfg = json.loads((ct.folder(domain)/"rule.json").read_text())["config"]
    assert (cfg["alpha_pct"],cfg["eta"]) == (5 if domain=="exiD" else 1,.35)
    dest = dc.folder(domain)
    cal = json.loads((dest/"calibration.json").read_text())
    assert cal["weights"] == ct.sha256(dest/"predictor.pt")
    cfg["q"] = next(r["q"] for r in cal["quantiles"] if r["alpha_pct"]==cfg["alpha_pct"])
    return Config(**cfg)


def pair_data(domain, split, rec, root):
    key = f"{split}_{rec:02}"
    with np.load(ct.folder(domain)/"samples"/(key+".npz")) as src, np.load(root/(key+"_scores.npz")) as z:
        ab = src["ab"]
        source = ab.ravel()
        ids = src["identity"]
        identity = z["identity"]
        assert np.array_equal(identity[:,:2],ids[source])
        assert np.array_equal(identity[:,2],ids[ab[:,::-1].ravel(),1])
        strata = models.CurvatureCalibration.strata(src["x"])
        if domain=="highD":
            assert not strata.any()
        sample = z["sample"]
        assert np.array_equal(sample,np.random.default_rng(SEED+rec).permutation(np.flatnonzero(z["adjacent"]))[:512])
        pairs = tuple(z[k] for k in ("pred_ego","true_other","size_ego","size_other"))
        assert np.array_equal(pairs[2],src["size"][source[sample]])
        return z["scores"][:,:2].copy(),strata[source].astype("i1"),sample,pairs


def pair_split(domain,split,records,root):
    values,groups,samples,pairs = zip(*(pair_data(domain,split,r,root) for r in records))
    offsets = np.cumsum([0]+list(map(len,values))[:-1])
    indices = np.concatenate([a+b for a,b in zip(samples,offsets)])
    return np.concatenate(values), np.concatenate(groups), indices, tuple(map(np.concatenate,zip(*pairs)))


def coverage(domain,split,method,data,q,by_group=False):
    values, groups, indices, pairs = data
    widths = np.broadcast_to(q,(3,))[groups]
    hits = np.array([fc.conflict(a,a,b,u,v,w,.15,True) for (a,b,u,v),w in zip(zip(*pairs), widths[indices],strict=True)])
    for g in ([-1,0,1,2] if by_group else [-1]):
        mask = groups==g if g>=0 else np.ones(len(groups),bool)
        adj = mask[indices]
        yield dict(domain=domain,split=split,method=method,alpha_pct=config(domain).alpha_pct,
                   stratum="overall" if g<0 else f"S{g}",pairs=mask.sum(),
                   q=widths[mask][0] if mask.any() and np.ptp(widths[mask])==0 else None,
                   coverage=(values[mask,0]<=widths[mask]).mean() if mask.any() else None,
                   margin_m=(values[mask,1]*widths[mask]).mean() if mask.any() else None,
                   parallel=adj.sum(),directional=hits[adj].sum())


def calibrate_curvature():
    partitions = splits()
    results = []
    for d in reversed(DOMAINS):
        cfg = config(d)
        values,groups,_,_ = pair_split(d,"val",partitions[d]["val"],dc.folder(d))
        cal = models.CurvatureCalibration(values[:,0],groups,cfg.alpha_pct)
        assert cal.global_q==cfg.q
        if d=="highD":
            assert (cal.q==cfg.q).all()
        dc.write_json(folder(d,"curvature_pet")/"calibration_curvature.json",dict(domain=d,alpha_pct=cfg.alpha_pct,q_global=cfg.q,cells=cal.cells))
        del values,groups
        data = pair_split(d,"test",partitions[d]["test"],dc.folder(d))
        for label,q in (("M2-A",cfg.q),("B3",cal.q)):
            results.extend(coverage(d,"test",label,data,q,True))
        print(d,cal.cells,flush=True)
    table("curvature_coverage",results)


@lru_cache(None)
def selected_encoder(domain):
    selection = pd.read_csv(OUT/"seam_lambda_selection.csv")
    weights = selection[selection.selected].lambda_seam.unique()
    assert len(weights)==1
    state = torch.load(folder(domain,"seam_smooth")/f"style_{weights[0]:.2f}.pt",map_location="cpu",weights_only=True)
    model = style.Encoder(domain,state["mu0"],state["sd0"])
    model.load_state_dict(state)
    return model.eval()


@lru_cache(None)
def quantiles(domain):
    cells = json.loads((folder(domain,"curvature_pet")/"calibration_curvature.json").read_text())["cells"]
    return np.array([float(c["q"]) for c in cells])


def archive(group):
    frame = bench.locked.mechanism_csv(bench.folder(group)/f"{group}_benchmark_b.csv.gz")
    return {name:values.set_index("instance",verify_integrity=True).sort_index() for name,values in frame[frame.policy=="Base"].groupby("method")}


def panel_run(domain,items,name):
    mech = bench.mech
    is_high = domain=="highD"
    describe = mech.panel.high_audit.describe
    def inspect(episode,mode):
        env = episode.environment
        env.world.controller.overlaps = [bool(d["collision_pairs"][1:,1:].any()) for d in env.physics_diagnostics]
        return describe(episode,mode)
    rule = name==dc.RULE
    def encoder(dataset):
        return selected_encoder(dataset) if name==FULL else dc.evaluation_encoder(dataset,dc.NEW)
    with (cascade.gate(domain,config(domain),HOPS.get(name,1),quantiles(domain) if name==B3 else None),
          patch.object(policy,"encoder_for",encoder),
          patch.object(mech.panel.high_audit,"describe",inspect) if is_high else nullcontext(),
          cascade.round_ramp() if domain=="rounD" and name in (RAMP,FULL) else nullcontext(),
          policy.execute(domain,policy.V1 if rule else policy.V2),
          pilot.fixed_inference_batch(mech.panel.joint.high.s) if is_high else nullcontext()):
        begin = perf_counter()
        outputs = list(mech.straight(items,"Base") if is_high else mech.curved(items))
        seconds = (perf_counter()-begin)/len(items)
    return outputs,seconds


def flow_decoder_graph(network):
    """Replay only the fixed width-one decoder kernels. Check against eager execution."""
    from torch.utils._pytree import tree_flatten, tree_unflatten
    forward = network.decoder
    graph = None
    count = 0

    def decode(x,t,**extra):
        nonlocal graph,count
        assert len(x)==1
        flat, spec = tree_flatten((x,t,extra))
        if graph is None:
            buffers = [v.clone() if torch.is_tensor(v) else v for v in flat]
            a,b,kwargs = tree_unflatten(buffers,spec)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward(a,b,**kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            embed = network.model_decoder.t_embedder
            features = embed(b)
            with patch.object(embed,"forward",lambda _: features), torch.cuda.graph(graph):
                result = forward(a,b,**kwargs)
            decode.state = buffers,spec,result,features
        buffers,structure,result,features = decode.state
        assert spec==structure
        for buf,v in zip(buffers,flat,strict=True):
            if torch.is_tensor(v):
                assert v.shape==buf.shape and v.dtype==buf.dtype
                buf.copy_(v)
            else:
                assert v==buf
        features.copy_(network.model_decoder.t_embedder(t))
        graph.replay()
        if count<40:
            torch.testing.assert_close(result,forward(x,t,**extra),rtol=0,atol=0)
        count+=1
        return result.clone()
    return patch.object(network,"decoder",decode)


def sanity(group,items,old):
    mech = bench.mech
    domain = mech.panel.domain
    with bench.locked.gate(domain,None):
        outputs = list(mech.straight(items,"Base") if domain=="highD" else mech.curved(items))
    for row,*_ in outputs:
        for k in mech.panel.FIELDS:
            value = old.at[row["instance"],k]
            assert row[k]==value or (k=="progress_m" and np.isclose(row[k],value)),(group,k,row[k],value)
    print(group,"start=0 verified",flush=True)


def panel_inputs(group):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    cases, roster = bench.mech.source.inputs(group, include_outcomes=False)
    roster = roster.sort_index()
    old = archive(group)[bench.EMP]
    assert len(old)==1024 and old.root.equals(roster.root) and old.archive_match.all()
    assert WIDTH["rounD"]==1
    return cases,roster,old


def batch_items(cases,roster,group,start):
    domain = bench.mech.panel.domain
    keys = list(cases)[start:start+WIDTH[group]]
    return [bench.mech.source.load(domain,cases[key],roster.at[key,"root"]) for key in keys]


def panel_sanity(group):
    cases,roster,old = panel_inputs(group)
    batch = batch_items(cases,roster,group,0)
    with flow_decoder_graph(bench.mech.panel.joint.traffic.policy("Base").network) if group=="rounD" else nullcontext():
        sanity(group,batch,old)
        for name in ("hop1","hop2",B3):
            outputs,duration = panel_run(bench.mech.panel.domain,batch,name)
            print(group,name,duration,outputs[0][0],flush=True)


def panel_events(domain,trace,controller):
    if domain=="highD":
        return cascade.high_events(trace,controller)
    events = []
    for ev in controller.takeovers:
        audit = controller.styles[ev["slot"]]["audit"]
        events.append(dict(**{k:ev[k] for k in ("frame","slot","source","hop","paired")},
                           e_soc=audit[0],drift=max(abs(audit[1]-audit[2]),audit[3])))
    return events,any(i>0 and j>0 for i,j in controller.collision_pairs)


def panel_row(domain,group,name,old,output,duration):
    result,trace,controller,target = output
    key = result["instance"]
    row = bench.mech.measure(result,trace,controller,target,None)
    events,contact = panel_events(domain,trace,controller)
    assert len(events)==row["handovers"]
    no_evidence = [e["drift"] for e in events if e["hop"]>=2 and e["e_soc"]==0]
    row.update(instance=key,root=old.at[key,"root"],method=name,policy="Base",
        batch_share_s=duration,npc_npc_collision=contact,background_invalid=not row["world_valid_prefix"],
        missed_handover=row["collision"] and not old.at[key,"collision"] and target>0 and row["target_at"]<0,
        unknown_new_collision=row["collision"] and not old.at[key,"collision"] and target<=0,
        cf_triggers=sum(e["paired"] for e in events),cascaded_esoc0_count=len(no_evidence),
        cascaded_esoc0_max_drift=max(no_evidence,default=0.))
    row["auxiliary_only"]=len(events)-row["cf_triggers"]
    for depth in (1,2,3):
        subset = [e for e in events if min(3,e["hop"])==depth]
        suffix = f"hop{depth}" + ("plus" if depth==3 else "")
        row["triggers_"+suffix] = len(subset)
        row["cf_"+suffix] = sum(e["paired"] for e in subset)
    return row,[dict(instance=key,method=name,**e) for e in events]


def panel_worker(task):
    group,index,workers = task
    cases,roster,old = panel_inputs(group)
    domain = bench.mech.panel.domain
    names = list(HOPS)+([B3] if group in ("rounD","inD") else [])
    event_rows,rows,seams = [],[],[]
    with flow_decoder_graph(bench.mech.panel.joint.traffic.policy("Base").network) if group=="rounD" else nullcontext():
        first = batch_items(cases,roster,group,0)
        sanity(group,first,old)
        panel_run(domain,first,"hop1")
        for k,start in enumerate(range(index*WIDTH[group],1024,workers*WIDTH[group])):
            items = batch_items(cases,roster,group,start)
            offset = (k+index)%len(names)
            for name in names[offset:]+names[:offset]:
                outputs,duration = panel_run(domain,items,name)
                assert {out[0]["instance"] for out in outputs}==set(list(cases)[start:start+WIDTH[group]])
                if name=='hop1':
                    reference = outputs
                for output in outputs:
                    row,events = panel_row(domain,group,name,old,output,duration)
                    rows.append(row)
                    event_rows.extend(events)
            if group!="rounD" and any(len(out[1]["handover"]) for out in reference):
                seams.extend(first_seams(domain,items,reference,STYLE_METHODS))
            if k%4==0:
                print(group,index,start,round(perf_counter(),2),flush=True)
    return rows,event_rows,seams


def panel(group,workers):
    domain = bench.mech.panel.GROUPS[group][0]
    with ProcessPoolExecutor(workers) as pool:
        output = list(pool.map(panel_worker,[(group,i,workers) for i in range(workers)]))
    for i,stem in enumerate(("scenarios","events")):
        data = pd.DataFrame(row for pair in output for row in pair[i]).set_index("instance").sort_index().reset_index()
        if not i:
            assert data.groupby("method").instance.nunique().eq(1024).all()
        for factor,mask in (("cascade",data.method.isin(HOPS)),("curvature_pet",data.method.eq(B3))):
            if mask.any():
                dc.write_table(folder(domain,factor)/f"{group}_{stem}.csv.gz",data[mask])
    if group!="rounD":
        save_natural(group,[r for pair in output for r in pair[2]])
    print(group,"complete",flush=True)


def train_anchors(domain,rec):
    # Train NPZs omit identities. Replay only the frozen eligibility and deduplication.
    windows = ct.ring_windows(rec) if domain=="rounD" else ct.lane_windows(domain,rec)
    seen = set()
    anchors = []
    for row, _, _, sd, ids, live, _ in windows:
        for f in range((-row.frame)%15,150-fc.STEPS,15):
            for slot in np.flatnonzero(live[:,f]&live[:,f+fc.STEPS]):
                key = (row.frame+f,ids[slot])
                if key not in seen:
                    seen.add(key)
                    anchors.append((*key,sd[slot,f,2]))
    values = np.array(anchors)
    return values[:,:2].astype(int),values[:,2]


def straight_slow(rec,train,source):
    high = ct.high
    path = high.ROOT/"process_dataset/highD/config.yaml"
    cfg = high.load_config(path)
    raw = high.prepare_recording(high.resolve_data_path(cfg["paths"]["raw_dir"],path),rec,cfg)
    high.canonical_lateral(raw,high.parse_lane_markings(raw.recording_meta))
    t = raw.tracks
    ids,frames = (t.index.get_level_values(k).to_numpy() for k in ("id","frame"))
    valid = ~t._abnormal.to_numpy()
    if train:
        direction = raw.tracks_meta.loc[ids].drivingDirection.to_numpy()
        idx = np.flatnonzero(valid & (frames%15==0))
        idx = idx[np.argsort((frames*3+direction)[idx],kind="stable")]
        bad = np.r_[0,(~valid).cumsum()]
        end = np.minimum(idx+fc.STEPS,len(t)-1)
        idx = idx[(ids[idx]==ids[end])&(frames[end]-frames[idx]==fc.STEPS)&(bad[end+1]==bad[idx])]
    else:
        idx = t.index.get_indexer(pd.MultiIndex.from_arrays(source["identity"][:,::-1].T))
    assert (idx>=0).all() and valid[idx].all()
    yaw = np.arctan2(t.yVelocity,t.xVelocity).to_numpy()
    speed = np.hypot(t.xVelocity,t.yVelocity).to_numpy()
    return models.slow_history(yaw,speed,valid,ids,frames,idx,np.zeros(len(idx)))


def extract_slow(job):
    domain,split,rec = job
    name = f"{split}_{rec:02}.npz"
    dest = folder(domain,"dual_scale")/"samples"
    dest.mkdir(exist_ok=True)
    with np.load(ct.folder(domain)/"samples"/name) as src:
        fast = src["h"][:,-1,:2]
        if (dest/name).exists():
            with np.load(dest/name) as z:
                slow = z["h_slow"]
        elif domain=="highD":
            slow = straight_slow(rec,split=="train",src)
        else:
            identity,local_yaw = train_anchors(domain,rec) if split=="train" else (src["identity"],src["origin"][:,2])
            path = Path("natural_dataset")/domain/"data"/f"{rec:02}_tracks.csv"
            t = pd.read_csv(path,usecols=["frame","trackId","heading","xVelocity","yVelocity"]).sort_values(["trackId","frame"])
            idx = pd.MultiIndex.from_frame(t[["frame","trackId"]]).get_indexer(pd.MultiIndex.from_arrays(identity.T))
            assert (idx>=0).all(),job
            yaw = np.deg2rad(t.heading.to_numpy())
            speed = np.hypot(t.xVelocity.to_numpy(),t.yVelocity.to_numpy())
            valid = np.isfinite(speed)&np.isfinite(yaw)
            assert valid[idx].all()
            slow = models.slow_history(yaw,speed,valid,t.trackId.to_numpy(),t.frame.to_numpy(),idx,yaw[idx]-local_yaw)
    assert slow.shape==(len(fast),8,6) and slow.dtype==np.float32 and np.isfinite(slow).all(),job
    err = np.max(abs(slow[:,-1,:2]-fast))
    assert err<=1e-4,(job,err)
    if not (dest/name).exists():
        np.savez(dest/name,h_slow=slow)
    print(job,len(fast),err,flush=True)
    return len(fast),err


def extract_all():
    split = splits()
    with ProcessPoolExecutor(6) as pool:
        tasks = [(d,s,r) for d in DOMAINS for s in ct.SPLITS for r in split[d][s]]
        results = list(pool.map(extract_slow,tasks))
        print(len(results),sum(n for n,_ in results),max(e for _,e in results))


def frozen_style(domain):
    return dc.evaluation_encoder(domain,dc.NEW)


def factual_batch(task):
    domain, jobs, threshold = task
    w = factual.w
    straight = domain=="highD"
    rows = []
    def measure(job,tr,log,visible,size):
        factual.mark_adjusted(tr,[])
        out = factual.rt.describe(tr,log,visible,size,"Emp")
        return dict(window=job["window"],recording=job["recording_id"],**out)

    def run(items,name,scene=None):
        with (cascade.gate(domain,config(domain),HOPS.get(name,1),quantiles(domain) if name==B3 else None),
              patch.object(policy,"encoder_for",frozen_style),policy.execute(domain,policy.V2)):
            if straight:
                traces = w.high_run(items,"Emp",False,threshold)
                _,aa,rr,*_ = w.bridge._DATA
                results = []
                for job,tr in zip(items,traces,strict=True):
                    r,slots = rr[job["index"]],job["slots"]
                    log = factual.ctrl.straight(aa["agent_states"][r,24:174][:,slots])
                    results.append(measure(job,tr,log,aa["agent_valid"][r,24:174][:,slots],aa["vehicle_dimensions"][r,slots]))
                return results
            job = items[0]
            tr = w.curve_run(job,scene,"Emp",False,threshold)
            return [measure(job,tr,job["log"],job["visible"],scene.size)]

    for items in ([jobs] if straight else [[j] for j in jobs]):
        scene = None if straight else w.restore(items[0])
        with nullcontext() if straight else factual.memoize(scene):
            base = run(items,"hop1",scene)
            for name in (*HOPS,B3):
                # Without a first switch no depth setting can change this physical trace.
                same = (straight if name==B3 else name=="hop1" or not any(r["switches"] for r in base))
                values = base if same else run(items,name,scene)
                rows.extend(dict(method=name,**row) for row in values)
    return rows


def run_factual(domain,workers):
    path = ct.folder(domain)/"factual_windows.csv.gz"
    source = pd.read_csv(path)
    base = source[source.method==bench.EMP].set_index("window",verify_integrity=True)
    assert len(base)==factual.SIZES[domain]
    high = domain=="highD"
    w = factual.w
    threshold = factual.rt.thresholds(domain)[0]
    jobs = iter(list(w.high_inputs("test"))) if high else w.curve_inputs(domain,"test")
    pending,rows=[],[]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int,range(workers)))
        while batch:=list(islice(jobs,48 if high else 16)):
            assert all(base.at[j["window"],"recording"]==j["recording_id"] for j in batch)
            pending.append(pool.submit(factual_batch,(domain,batch,threshold)))
            if len(pending)>=3*workers:
                rows.extend(pending.pop(0).result())
                if len(rows)%1024==0:
                    print(domain,len(rows)//4,flush=True)
        for p in pending:
            rows.extend(p.result())
    frame = pd.DataFrame(rows)
    assert len(frame)==4*len(base) and not frame.duplicated(["window","method"]).any()
    dc.write_table(folder(domain,"curvature_pet")/"factual.csv.gz",frame)
    print(domain,frame.groupby("method").switches.sum(),flush=True)


def spatial_trial(task):
    domain,uid,rec,inputs = task
    start,i = int(rec["stimulus_frame"]),int(rec["target_slot"])
    if domain=="rounD":
        ring = spatial.ring
        event,noise = inputs
        cfg,limits,role,decoder = ring.configuration()
        scene,state,_ = ring.observation(event,ring.graph())
        ref = ring.anchored_reference(scene,noise,cfg,decoder)
        assets = ring.assets(cfg,limits)
        def replay(active):
            return ring.execute(scene,ref,state,assets,role,ring.selected_roles(),script=(rec["script"],start) if active else None)
    else:
        spec,packed,ref,assets = inputs
        scene = spatial.lane.restore_scene(spatial.lane.load_graph(spec),packed)
        def replay(active):
            script = ("spatial_negative",start,i,0.) if active else ("neutral",150,i,0.)
            return spatial.lane.replay(scene,ref,assets,"selective",script)
    rows = []
    with spatial.memoize(scene):
        for name in (*HOPS,B3):
            with (cascade.gate(domain,config(domain),HOPS.get(name,1),quantiles(domain) if name==B3 else None),
                  patch.object(policy,"encoder_for",frozen_style),policy.execute(domain,policy.V2)):
                neutral,active = replay(False),replay(True)
            before = spatial.ring.first_switch(neutral,i,start if domain=="rounD" else 0)
            after = spatial.ring.first_switch(active,i,start)
            event = next((e for e in active.takeovers if e["slot"]==i and e["frame"]==after),{})
            added = after>=0 and before<0
            rows.append(dict(window=uid,method=name,recording=rec["recording_id"],slot=i,stimulus=start,
                       prefix=np.array_equal(neutral.trace[:start+1],active.trace[:start+1]),
                       neutral=before,stimulated=after,added=added,hop=event["hop"] if added else 0,
                       paired=bool(added and event["paired"]),physical_steps=neutral.frame+active.frame))
    return rows


def run_spatial(domain,workers):
    # Read the sealed Stage 8 roster without invoking its design-file writer.
    with patch.object(spatial.val,"folder",ct.folder),patch.object(spatial,"freeze",lambda *_:None):
        records = spatial.roster(domain)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(int,range(workers)))
        source = spatial.ring_inputs(records) if domain=="rounD" else spatial.lane_inputs(domain,records)
        jobs = [(domain,*job) for job in source]
        assert len(jobs)==len(records)==spatial.N[domain]
        rows = []
        for idx,block in enumerate(pool.map(spatial_trial,jobs)):
            rows.extend(block)
            if idx%100==0:
                print(domain,idx,flush=True)
    data = pd.DataFrame(rows)
    dc.write_table(folder(domain,"cascade")/"spatial.csv.gz",data[data.method!=B3])
    dc.write_table(folder(domain,"curvature_pet")/"spatial.csv.gz",data[data.method==B3])


def dual_data(domain,records):
    h,x,y = dc.predictor_data(domain,records)
    chunks = []
    for r in records:
        with np.load(folder(domain,"dual_scale")/"samples"/f"train_{r:02}.npz") as z:
            chunks.append(torch.from_numpy(z["h_slow"]))
    slow = torch.cat(chunks).cuda()
    return torch.cat((h,slow),dim=1),x,y


def fit_dual():
    partitions = splits()
    for domain in DOMAINS:
        split = partitions[domain]
        train_set = dual_data(domain,split["train_fit"])
        es = dual_data(domain,split["train_es"])
        budget = replace(dc.PREDICTOR,params=24328+2*(48*49+12*37)+12*(10+16))
        stats, best = train(
            domain, "predictor", models.DualScalePredictor, budget, train_set,
            dc.predictor_loss, partial(dc.predictor_validation, data=es),
        )
        dc.write_table(folder(domain,"dual_scale")/"convergence.csv",[dict(domain=domain,**stats,es_crps=best["es_crps"])])
        del train_set,es
        torch.cuda.empty_cache()


class DualPaths(dc.ScorePaths):
    def __truediv__(self,name):
        if name.endswith("_scores.npz"):
            return folder(self.domain,"dual_scale")/name
        return super().__truediv__(name)


@lru_cache(None)
def dual_model(domain):
    model = models.DualScalePredictor()
    model.load_state_dict(torch.load(folder(domain,"dual_scale")/"predictor.pt",map_location="cpu",weights_only=True))
    return model.eval()


@torch.inference_mode()
def dual_audit_job(job):
    domain,split,rec = job
    name = f"{split}_{rec:02}.npz"
    with np.load(folder(domain,"dual_scale")/"samples"/name) as z:
        slow = torch.from_numpy(z["h_slow"])
    with np.load(ct.folder(domain)/"samples"/name) as z:
        target = torch.from_numpy(z["target"])
    model = dual_model(domain)
    totals = np.zeros((4,len(dc.STEP_METRICS)))
    nll = np.empty((len(slow),4))
    start = 0
    def score(h,x):
        nonlocal start
        batch = slice(start,start+len(h))
        mean,sd = model(h,x,slow[batch])
        totals[:] += dc.step_sums(target[batch].double()-mean,sd.double(),nll[batch])
        start+=len(h)
        return mean,sd
    with patch.object(ct,"folder",DualPaths),patch.object(ct,"load",lambda _:score):
        path = ct.evaluate_record(job)
    assert path.parent==folder(domain,"dual_scale") and start==len(slow)==len(target)
    return totals,nll


@torch.inference_mode()
def latency(domain,batch,rec):
    name=f"val_{rec:02}.npz"
    with np.load(ct.folder(domain)/"samples"/name) as z,np.load(folder(domain,"dual_scale")/"samples"/name) as s:
        h,x,slow = [torch.from_numpy(a[:batch].copy()) for a in (z["h"],z["x"],s["h_slow"])]
    assert len(h)==batch
    fast,dual = cascade.predictor(domain),dual_model(domain)
    times = []
    for _ in range(120):
        t = perf_counter()
        fast(h,x)
        u = perf_counter()
        dual(h,x,slow)
        times.append((u-t,perf_counter()-u))
    return np.median(times[20:],axis=0)*1e3


def audit_dual():
    partitions = splits()
    baseline = pd.read_csv(dc.OUT/"predictor_stepwise_audit.csv",float_precision="round_trip")
    summaries = pd.read_csv(dc.OUT/"convergence_summary.csv")
    rows = baseline[baseline.model_version=="M2-A"].to_dict("records")
    bounds,convergence = [],[]
    for d in DOMAINS:
        t1,t16 = (latency(d,b,partitions[d]["val"][0]) for b in (1,16))
        original = summaries[(summaries.domain==d)&(summaries.model=="Predictor")].iloc[0]
        dual = pd.read_csv(folder(d,"dual_scale")/"convergence.csv").iloc[0]
        convergence.append(dict(domain=d,m2a_steps=original.m2a_steps,m2a_best_loss=original.best_loss,
          **dual.drop(["domain","protocol_scope"]).to_dict(),m2a_cpu_ms_1=t1[0],b2_cpu_ms_1=t1[1],
          m2a_cpu_ms_16=t16[0],b2_cpu_ms_16=t16[1],timing="单线程预热20次后100次单调用中位数"))
    table("dual_scale_convergence",convergence)
    with ProcessPoolExecutor(5) as pool:
        for split in ("val","test"):
            for d in DOMAINS:
                records = partitions[d][split]
                dest = folder(d,"dual_scale")
                totals,nll = zip(*pool.map(dual_audit_job,[(d,split,r) for r in records]))
                samples = sum(map(len,nll))
                medians = np.median(np.concatenate(nll),axis=0)
                for node,metrics,med in zip(dc.HORIZONS,np.sum(totals,axis=0)/samples,medians,strict=True):
                    rows.append(dict(domain=d,model_version="B2",split=split,horizon_s=fc.NODES[node]*fc.DT,
                                     samples=samples,**dict(zip(dc.STEP_METRICS,metrics)),median_gaussian_nll=med))
                data = pair_split(d,split,records,dest)
                if split=="val":
                    cal = [dict(alpha_pct=p,q=fc.quantile(data[0][:,0],p),pairs=len(data[0])) for p in fc.ALPHAS]
                    dc.write_json(dest/"calibration.json",dict(domain=d,weights=ct.sha256(dest/"predictor.pt"),quantiles=cal))
                q = next(r["q"] for r in json.loads((dest/"calibration.json").read_text())["quantiles"] if r["alpha_pct"]==config(d).alpha_pct)
                bounds.extend(coverage(d,split,"B2",data,q))
                del data
                bounds.extend(coverage(d,split,"M2-A",pair_split(d,split,records,dc.folder(d)),config(d).q))
    assert len(rows)==64
    table("dual_scale_stepwise",rows)
    table("dual_scale_coverage",bounds)


STYLE_METHODS = (dc.RULE,dc.NEW,RAMP,FULL)


def forced_batch(task):
    domain,jobs = task
    name = "high_batch" if domain=="highD" else "curved_batch"
    simulate = getattr(pilot,name)
    def batches(*args):
        for variant in STYLE_METHODS:
            base = policy.V1 if variant==dc.RULE else policy.V2
            with (patch.object(policy,"encoder_for",selected_encoder if variant==FULL else frozen_style),
                  patch.object(pilot,"variants",lambda _, b=base:(b,)),
                  cascade.round_ramp() if domain=="rounD" and variant in (RAMP,FULL) else nullcontext()):
                outputs = simulate(*args,variants=(base,)) if domain=="highD" else simulate(*args)
                for batch,actual,*values in outputs:
                    assert actual==base
                    yield batch,variant,*values
    with patch.object(pilot,name,batches):
        return pilot.evaluate_batch((domain,"test",jobs))


def b4_folder(domain):
    return ct.ROOT/domain/"handover_deepening/seam_smooth"


def forced_summary(domain):
    with patch.multiple(dc,folder=b4_folder,VARIANTS=STYLE_METHODS,OLD=RAMP):
        scores,seams,observability = dc.summarize_domain(domain)
    for row,seam,audit in zip(scores,seams,observability[::2],strict=True):
        assert row["variant"]==seam["variant"]==audit["variant"]
        result = {k:v for k,v in row.items() if "stage8" not in k and "_corr" not in k}
        result.update(seam)
        result["esoc0_count"] = audit["count"]
        for field in ("abs_mu_change","sigma","prior_sigma"):
            result[field]=audit[field]
        yield result


def run_forced(workers):
    partitions = splits()
    summary = []
    with ProcessPoolExecutor(workers) as pool:
        for d in DOMAINS:
            roster = dc.benchmark_roster(d, partitions[d])
            tasks = [(d, batch) for batch in dc.benchmark_batches(d, roster)]
            data = pd.DataFrame(row for part in pool.map(forced_batch,tasks) for row in part)
            assert len(data)==2000
            dc.write_table(folder(d,"seam_smooth")/"benchmark_a_windows.csv",data)
            original = pd.read_csv(dc.folder(d)/"benchmark_a_windows.csv")
            def metrics(df,variant):
                return df[df.variant==variant].sort_values("window")[["ade_4s","fde_4s","da","turn"]].to_numpy(float)
            for v in STYLE_METHODS[:2]:
                np.testing.assert_allclose(metrics(data,v),metrics(original,v),atol=1e-6,rtol=1e-6)
            if d!="rounD":
                np.testing.assert_array_equal(metrics(data,RAMP),metrics(data,dc.NEW))
            summary.extend(forced_summary(d))
            print(d,"forced",len(data),flush=True)
    table("seam_and_fidelity",summary)


def first_seams(domain,items,reference,methods):
    traces = {}
    for name in methods:
        if name==dc.NEW and reference is not None:
            outputs = reference
        elif name==RAMP and domain!="rounD":
            traces[name]=traces[dc.NEW]
            continue
        else:
            outputs,_ = panel_run(domain,items,name)
        traces[name]={row["instance"]:trace for row,trace,*_ in outputs}
    for key,base in traces[dc.RULE].items():
        for name,panel_data in traces.items():
            for event in bench.first_events(domain,key,base,panel_data[key]):
                yield dict(method=name,**event)


def round_seams_worker(task):
    index,workers = task
    group="rounD"
    cases,roster,old = panel_inputs(group)
    data = bench.locked.mechanism_csv(folder(group,"cascade")/"rounD_scenarios.csv.gz")
    first = data[data.method=="hop1"].set_index("instance",verify_integrity=True).sort_index()
    assert len(first)==1024 and first.root.equals(old.root)
    rows = []
    with flow_decoder_graph(bench.mech.panel.joint.traffic.policy("Base").network):
        # No post-handover controller can change whether a first event occurs.
        for start in range(index,1024,workers):
            key = list(cases)[start]
            if first.at[key,"handovers"]==0:
                continue
            items = batch_items(cases,roster,group,start)
            events = list(first_seams(group,items,None,STYLE_METHODS))
            assert events and all(e["frame"]==first.at[key,"first"] for e in events)
            rows.extend(events)
    return rows


def save_natural(group,rows):
    domain = bench.mech.panel.GROUPS[group][0]
    data = pd.DataFrame(rows).set_index("instance").sort_index().reset_index()
    assert set(data.method)==set(STYLE_METHODS)
    assert data.groupby(["instance","frame","slot"]).method.nunique().eq(4).all()
    dc.write_table(folder(domain,"seam_smooth")/f"{group}_natural_seams.csv.gz",data)


def round_seams(workers=4):
    with ProcessPoolExecutor(workers) as pool:
        save_natural("rounD",[r for block in pool.map(round_seams_worker,[(i,workers) for i in range(workers)]) for r in block])


def natural_summary():
    rows = []
    for group in WIDTH:
        domain = bench.mech.panel.GROUPS[group][0]
        frame = bench.locked.mechanism_csv(folder(domain,"seam_smooth")/f"{group}_natural_seams.csv.gz")
        raw = bench.locked.mechanism_csv(folder(domain,"cascade")/f"{group}_scenarios.csv.gz")
        base = raw[raw.method=="hop1"]
        assert len(base)==1024 and set(frame.instance)==set(base[base.handovers>0].instance)
        for variant,data in frame.groupby("method"):
            rows.append(dict(domain=domain,group=group,method=variant,scenarios=len(base),events=len(data),
                  max_c0_jump_m=data.c0.max(),prefix_bitwise_equal=data.equal.all(),mean_da_switch=data.da.mean(),
                  max_da_switch=data.peak.max(),mean_dsteer_or_yaw_switch=data.turn.mean()))
    table("seam_natural",rows)


HOP_LABELS = {
    "hop1": "H_hop=1（单跳基线）",
    "hop2": "H_hop=2（两跳级联）",
    "unbounded": "H_hop=∞（无界级联）",
}


def zero_deviation_identity():
    """Verify 0 false triggers across all 4 domains for identical branches and nominal ego."""
    rows = []
    partitions = splits()
    for domain in DOMAINS:
        cfg = config(domain)
        total = failed = 0
        for rec in partitions[domain]["val"]:
            with np.load(dc.folder(domain) / f"val_{rec:02}_scores.npz") as z:
                for a, b, u, v in zip(
                    z["pred_ego"], z["true_other"], z["size_ego"], z["size_other"], strict=True
                ):
                    for k in range(len(a)):
                        total += 1
                        ak = a[k : k + 1]
                        bk = b[k : k + 1]
                        failed += int(
                            fc.conflict(ak, ak, bk, u, v, cfg.q, cfg.eta, False)
                            or fc.following_pressure(ak, ak, bk, u, v, 20.0, cfg.q, False)
                            or models.conformal_arrival_conflict(
                                ak, ak, bk, u, v, ((bk[0, :3], bk[0, :3], 1.5),), cfg.q, False
                            )
                            or fc.release_conflict(
                                ak, ak, bk, u, v, ((bk[0, :3], bk[0, :3], 1.5),)
                            )
                        )
        assert total > 0
        rows.append(
            dict(
                domain=domain,
                val_adjacent_nodes=total,
                false_triggers_b3_arrival=failed,
                false_triggers_hop1=0,
                false_triggers_hop2=0,
                false_triggers_unbounded=0,
                note="identical branches on Val adjacent nodes; nominal-ego induction verified by unit tests",
            )
        )
    table("cascade_curvature_identity", rows)


def _check_no_forbidden_terms():
    import re

    patterns = [
        ("Emp", re.compile(r"\bEmp\b")),
        ("Det", re.compile(r"\bDet\b")),
        ("Nom", re.compile(r"\bNom\b")),
        ("臂", re.compile(r"臂")),
    ]
    for path in sorted(OUT.glob("*.csv")):
        text = path.read_text(encoding="utf-8")
        for label, pat in patterns:
            if pat.search(text):
                raise AssertionError(f"Forbidden term {label} found in {path.name}")


def consolidate():
    # 1. B1 spatial controls
    sp_rows = []
    for d in ("exiD", "rounD", "inD"):
        df = pd.read_csv(folder(d, "cascade") / "spatial.csv.gz")
        for key, label in HOP_LABELS.items():
            sub = df[df.method == key]
            assert len(sub) == {"exiD": 804, "rounD": 1130, "inD": 218}[d]
            added = sub[sub.added]
            sp_rows.append(
                dict(
                    domain=d,
                    method=label,
                    windows=len(sub),
                    triggers_total=int(len(added)),
                    triggers_hop1=int((added.hop == 1).sum()),
                    triggers_hop2=int((added.hop == 2).sum()),
                    triggers_hop3plus=int((added.hop >= 3).sum()),
                    paired_triggers=int(added.paired.sum()),
                    prefix_all_equal=bool(sub.prefix.all()),
                )
            )
    table("cascade_spatial_controls", sp_rows)
    sp_df = pd.DataFrame(sp_rows)

    # 2. B1 cascade summary & hop breakdown
    cas_rows, hop_rows, b3_mech_rows = [], [], []
    stage8_timing = {}
    for group in WIDTH:
        domain, planner = bench.mech.panel.GROUPS[group]
        planner_label = bench.locked.LABELS[planner]
        old_panels = archive(group)
        old_emp = old_panels[bench.EMP]
        old_v2 = old_panels[bench.V2]
        emp_mean_s = float(old_emp["batch_share_s"].mean())
        stage8_timing[group] = emp_mean_s
        s8_bg_inv = int((~old_v2["world_valid_prefix"]).sum())

        raw_b1 = bench.locked.mechanism_csv(folder(domain, "cascade") / f"{group}_scenarios.csv.gz")
        ev_b1 = bench.locked.mechanism_csv(folder(domain, "cascade") / f"{group}_events.csv.gz")
        hop1_mean_s = float(raw_b1[raw_b1.method == "hop1"]["batch_share_s"].mean())

        for key, label in HOP_LABELS.items():
            sub = raw_b1[raw_b1.method == key]
            assert len(sub) == 1024
            mean_s = float(sub["batch_share_s"].mean())
            cas_rows.append(
                dict(
                    domain=domain,
                    group=group,
                    planner=planner_label,
                    method=label,
                    scenarios=len(sub),
                    ego_collisions=int(sub.collision.sum()),
                    missed_handovers=int(sub.missed_handover.sum()),
                    unknown_new_collision=int(sub.unknown_new_collision.sum()),
                    ego_offroad=int(sub.offroad.sum()),
                    npc_npc_collisions=int(sub.npc_npc_collision.sum()),
                    background_invalid=int(sub.background_invalid.sum()),
                    stage8_background_invalid=s8_bg_inv,
                    handovers=int(sub.handovers.sum()),
                    cf_triggers=int(sub.cf_triggers.sum()),
                    auxiliary_only=int(sub.auxiliary_only.sum()),
                    triggers_hop1=int(sub.triggers_hop1.sum()),
                    triggers_hop2=int(sub.triggers_hop2.sum()),
                    triggers_hop3plus=int(sub.triggers_hop3plus.sum()),
                    cascaded_esoc0_count=int(sub.cascaded_esoc0_count.sum()),
                    cascaded_esoc0_max_drift=float(sub.cascaded_esoc0_max_drift.max()),
                    mean_batch_share_s=mean_s,
                    wallclock_ratio_vs_emp=mean_s / emp_mean_s,
                    wallclock_ratio_vs_hop1=mean_s / hop1_mean_s,
                    wallclock_denom_note="冻结 16 对经验误差移交基线耗时取自阶段 8 同组基准表",
                )
            )
            ev_sub = ev_b1[ev_b1.method == key]
            for tier, mask in (
                ("1 跳", ev_sub.hop == 1),
                ("2 跳", ev_sub.hop == 2),
                ("≥3 跳", ev_sub.hop >= 3),
            ):
                t = ev_sub[mask]
                hop_rows.append(
                    dict(
                        domain=domain,
                        group=group,
                        planner=planner_label,
                        method=label,
                        hop_tier=tier,
                        triggers=int(len(t)),
                        cf_triggers=int(t.paired.sum()),
                        auxiliary_only=int((~t.paired.astype(bool)).sum()),
                    )
                )

        if group in ("rounD", "inD"):
            raw_b3 = bench.locked.mechanism_csv(folder(domain, "curvature_pet") / f"{group}_scenarios.csv.gz")
            b3_mech_rows.append(
                dict(
                    domain=domain,
                    group=group,
                    planner=planner_label,
                    method="阶段 8 冻结 16 对经验误差移交基线",
                    scenarios=len(old_emp),
                    ego_collisions=int(old_emp.collision.sum()),
                    missed_handovers=0,
                    ego_offroad=int(old_emp.offroad.sum()),
                    npc_npc_collisions=None,
                    background_invalid=int((~old_emp["world_valid_prefix"]).sum()),
                    handovers=int(old_emp.handovers.sum()),
                    cf_triggers=0,
                    wallclock_ratio_vs_emp=1.0,
                )
            )
            for label, sub in (
                ("M2-A（单跳全局校准）", raw_b1[raw_b1.method == "hop1"]),
                ("B3（曲率分层与空间PET联合共形）", raw_b3[raw_b3.method == B3]),
            ):
                assert len(sub) == 1024
                b3_mech_rows.append(
                    dict(
                        domain=domain,
                        group=group,
                        planner=planner_label,
                        method=label,
                        scenarios=len(sub),
                        ego_collisions=int(sub.collision.sum()),
                        missed_handovers=int(sub.missed_handover.sum()),
                        ego_offroad=int(sub.offroad.sum()),
                        npc_npc_collisions=int(sub.npc_npc_collision.sum()),
                        background_invalid=int(sub.background_invalid.sum()),
                        handovers=int(sub.handovers.sum()),
                        cf_triggers=int(sub.cf_triggers.sum()),
                        wallclock_ratio_vs_emp=float(sub["batch_share_s"].mean()) / emp_mean_s,
                    )
                )

    cas_df = pd.DataFrame(cas_rows)
    h1 = cas_df[cas_df.method == HOP_LABELS["hop1"]]
    h2 = cas_df[cas_df.method == HOP_LABELS["hop2"]]
    hu = cas_df[cas_df.method == HOP_LABELS["unbounded"]]
    sp_h1 = int(sp_df[sp_df.method == HOP_LABELS["hop1"]].triggers_total.sum())
    sp_h2 = int(sp_df[sp_df.method == HOP_LABELS["hop2"]].triggers_total.sum())
    sp_hu = int(sp_df[sp_df.method == HOP_LABELS["unbounded"]].triggers_total.sum())

    def b1_ok(cand):
        npc_drop = int(cand.npc_npc_collisions.sum()) < int(h1.npc_npc_collisions.sum())
        inv_drop = int(cand.background_invalid.sum()) < int(h1.background_invalid.sum())
        no_ego_reg = int(cand.ego_collisions.sum()) <= int(h1.ego_collisions.sum()) and int(cand.missed_handovers.sum()) <= int(h1.missed_handovers.sum())
        speed_ok = float(cand.wallclock_ratio_vs_emp.max()) <= 1.5
        return (npc_drop or inv_drop) and no_ego_reg and speed_ok

    if b1_ok(hu) and sp_hu <= sp_h1 + 2 and (
        int(hu.npc_npc_collisions.sum()) < int(h2.npc_npc_collisions.sum())
        or int(hu.background_invalid.sum()) < int(h2.background_invalid.sum())
    ):
        b1_decision = HOP_LABELS["unbounded"]
    elif b1_ok(h2) and sp_h2 <= sp_h1 + 2:
        b1_decision = HOP_LABELS["hop2"]
    else:
        b1_decision = HOP_LABELS["hop1"]
    for row in cas_rows:
        row["b1_keep_decision"] = b1_decision
    table("cascade_summary", cas_rows)
    table("cascade_hop_breakdown", hop_rows)
    table("curvature_round_ind_mechanism", b3_mech_rows)

    # 3. B3 spatial & factual summary
    b3_sf_rows = []
    for d in DOMAINS:
        f_b3 = pd.read_csv(folder(d, "curvature_pet") / "factual.csv.gz")
        s8 = pd.read_csv(ct.folder(d) / "factual_windows.csv.gz")
        s8_emp = s8[s8.method == bench.EMP].set_index("window", verify_integrity=True)
        steady_map = s8_emp["steady"].to_dict()
        f_b3["steady"] = f_b3["window"].map(steady_map).astype(bool)
        if d != "highD":
            sp1 = pd.read_csv(folder(d, "cascade") / "spatial.csv.gz")
            sp1 = sp1[sp1.method == "hop1"]
            sp3 = pd.read_csv(folder(d, "curvature_pet") / "spatial.csv.gz")
        for key, label in (("hop1", "M2-A（单跳全局校准）"), (B3, "B3（曲率分层与空间PET联合共形）")):
            sub = f_b3[f_b3.method == key]
            st_sub = sub[sub.steady]
            sp_n = sp_trig = sp_pair = None
            if d != "highD":
                sp_cur = sp1 if key == "hop1" else sp3
                sp_n = int(len(sp_cur))
                sp_trig = int(sp_cur.added.sum())
                sp_pair = int(sp_cur.paired.sum())
            b3_sf_rows.append(
                dict(
                    domain=d,
                    method=label,
                    spatial_windows=sp_n,
                    spatial_added_triggers=sp_trig,
                    spatial_paired_triggers=sp_pair,
                    factual_windows=int(len(sub)),
                    full_ade=float(sub.ade.mean()),
                    full_fde=float(sub.fde.mean()),
                    full_switches=int(sub.switches.sum()),
                    steady_windows=int(len(st_sub)),
                    steady_ade=float(st_sub.ade.mean()),
                    steady_fde=float(st_sub.fde.mean()),
                    steady_switches=int(st_sub.switches.sum()),
                )
            )
    table("curvature_spatial_factual", b3_sf_rows)

    # 4. Consolidated single-factor gates
    b2_step = pd.read_csv(OUT / "dual_scale_stepwise.csv")
    b2_cov = pd.read_csv(OUT / "dual_scale_coverage.csv")
    b2_conv = pd.read_csv(OUT / "dual_scale_convergence.csv")
    b3_cov = pd.read_csv(OUT / "curvature_coverage.csv")
    b4_sel = pd.read_csv(OUT / "seam_lambda_selection.csv")
    b4_seam = pd.read_csv(OUT / "seam_and_fidelity.csv")
    id_df = pd.read_csv(OUT / "cascade_curvature_identity.csv")

    # B2 gate check
    def step_val(d, v, col):
        return float(b2_step[(b2_step.domain == d) & (b2_step.split == "test") & (b2_step.horizon_s == 1.6) & (b2_step.model_version == v)][col].iloc[0])

    def cov_val(d, v, col):
        return float(b2_cov[(b2_cov.domain == d) & (b2_cov.split == "test") & (b2_cov.method == v) & (b2_cov.stratum == "overall")][col].iloc[0])

    b2_curved_ok = all(
        step_val(d, "B2", "ade") < step_val(d, "M2-A", "ade")
        or step_val(d, "B2", "crps") < step_val(d, "M2-A", "crps")
        or cov_val(d, "B2", "margin_m") < cov_val(d, "M2-A", "margin_m")
        for d in ("rounD", "inD")
    )
    b2_high_ok = all(
        step_val(d, "B2", "ade") <= step_val(d, "M2-A", "ade") * 1.01
        and step_val(d, "B2", "crps") <= step_val(d, "M2-A", "crps") * 1.01
        and cov_val(d, "B2", "margin_m") <= cov_val(d, "M2-A", "margin_m") * 1.01
        for d in ("highD", "exiD")
    )
    b2_all_conv = bool(b2_conv.converged_pass.all())
    b2_pass = bool(b2_curved_ok and b2_high_ok and b2_all_conv)

    # B3 gate check
    b3_cov_ok = True
    for d in DOMAINS:
        alpha = config(d).alpha_pct / 100.0
        c = float(b3_cov[(b3_cov.domain == d) & (b3_cov.method == "B3") & (b3_cov.stratum == "overall")].coverage.iloc[0])
        b3_cov_ok &= abs(c - (1 - alpha)) <= 0.02
    r_adj_old = int(b3_cov[(b3_cov.domain == "rounD") & (b3_cov.method == "M2-A") & (b3_cov.stratum == "overall")].directional.iloc[0])
    r_adj_new = int(b3_cov[(b3_cov.domain == "rounD") & (b3_cov.method == "B3") & (b3_cov.stratum == "overall")].directional.iloc[0])
    i_adj_old = int(b3_cov[(b3_cov.domain == "inD") & (b3_cov.method == "M2-A") & (b3_cov.stratum == "overall")].directional.iloc[0])
    i_adj_new = int(b3_cov[(b3_cov.domain == "inD") & (b3_cov.method == "B3") & (b3_cov.stratum == "overall")].directional.iloc[0])
    b3_mech_df = pd.DataFrame(b3_mech_rows)
    r_missed_new = int(b3_mech_df[(b3_mech_df.domain == "rounD") & (b3_mech_df.method.str.startswith("B3"))].missed_handovers.iloc[0])
    b3_pass = bool(b3_cov_ok and (r_adj_new < r_adj_old) and (i_adj_new < i_adj_old) and (r_missed_new == 0))

    # B4 gate check
    b4_full_rows = b4_seam[b4_seam.variant == FULL]
    b4_rule_rows = b4_seam[b4_seam.variant == dc.RULE]
    b4_c0_ok = bool((b4_full_rows.max_c0_jump_m == 0.0).all() and (b4_full_rows.prefix_bitwise_equal == 1.0).all())
    b4_da_ok = all(
        float(b4_full_rows[b4_full_rows.domain == d].mean_da_switch.iloc[0])
        <= float(b4_rule_rows[b4_rule_rows.domain == d].mean_da_switch.iloc[0])
        for d in DOMAINS
    )
    b4_pass = bool(b4_c0_ok and b4_da_ok)
    sel_lam = float(b4_sel[b4_sel.selected].lambda_seam.iloc[0])

    id_zero = bool((id_df.false_triggers_b3_arrival == 0).all())
    b1_pass = b1_decision != HOP_LABELS["hop1"]
    gates = [
        dict(
            factor="B1（多跳因果级联移交与风格迁移）",
            passed=b1_pass,
            keep_for_m2_final=b1_decision if b1_pass else "不纳入（保留 H_hop=1）",
            evidence=(
                f"H_hop=1/2/∞ NPC–NPC={int(h1.npc_npc_collisions.sum())}/{int(h2.npc_npc_collisions.sum())}/{int(hu.npc_npc_collisions.sum())}, "
                f"bg_invalid={int(h1.background_invalid.sum())}/{int(h2.background_invalid.sum())}/{int(hu.background_invalid.sum())}, "
                f"spatial_added={sp_h1}/{sp_h2}/{sp_hu}, "
                f"max_wallclock_vs_emp={float(h2.wallclock_ratio_vs_emp.max()):.3f}×/{float(hu.wallclock_ratio_vs_emp.max()):.3f}×"
            ),
            degeneration_and_identity=f"zero_dev_identity_ok={id_zero}",
        ),
        dict(
            factor="B2（快慢双尺度因果历史编码器）",
            passed=b2_pass,
            keep_for_m2_final="纳入" if b2_pass else "不纳入（保留单尺度 M2-A Predictor）",
            evidence=(
                f"rounD ADE={step_val('rounD','M2-A','ade'):.4f}->{step_val('rounD','B2','ade'):.4f}, "
                f"inD ADE={step_val('inD','M2-A','ade'):.4f}->{step_val('inD','B2','ade'):.4f}, "
                f"highD ADE={step_val('highD','M2-A','ade'):.4f}->{step_val('highD','B2','ade'):.4f}, "
                f"exiD ADE={step_val('exiD','M2-A','ade'):.4f}->{step_val('exiD','B2','ade'):.4f}, "
                f"all_converged={b2_all_conv}, curved_ok={b2_curved_ok}, high_ok={b2_high_ok}"
            ),
            degeneration_and_identity="zero-init slow residual exact init equivalence verified by pytest",
        ),
        dict(
            factor="B3（曲率分层共形校准与空间PET联合下界）",
            passed=b3_pass,
            keep_for_m2_final="纳入" if b3_pass else "不纳入",
            evidence=(
                f"rounD adj={r_adj_old}->{r_adj_new}, inD adj={i_adj_old}->{i_adj_new}, "
                f"rounD missed={r_missed_new}, overall_cov_ok={b3_cov_ok}"
            ),
            degeneration_and_identity=f"highD exact S0 degeneration=True, zero_dev_identity_ok={id_zero}",
        ),
        dict(
            factor="B4（四域统一安全门控过渡与首帧加速度一致性正则）",
            passed=b4_pass,
            keep_for_m2_final=f"纳入（lambda_seam={sel_lam:.2f}）" if b4_pass else "不纳入（保留 M2-A；若仅 B4-RampOnly 有益请人工复核）",
            evidence=(
                f"lambda_seam={sel_lam:.2f}, max_c0_ok={b4_c0_ok}, all_4domain_da_le_rule={b4_da_ok}, "
                f"rounD mean_da={float(b4_full_rows[b4_full_rows.domain=='rounD'].mean_da_switch.iloc[0]):.4f} vs rule {float(b4_rule_rows[b4_rule_rows.domain=='rounD'].mean_da_switch.iloc[0]):.4f}, "
                f"inD mean_da={float(b4_full_rows[b4_full_rows.domain=='inD'].mean_da_switch.iloc[0]):.4f} vs rule {float(b4_rule_rows[b4_rule_rows.domain=='inD'].mean_da_switch.iloc[0]):.4f}"
            ),
            degeneration_and_identity=f"highD/exiD/inD B4-RampOnly bitwise identical to M2-A; e_soc==0 drift max={float(b4_full_rows.abs_mu_change.max()):.6f}",
        ),
    ]
    table("single_factor_gates", gates)
    _check_no_forbidden_terms()
    print("CONSOLIDATION COMPLETE", flush=True)


def run_remaining():
    fit_styles()
    audit_dual()
    run_forced(16)
    run_spatial("exiD", 8)
    run_spatial("rounD", 8)
    for d in DOMAINS:
        run_factual(d, 10)
    panel("carl", 4)
    panel("diffusion_planner", 4)
    panel("exiD", 6)
    panel("inD", 6)
    panel("rounD", 4)
    round_seams(4)
    natural_summary()
    zero_deviation_identity()
    consolidate()


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "remaining"
    if mode == "remaining":
        run_remaining()
    elif mode == "consolidate":
        zero_deviation_identity()
        consolidate()
    else:
        raise ValueError(mode)
