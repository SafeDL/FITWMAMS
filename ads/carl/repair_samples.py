"""Lazy, hash-checked CaRL observations with explicit training identities."""

from functools import lru_cache

import numpy as np
import torch

from ads.carl.repair_interaction import CONTEXT_SIZE
from ads.carl.repair_protocol import native_manifest, read, verify
from ads.common.instances import GeneratedInstance


class Samples:
    def __init__(self,entries,*,domain):
        if domain not in ('native','correction','keep','suffix'):
            raise ValueError('Unknown CaRL learning material domain')
        self.entries,self.domain=entries,domain
        self.metadata=[]
        for j,row in enumerate(entries):
            if domain=="native":
                source=row["source"]
                if source["purpose"]!="replay":
                    raise ValueError("Native development cannot enter training")
                self.metadata.append(dict(scene_id=source["token"],instance_id=source["token"],
                                          purpose="repair",frame_id=0,entry=j,anchor=0))
                continue
            if domain=="correction":
                count=len(row["frame_ids"])
                root=row["root_id"]
                if not row["qualified"]:
                    raise ValueError("Unqualified correction")
                with np.load(verify(row['anchor_labels'])) as labels:
                    eligible = labels['eligible']
                    braking = labels['critical_window']
                    actions = labels['action']
                    masks = labels['action_mask']
            elif domain=='keep':
                root=row["root"]
                # Read small annotation arrays; leave the BEV tensors lazy.
                with np.load(verify(row['anchor_labels'])) as labels:
                    braking=labels['critical_window']
                    following=labels['following_braking']
                    lateral=labels['lateral_avoidance']
                    free_flow=labels['free_flow']
                    open_road=labels['open_road_overbraking']
                    count=len(braking)
                    masks=np.column_stack((~open_road, np.ones(count, dtype=bool)))
            else:
                root=row['root']
                count=len(row['frame_ids'])
                braking=np.zeros(count,bool)
                masks=np.ones((count,2),bool)
                with np.load(verify(row['anchor_labels'])) as labels:
                    eligible=labels['eligible']
            for i in range(count):
                if domain in ('correction','suffix') and not eligible[i]:
                    continue
                self.metadata.append(dict(scene_id=root,instance_id=row["instance_id"],purpose="repair",
                                          frame_id=int(row.get("frame_ids",range(0,5*count,5))[i]),
                                          entry=j,anchor=i,critical_window=bool(braking[i]),
                                          following_braking=bool(following[i]) if domain=='keep' else False,
                                          lateral_avoidance=bool(lateral[i]) if domain=='keep' else False,
                                          free_flow=bool(free_flow[i]) if domain=='keep' else False,
                                          open_road_overbraking=bool(open_road[i]) if domain=='keep' else False,
                                          action_mask=tuple(bool(v) for v in masks[i]),
                                          action=str(actions[i]) if domain=='correction' else 'retention',
                                          stage=str(int(row.get('frame_ids',range(0,5*count,5))[i])//10)))

    @lru_cache(maxsize=24)
    def arrays(self,j):
        row=self.entries[j]
        ref=row if self.domain=="native" else row["tensors"]
        path=verify(ref)
        with np.load(path) as z:
            return {k:z[k] for k in z.files if not k.startswith("diagnostic_") and k not in ("states","controls")}

    @lru_cache(maxsize=64)
    def length(self,j):
        row=self.entries[j]
        instance=GeneratedInstance.load(row["instance_path"] if self.domain=="correction" else verify(row["instance"]))
        return float(instance.event.vehicle_dimensions[0,0]),len(instance.event.soft_reference)

    @lru_cache(maxsize=128)
    def context(self, j):
        with np.load(verify(self.entries[j]['anchor_labels'])) as data:
            return data['interaction']

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self,i):
        meta=self.metadata[i]
        j,a=meta["entry"],meta["anchor"]
        data=self.arrays(j)
        if self.domain=="native":
            return {**meta,"features":dict(data,interaction=np.zeros(CONTEXT_SIZE,np.float32)),
                    "target":np.zeros(2,np.float32),"length":5.176,"steps":5}
        features={k[2:]:v[a] for k,v in data.items() if k.startswith("X/")}
        features["interaction"] = self.context(j)[a]
        length,horizon=self.length(j)
        return {**meta,"features":features,"target":data["Y"][a],"length":length,
                "steps":min(5,horizon-meta["frame_id"])}


def native():
    manifest=read(native_manifest())
    return Samples(manifest["scenes"]["replay"],domain="native")


def collate(samples,device):
    return dict(features={k:torch.as_tensor(np.stack([s["features"][k] for s in samples]),device=device)
                          for k in samples[0]["features"]},
                target=torch.as_tensor(np.stack([s["target"] for s in samples]),device=device),
                length=torch.tensor([s["length"] for s in samples],device=device),
                action_mask=torch.tensor([s.get("action_mask", (True, True)) for s in samples],device=device),
                steps=torch.tensor([s["steps"] for s in samples],device=device))
