"""Physical scene identity shared by admission, search and evaluation."""

import numpy as np

from ads.common.instances import json_hash


def physical_key(scene):
    pose = scene.start()
    flattened = np.column_stack((pose, scene.physical[:, 3:], scene.activity))
    rows = [(tuple(route), np.round(values * 100).astype(int).tolist())
            for route, values in zip(scene.routes, flattened)]
    return json_hash([rows[0], sorted(rows[1:])])
