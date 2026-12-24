"""多尺度接触前轨迹覆盖与按 25 Hz 物理步计费的嵌套对数收益。"""

from collections import Counter, deque
from math import fsum, log1p
from operator import index

from ads.common.counterfactual_world import CELLS
from ads.failure_search.trajectory_diversity import distance

RADII = (0.5, 1.0, 2.0, 4.0)
WINDOW = 32
PRIOR_STEPS = 149


def _key(root_id, cell_g):
    cell = tuple(cell_g)
    if cell not in CELLS:
        raise ValueError(f"未知风险交互分层 {cell}")
    return root_id, cell


class SubmodularCoverage:
    """同一种子、同一分层内按到达顺序保留各尺度的分离代表。"""

    def __init__(self):
        self._representatives = {}
        self._inner_sums = Counter()
        self.root_counts = Counter()

    def _separated(self, key, shape):
        if shape is None:
            raise ValueError("可交还案例缺少接触前轨迹")
        distances = {}
        for radius in RADII:
            for old in self._representatives.get((key, radius), ()):
                # 同一条轨迹可能同时是多个半径的代表，只做一次邻车指派。
                if id(old) not in distances:
                    distances[id(old)] = distance(shape, old)
                if distances[id(old)] <= radius:
                    break
            else:
                yield radius

    def _increments(self, key, radii):
        _, cell = key
        for radius in radii:
            count = len(self._representatives.get((key, radius), ()))
            delta = log1p(1 / (1 + count))
            outer = log1p(delta / (1 + self._inner_sums[cell, radius]))
            yield radius, delta, outer

    def _gain(self, key, radii):
        return fsum(outer for _, _, outer in self._increments(key, radii))

    def potential_gain(self, root_id, cell_g):
        """假设四个尺度均能新增一个代表。"""
        return self._gain(_key(root_id, cell_g), RADII)

    def marginal_gain(self, root_id, cell_g, shape):
        key = _key(root_id, cell_g)
        return self._gain(key, self._separated(key, shape))

    def add(self, root_id, cell_g, shape):
        key = _key(root_id, cell_g)
        increments = list(self._increments(key, self._separated(key, shape)))
        for radius, delta, _ in increments:
            self._representatives.setdefault((key, radius), []).append(shape)
            self._inner_sums[key[1], radius] += delta
        # 分配器对所有已入库案例降权，包括几何相近、未新增代表的案例。
        self.root_counts[root_id] += 1
        return fsum(outer for _, _, outer in increments)

    def utility(self):
        return fsum(log1p(total) for total in self._inner_sums.values())

    def summary(self):
        counts = dict.fromkeys(RADII, 0)
        for (_, radius), shapes in self._representatives.items():
            counts[radius] += len(shapes)
        return {
            "utility": self.utility(),
            "covered_cells": len({cell for cell, _ in self._inner_sums}),
            "root_counts": dict(self.root_counts),
            "per_radius_counts": counts,
        }


class SubmodularAllocator:
    """基于已完成尝试的反馈选择活跃父代和独立采样或扰动动作。"""

    def __init__(self):
        self.coverage = SubmodularCoverage()
        self.history = {}

    def select_parent(self, pool, row_for):
        """重排本轮尚未访问的父代，使原生反馈仍指向实际使用的父代。"""
        if not pool.current:
            return None

        def priority(position):
            row = row_for(pool.current[position])
            cell = row["risk_band"], row["causal_class"]
            return self.coverage.potential_gain(row["root_id"], cell), row["score"]

        active = pool.current
        start = pool.cursor % len(active)
        chosen = max(range(start, len(active)), key=priority)
        active[start], active[chosen] = active[chosen], active[start]
        return active[start]

    def observe(self, row, shape=None):
        steps = index(row["physical_steps"])
        if steps < 0:
            raise ValueError("物理步数不能为负")
        gain = 0.0
        if row.get("Q_hb"):
            cell = row["risk_band"], row["causal_class"]
            gain = self.coverage.add(row["root_id"], cell, shape)
        # 共享初始化只建立存档。各动作的滑窗包含拒绝和交还失败的全部成本。
        if row["operator"] != "shared":
            key = row["phase"], row["operator"]
            self.history.setdefault(key, deque(maxlen=WINDOW)).append((gain, steps))
        return gain

    def rate(self, phase, action, root):
        values = self.history.get((phase, action), ())
        # 沿用原操作分配器的一次单位收益先验。
        gain = 1 + fsum(value for value, _ in values)
        cost = PRIOR_STEPS + sum(steps for _, steps in values)
        discount = 1 if action == "fresh" else 1 + self.coverage.root_counts[root]
        return gain / cost / discount

    def probabilities(self, phase, root, weights, fresh=0.25, row=None):
        """保留原生探索下限，将剩余概率按每物理步预期增益归一化。"""
        joint = weights["joint"]
        single = (1 - joint) * 0.15 / (len(weights) - 1)
        reserve = {"fresh": fresh}
        for name in weights:
            reserve[name] = (1 - fresh) * (joint if name == "joint" else single)
        rates = {name: self.rate(phase, name, root) for name in reserve}
        cold = [name for name in rates if (phase, name) not in self.history]
        priority = dict.fromkeys(cold, 1.0) if cold else rates
        scale = (1 - fsum(reserve.values())) / fsum(priority.values())
        probabilities = {
            name: floor + scale * priority.get(name, 0.0)
            for name, floor in reserve.items()
        }
        if row is not None:
            row.update(
                cold=bool(cold),
                tested_root=root,
                fresh_probability=probabilities["fresh"],
            )
        return probabilities


def offline_submodular_select(candidates, budget_k=None):
    """返回包含每步真实边际增益的贪心排序，平局沿用输入顺序。

    各尺度邻近关系形成固定等价类时，目标是单调子模集函数，具有
    1−1/e 的基数约束贪心保证。一般距离阈值的邻近关系不传递，
    此时代表依赖加入顺序，仅保证每一步选择当前最大增益。
    """
    rows = list(candidates)
    limit = len(rows) if budget_k is None else index(budget_k)
    if limit < 0:
        raise ValueError("离线选材数量不能为负")
    keys = [_key(row["root_id"], row["cell_g"]) for row in rows]
    coverage = SubmodularCoverage()
    available = dict.fromkeys(range(len(rows)), RADII)
    selected = []
    while available and len(selected) < limit:
        best = max(available, key=lambda i: coverage._gain(keys[i], available[i]))
        admitted = available.pop(best)
        shape = rows[best]["shape"]
        gain = coverage.add(*keys[best], shape)
        selected.append(dict(rows[best], marginal_gain=gain))
        # 只更新新代表实际占据的半径，避免反复求解历史邻车指派。
        for i, radii in available.items():
            if keys[i] == keys[best] and radii and admitted:
                separation = distance(rows[i]["shape"], shape)
                available[i] = tuple(
                    r for r in radii if r not in admitted or separation > r
                )
    return selected
