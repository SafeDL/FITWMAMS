"""Combine the sealed source tables and write the four-domain reports."""

import pandas as pd

from hierarchical_world_model.comparison import style_benchmark_b as benchmark
from hierarchical_world_model.comparison import style_evaluation as pilot
from hierarchical_world_model.src import style_autonomous as policy

OUT = pilot.TRANSFER_OUT
DOMAINS = tuple(pilot.TEST_RECORDS) + tuple(pilot.BLIND)
FILES = {
    'benchmark_a': 'benchmark_a_test',
    'observability_audit': 'observability_audit_test',
    'seam': 'seam_test',
    'benchmark_b': 'benchmark_b_mechanism',
    'benchmark_b_seams': 'benchmark_b_seams',
}


def collect(name):
    frames = []
    for domain in DOMAINS:
        table = benchmark.domain_table(domain, FILES[name])
        if "variant" in table:
            table = table[table.variant.isin([policy.V1, policy.V2])]
        if name == "seam":
            table = table[table.source.eq("test_forced")]
        scope = "修改后的冻结回归" if domain in pilot.TEST_RECORDS else "跨拓扑零泄露盲测"
        frames.append(table.assign(protocol_scope=scope))
    return pd.concat(frames, ignore_index=True)


def audit(tables):
    test = tables['benchmark_a'].set_index(['domain', 'variant'], verify_integrity=True)
    forced = tables['seam'].set_index(['domain', 'variant'], verify_integrity=True)
    obs = tables['observability_audit'].set_index(['domain', 'group'], verify_integrity=True)
    panel = tables['benchmark_b']
    paired = tables['benchmark_b_seams']
    assert len(test) == len(forced) == len(obs) == 8
    assert len(panel) == 17 and len(paired) == 10
    assert panel.scenarios.eq(1024).all() and panel.groupby(['domain', 'planner']).ngroups == 5
    original = pd.read_csv(pilot.OUT / 'gates.csv').assign(
        domain='highD+exiD', protocol_scope='修改后的冻结回归')
    rows = [original]
    for domain in pilot.BLIND:
        base, winner = [test.loc[domain, variant] for variant in (policy.V1, policy.V2)]
        assert base.windows == winner.windows
        prior = obs.loc[domain, 'e_soc==0']
        assert prior['count'] + obs.loc[(domain, 'e_soc>0'), 'count'] == winner.windows
        data = panel[panel.domain == domain].set_index('method', verify_integrity=True)
        seams = paired[paired.domain == domain].set_index('method', verify_integrity=True)
        empirical, current = data.loc[benchmark.EMP], data.loc[benchmark.V2]
        windows = pd.read_csv(pilot.window_path(domain, 'test'), float_precision='round_trip')
        zero = windows[windows.e_soc.eq(0)]
        checks = [
            {'fidelity': benchmark.fidelity(base, winner)},
            {'forced': benchmark.continuous(forced.loc[domain, policy.V1], forced.loc[domain, policy.V2]),
             'first_handover': benchmark.continuous(seams.loc[benchmark.V1], seams.loc[benchmark.V2])},
            {'archive': empirical.archive_differences == 0, 'invalid': current.invalid <= empirical.invalid,
             'missed': current.missed <= current.static_missed,
             'coverage': len(data) == 3 and data.policy.eq('Base').all()},
            {'runtime': 0 < current.wall_ratio_vs_emp <= 1.5},
            {'prior': len(zero) == prior['count'] > 0 and zero.sigma.eq(zero.prior_sigma).all()
                      and zero.abs_mu_change.eq(0).all(),
             'prefix': windows.equal.all() and seams.prefix_bitwise_equal.eq(1).all()},
        ]
        rows.append(pd.DataFrame([
            dict(domain=domain, protocol_scope='跨拓扑零泄露盲测', gate=gate,
                 passed=all(values.values()),
                 failures=';'.join(key for key, passed in values.items() if not passed))
            for gate, values in zip(original.gate, checks, strict=True)
        ]))
    return pd.concat(rows, ignore_index=True)


def main():
    tables = {name: collect(name) for name in FILES}
    gates = audit(tables)
    OUT.mkdir(exist_ok=True)
    for name, frame in tables.items():
        benchmark.atomic(frame, OUT / f'{name}_4domain.csv')
    benchmark.atomic(gates, OUT / 'four_domain_gates.csv')
    print(gates.to_string(index=False))


if __name__ == '__main__':
    main()
