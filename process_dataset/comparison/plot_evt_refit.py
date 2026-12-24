"""Four-domain calibration on the same held recordings and risk levels."""

import numpy as np
import pandas as pd

from process_dataset.comparison.refit_evt import DEST, DOMAINS
from tools.figure_qa import save_audited_panels
from tools.plot_style import (
    GENERATED_COLOR,
    IEEE_DOUBLE_WIDTH,
    REAL_COLOR,
    manuscript_pyplot,
    style_axes,
)


def main():
    plt = manuscript_pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_WIDTH, 5.15))
    fig.subplots_adjust(left=0.091, right=0.985, bottom=0.081, top=0.93, wspace=0.32, hspace=0.43)
    held = pd.read_csv(DEST / "refit.csv").set_index(["method", "dataset"]).mae_pp
    selection = pd.read_csv(DEST / "selection.csv").set_index("dataset", verify_integrity=True)
    for domain in DOMAINS:
        rule = selection.loc[domain]
        held.at[("selected", domain)] = held.at[(rule.method, domain)]
        np.testing.assert_allclose(held.at[("selected", domain)], rule.test_mae_pp)
    cv = pd.read_csv(DEST / "nested.csv").set_index(["method", "dataset"]).mean_fold_mae_pp
    for axis, data, domains, methods, title in [
        (
            axes[0, 0],
            held,
            DOMAINS,
            [
                ("frozen", "Frozen", REAL_COLOR),
                ("empirical", "Empirical", "#92A5B1"),
                ("selected", "Selected", GENERATED_COLOR),
            ],
            "Held recordings",
        ),
        (
            axes[0, 1],
            held,
            ("exiD", "inD"),
            [
                ("pooled_refit", "Pooled POT", REAL_COLOR),
                ("local_empirical", "Site ECDF", "#92A5B1"),
                ("refit", "Site POT", GENERATED_COLOR),
            ],
            "Site effects on held recordings",
        ),
        (
            axes[1, 0],
            cv,
            DOMAINS,
            [
                ("stability", "Stability", REAL_COLOR),
                ("empirical", "Empirical", "#92A5B1"),
                ("selected", "Selected", GENERATED_COLOR),
            ],
            "Nested validation, mean of five folds",
        ),
        (
            axes[1, 1],
            cv,
            ("exiD", "inD"),
            [
                ("pooled", "Pooled POT", REAL_COLOR),
                ("local_empirical", "Site ECDF", "#92A5B1"),
                ("local", "Site POT", GENERATED_COLOR),
            ],
            "Site effects in nested validation",
        ),
    ]:
        x = np.arange(len(domains))
        for j, (key, label, color) in enumerate(methods):
            values = [data.at[(key, d)] for d in domains]
            bars = axis.bar(x + (j - 1) * 0.26, values, width=0.245, color=color, label=label)
            if len(domains) == 2:
                axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8.2)
        axis.set_xticks(x, domains)
        axis.set_title(title, fontsize=9, pad=7)
        axis.set(ylabel="Mean absolute error (pp)", ylim=(0, 0.39))
        axis.legend(loc="upper center", ncol=3, handlelength=1, columnspacing=1.1, fontsize=8.2)
        style_axes(axis, grid=False)
    print(save_audited_panels(fig, list(axes.flat), DEST / "refit.png")[0])
    plt.close(fig)


if __name__ == "__main__":
    main()
