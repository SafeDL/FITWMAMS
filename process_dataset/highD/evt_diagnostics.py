"""EVT diagnostic plots for preprocessed highD fixed-window risks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import genpareto

from tools.evt import fit_gpd_excess
from tools.figure_paths import save_research_figure
from tools.figure_qa import audit_manuscript_render, require_panel_alignment
from tools.plot_style import (
    IEEE_DOUBLE_WIDTH,
    PAPER_BLUE_DARK,
    PAPER_ORANGE_DARK,
    REFERENCE_COLOR,
    manuscript_pyplot,
    style_axes,
)


def _math_name(name: str) -> str:
    parts = str(name).split("_", 1)
    if len(parts) == 2 and parts[0] and parts[1]:
        return rf"{parts[0]}_{{\mathrm{{{parts[1]}}}}}"
    return str(name)


def _gpd_conditional_ppf(
    probability: np.ndarray, *, xi: float, beta: float
) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), 1.0e-9, 1.0 - 1.0e-9)
    beta = max(float(beta), 1.0e-12)
    if abs(float(xi)) < 1.0e-10:
        return -beta * np.log1p(-p)
    return beta * (np.power(1.0 - p, -float(xi)) - 1.0) / float(xi)


def _empirical_survival(values: np.ndarray, query: np.ndarray) -> np.ndarray:
    sorted_values = np.sort(np.asarray(values, dtype=float))
    right = np.searchsorted(sorted_values, np.asarray(query, dtype=float), side="right")
    return (sorted_values.size - right) / float(sorted_values.size)


def _bootstrap_gpd_survival_band(
    survival_x: np.ndarray,
    *,
    u: float,
    xi: float,
    beta: float,
    exceedance_rate: float,
    n_excess: int,
    samples: int = 400,
    random_seed: int = 20240613,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(random_seed))
    curves: list[np.ndarray] = []
    for _ in range(int(samples)):
        uniforms = rng.uniform(1.0e-9, 1.0 - 1.0e-9, size=int(n_excess))
        boot_excess = _gpd_conditional_ppf(uniforms, xi=xi, beta=beta)
        try:
            xi_hat, beta_hat = fit_gpd_excess(boot_excess)
        except ValueError:
            continue
        tail = genpareto.sf(
            np.maximum(np.asarray(survival_x, dtype=float) - float(u), 0.0),
            c=float(xi_hat),
            loc=0.0,
            scale=max(float(beta_hat), 1.0e-12),
        )
        curve = float(exceedance_rate) * tail
        if np.all(np.isfinite(curve)):
            curves.append(curve)
    if not curves:
        nan = np.full_like(survival_x, np.nan, dtype=float)
        return nan, nan
    arr = np.asarray(curves, dtype=float)
    return np.nanpercentile(arr, 2.5, axis=0), np.nanpercentile(arr, 97.5, axis=0)


def _bootstrap_threshold_stability_band(
    values: np.ndarray,
    candidate_u: np.ndarray,
    *,
    samples: int = 120,
    max_points: int = 80,
    random_seed: int = 20240614,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if candidate_u.size == 0:
        empty = np.asarray([], dtype=float)
        return empty, empty, empty, empty, empty
    if candidate_u.size <= int(max_points):
        grid_u = candidate_u
    else:
        idx = np.unique(
            np.round(np.linspace(0, candidate_u.size - 1, int(max_points))).astype(int)
        )
        grid_u = candidate_u[idx]

    rng = np.random.default_rng(int(random_seed))
    xi_low: list[float] = []
    xi_high: list[float] = []
    scale_low: list[float] = []
    scale_high: list[float] = []
    for threshold in grid_u:
        excess = np.asarray(values[values > threshold] - threshold, dtype=float)
        excess = excess[np.isfinite(excess) & (excess > 0.0)]
        if excess.size < 20:
            xi_low.append(float("nan"))
            xi_high.append(float("nan"))
            scale_low.append(float("nan"))
            scale_high.append(float("nan"))
            continue
        boot_xi: list[float] = []
        boot_scale: list[float] = []
        for _ in range(int(samples)):
            boot_excess = rng.choice(excess, size=excess.size, replace=True)
            try:
                xi_hat, beta_hat = fit_gpd_excess(boot_excess)
            except ValueError:
                continue
            boot_xi.append(float(xi_hat))
            boot_scale.append(float(beta_hat - xi_hat * float(threshold)))
        if boot_xi:
            xi_low.append(float(np.nanpercentile(boot_xi, 2.5)))
            xi_high.append(float(np.nanpercentile(boot_xi, 97.5)))
            scale_low.append(float(np.nanpercentile(boot_scale, 2.5)))
            scale_high.append(float(np.nanpercentile(boot_scale, 97.5)))
        else:
            xi_low.append(float("nan"))
            xi_high.append(float("nan"))
            scale_low.append(float("nan"))
            scale_high.append(float("nan"))
    return (
        np.asarray(grid_u, dtype=float),
        np.asarray(xi_low, dtype=float),
        np.asarray(xi_high, dtype=float),
        np.asarray(scale_low, dtype=float),
        np.asarray(scale_high, dtype=float),
    )


def write_gpd_diagnostic_panel(
    figure_dir: Path,
    *,
    model: Any,
    values: np.ndarray,
    risk_variable: str = "R_tau",
    output_filename: str = "gpd_diagnostics.png",
    output_key: str = "gpd_diagnostics",
    max_plot_value: float | None = None,
    stability_threshold_ymax: float = 1.0,
) -> dict[str, str]:
    """Write a six-panel POT/GPD diagnostic plot for peak EVT calibration."""
    path = figure_dir / output_filename
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    candidates = list(getattr(model, "threshold_candidates", []) or [])
    u = float(model.u)
    xi = float(model.xi)
    beta = float(model.beta)
    lam = float(model.exceedance_rate)
    if not (values.size and candidates and all(np.isfinite([u, xi, beta, lam]))):
        return {}

    tail_values = np.sort(values[values > u])
    excess = tail_values - u
    if excess.size == 0:
        return {}
    plot_max = float(max_plot_value) if max_plot_value is not None else float("nan")
    if np.isfinite(plot_max) and plot_max <= u:
        plot_max = float("nan")

    cand = sorted(candidates, key=lambda row: float(row["u"]))
    cand_u = np.asarray([float(row["u"]) for row in cand], dtype=float)
    cand_xi = np.asarray([float(row["xi"]) for row in cand], dtype=float)
    cand_mod_scale = np.asarray(
        [float(row["modified_scale"]) for row in cand], dtype=float
    )
    mean_excess = np.asarray(
        [np.mean(values[values > threshold] - threshold) for threshold in cand_u],
        dtype=float,
    )

    full_empirical_cdf = np.arange(1, excess.size + 1, dtype=float) / (
        excess.size + 1.0
    )
    full_gpd_quantiles = genpareto.ppf(
        full_empirical_cdf,
        c=xi,
        loc=0.0,
        scale=max(beta, 1.0e-12),
    )
    full_gpd_cdf = genpareto.cdf(
        excess,
        c=xi,
        loc=0.0,
        scale=max(beta, 1.0e-12),
    )
    if np.isfinite(plot_max):
        qq_mask = tail_values <= plot_max
        empirical_cdf = full_empirical_cdf[qq_mask]
        gpd_quantiles = full_gpd_quantiles[qq_mask]
        gpd_cdf = full_gpd_cdf[qq_mask]
        plot_excess = excess[qq_mask]
        if plot_excess.size == 0:
            empirical_cdf = full_empirical_cdf
            gpd_quantiles = full_gpd_quantiles
            gpd_cdf = full_gpd_cdf
            plot_excess = excess
    else:
        empirical_cdf = full_empirical_cdf
        gpd_quantiles = full_gpd_quantiles
        gpd_cdf = full_gpd_cdf
        plot_excess = excess

    figure_dir.mkdir(parents=True, exist_ok=True)
    plt = manuscript_pyplot()
    risk_math = _math_name(risk_variable)
    with plt.rc_context():
        fig, axes = plt.subplots(2, 3, figsize=(IEEE_DOUBLE_WIDTH, 5.0))
        axes = axes.ravel()

        x_limit = max(
            float(np.quantile(values, 0.999)), u * 1.08, float(np.max(tail_values))
        )
        x_limit = min(x_limit, float(np.max(values)))
        if np.isfinite(plot_max):
            x_limit = min(x_limit, plot_max)
        clipped = values[values <= x_limit]
        counts, bins = np.histogram(clipped, bins=64)
        axes[0].bar(
            bins[:-1],
            np.maximum(counts - 0.5, 0),
            width=np.diff(bins),
            align="edge",
            bottom=0.5,
            color=PAPER_BLUE_DARK,
            alpha=0.76,
            label="Observed",
        )
        xs = np.linspace(u, x_limit, 360)
        bin_width = float(np.mean(np.diff(bins)))
        tail_count = int(np.sum(values > u))
        density = genpareto.pdf(
            xs - u,
            c=xi,
            loc=0.0,
            scale=max(beta, 1.0e-12),
        )
        axes[0].plot(
            xs,
            np.maximum(tail_count * bin_width * density, 1.0e-12),
            color=PAPER_ORANGE_DARK,
            linewidth=1.8,
            label="GPD tail",
        )
        axes[0].axvline(
            u,
            ymin=0.0,
            ymax=0.68,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.2,
            label=r"$u_e$",
        )
        axes[0].set_yscale("log")

        axes[0].set_xlabel(rf"Original risk ${risk_math}$")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Risk distribution", pad=4)
        axes[0].set_ylim(bottom=0.5, top=8.0e5)
        axes[0].legend(loc="upper right", handlelength=1.1, labelspacing=0.18)

        survival_x = np.sort(values[values >= u])
        if np.isfinite(plot_max):
            survival_x = survival_x[survival_x <= plot_max]
        if survival_x.size == 0:
            survival_x = np.asarray([u], dtype=float)
        survival_grid = np.linspace(u, float(np.max(survival_x)), 360)
        empirical = np.maximum(
            _empirical_survival(values, survival_x), 1.0 / values.size
        )
        fitted_survival = np.maximum(
            np.asarray(model.survival(survival_grid), dtype=float), 1.0e-12
        )
        survival_low, survival_high = _bootstrap_gpd_survival_band(
            survival_grid,
            u=u,
            xi=xi,
            beta=beta,
            exceedance_rate=lam,
            n_excess=excess.size,
        )
        if np.any(np.isfinite(survival_low)) and np.any(np.isfinite(survival_high)):
            axes[1].fill_between(
                survival_grid,
                np.maximum(survival_low, 1.0e-12),
                np.maximum(survival_high, 1.0e-12),
                color=PAPER_ORANGE_DARK,
                alpha=0.20,
                linewidth=0.0,
                label="95% CI",
            )
        axes[1].scatter(
            survival_x,
            empirical,
            color=PAPER_BLUE_DARK,
            s=6,
            alpha=0.48,
            label="Empirical",
        )
        axes[1].plot(
            survival_grid,
            fitted_survival,
            color=PAPER_ORANGE_DARK,
            linewidth=1.8,
            label="GPD fit",
        )
        axes[1].axvline(
            u,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.2,
            label=r"$u_e$",
        )
        axes[1].set_yscale("log")

        axes[1].set_xlabel(rf"Original risk ${risk_math}$")
        axes[1].set_ylabel(rf"$\Pr({risk_math}>y)$")
        axes[1].set_title("Tail survival", pad=4)
        handles, labels = axes[1].get_legend_handles_labels()
        order = ["Empirical", "GPD fit", "95% CI", r"$u_e$"]
        ordered = [
            (handles[labels.index(label)], label) for label in order if label in labels
        ]
        axes[1].legend(
            [item[0] for item in ordered],
            [item[1] for item in ordered],
            frameon=False,
            loc="lower left",
            bbox_to_anchor=(0.06, 0.02),
            fontsize=9.5,
            handlelength=1.1,
        )

        cand_plot_mask = np.ones_like(cand_u, dtype=bool)
        if np.isfinite(plot_max):
            cand_plot_mask = cand_u <= plot_max
            if not np.any(cand_plot_mask):
                cand_plot_mask = np.ones_like(cand_u, dtype=bool)
        cand_u_plot = cand_u[cand_plot_mask]
        cand_xi_plot = cand_xi[cand_plot_mask]
        cand_mod_scale_plot = cand_mod_scale[cand_plot_mask]
        mean_excess_plot = mean_excess[cand_plot_mask]

        axes[2].plot(cand_u_plot, mean_excess_plot, color=PAPER_BLUE_DARK, linewidth=1.5)
        axes[2].axvline(
            u,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.2,
            label=r"$u_e$",
        )
        axes[2].axvspan(
            u, float(np.max(cand_u_plot)), color=PAPER_ORANGE_DARK, alpha=0.08
        )
        axes[2].set_xlabel(r"Threshold $u$")
        axes[2].set_ylabel("Mean excess")
        axes[2].set_title("Mean residual life", pad=4)
        axes[2].legend(frameon=False, loc="lower left", fontsize=9.5, handlelength=1.1)

        band_u, xi_low, xi_high, scale_low, scale_high = (
            _bootstrap_threshold_stability_band(values, cand_u_plot)
        )
        ax_scale = axes[3].twinx()
        if band_u.size:
            axes[3].fill_between(
                band_u, xi_low, xi_high, color=PAPER_BLUE_DARK, alpha=0.17, linewidth=0.0
            )
            ax_scale.fill_between(
                band_u,
                scale_low,
                scale_high,
                color=PAPER_ORANGE_DARK,
                alpha=0.17,
                linewidth=0.0,
            )
        line_xi = axes[3].plot(
            cand_u_plot, cand_xi_plot, color=PAPER_BLUE_DARK, linewidth=1.45, label=r"$\xi$"
        )
        line_scale = ax_scale.plot(
            cand_u_plot,
            cand_mod_scale_plot,
            color=PAPER_ORANGE_DARK,
            linewidth=1.45,
            linestyle="--",
            label=r"$\sigma_u$",
        )
        line_top = float(np.clip(stability_threshold_ymax, 0.0, 1.0))
        threshold_line = axes[3].axvline(
            u,
            ymin=0.20 * line_top,
            ymax=line_top,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.2,
            label=r"$u_e$",
        )
        axes[3].axhline(xi, color=PAPER_BLUE_DARK, linestyle=":", linewidth=0.9, alpha=0.55)
        axes[3].set_ylim(-0.41, -0.13)
        ax_scale.set_ylim(0.18, 0.47)
        axes[3].set_xlabel(r"Threshold $u$")
        axes[3].set_ylabel(r"Shape $\xi$", color=PAPER_BLUE_DARK)
        ax_scale.set_ylabel(r"Modified scale $\sigma_u$", color=PAPER_ORANGE_DARK)
        axes[3].tick_params(axis="y", colors=PAPER_BLUE_DARK)
        ax_scale.tick_params(axis="y", colors=PAPER_ORANGE_DARK)
        axes[3].spines["left"].set_color(PAPER_BLUE_DARK)
        ax_scale.spines["right"].set_color(PAPER_ORANGE_DARK)
        axes[3].set_title("Threshold stability", pad=4)
        legend_handles = [line_xi[0], line_scale[0], threshold_line]
        axes[3].legend(
            legend_handles,
            [handle.get_label() for handle in legend_handles],
            frameon=False,
            loc="lower left",
            ncols=3,
            columnspacing=0.7,
            fontsize=9.5,
            handlelength=1.0,
        )

        max_q = float(max(np.max(plot_excess), np.max(gpd_quantiles)))
        if np.isfinite(plot_max):
            max_q = min(max_q, max(float(plot_max - u), 1.0e-9))
        axes[4].scatter(gpd_quantiles, plot_excess, color=PAPER_BLUE_DARK, s=6, alpha=0.45)
        axes[4].plot(
            [0.0, max_q],
            [0.0, max_q],
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.2,
        )
        axes[4].set_xlim(0.0, max_q * 1.02)
        axes[4].set_ylim(0.0, max_q * 1.02)
        axes[4].set_xlabel("GPD quantile")
        axes[4].set_ylabel("Empirical quantile")
        axes[4].set_title("QQ plot", pad=4)

        axes[5].scatter(empirical_cdf, gpd_cdf, color=PAPER_ORANGE_DARK, s=6, alpha=0.45)
        axes[5].plot(
            [0.0, 1.0], [0.0, 1.0], color=REFERENCE_COLOR, linestyle="--", linewidth=1.2
        )
        axes[5].set_xlim(0.0, 1.0)
        axes[5].set_ylim(0.0, 1.0)
        axes[5].set_xlabel("Empirical CDF")
        axes[5].set_ylabel("GPD CDF")
        axes[5].set_title("PP plot", pad=4)

        for label, ax in zip(("a", "b", "c", "d", "e", "f"), axes):
            style_axes(ax, grid=False)
            ax.text(
                -0.16,
                1.04,
                f"({label})",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                clip_on=False,
                gid=f"panel-label-{label}",
            )
        style_axes(ax_scale, grid=False)
        ax_scale.spines["right"].set_visible(True)
        ax_scale.spines["right"].set_color(PAPER_ORANGE_DARK)
        fig.subplots_adjust(left=0.098, right=0.98, bottom=0.11, top=0.92, wspace=0.80, hspace=0.55)
        fig.canvas.draw()
        require_panel_alignment(fig, axes=list(axes), panel_ids=list("abcdef"), strict=True)
        audit_manuscript_render(fig, path.stem)
        path = save_research_figure(fig, path)
        plt.close(fig)
    return {output_key: str(path)}


if __name__ == "__main__":
    import pandas as pd

    from tools.artifact_paths import PROJECT_ROOT
    from tools.evt import GPDTailModel

    evt_root = PROJECT_ROOT / "results/evt/highD"
    write_gpd_diagnostic_panel(
        PROJECT_ROOT / "figures/evt/highD",
        model=GPDTailModel.from_dict(json.loads((evt_root / "evt_model.json").read_text())),
        values=pd.read_csv(evt_root / "natural_segments.csv")["event_risk"].to_numpy(),
        risk_variable="R_SEI",
    )
