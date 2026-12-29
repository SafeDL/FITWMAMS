"""Persistent scientific-figure storage and format contract."""

import ast

import pytest

from tools import figure_paths


def test_project_figure_paths_share_one_output_directory():
    root = figure_paths.ROOT
    expected = root / "figures/evt/highD/tail_survival.png"
    assert (
        figure_paths.research_figure_path(
            root / "results/evt/highD/figures/tail_survival.png"
        )
        == expected
    )
    assert figure_paths.research_figure_path(expected) == expected


@pytest.mark.parametrize("topic", ["conformal_handover", "style_takeover", "handover_deepening"])
def test_world_comparison_figures_are_grouped_directly_by_topic(topic):
    source = figure_paths.ROOT / "results/hierarchical_world_model/dataset_comparison" / topic
    expected = figure_paths.FIGURES / "hierarchical_world_model" / topic / "comparison.png"
    assert figure_paths.research_figure_path(source / expected.name) == expected
    assert figure_paths.research_figure_path(expected) == expected


def test_other_modules_keep_their_dataset_comparison_directory():
    relative = "ads/dataset_comparison/risk_quota/risk_exposure.png"
    source = figure_paths.ROOT / "results" / relative
    assert figure_paths.research_figure_path(source) == figure_paths.FIGURES / relative


def test_frozen_highd_plot_writes_to_its_diagnostic_directory():
    root = figure_paths.FIGURES / "hierarchical_world_model/highD"
    for stem in ("long_horizon_natural_traffic", "long_horizon_traffic_distributions",
                 "long_horizon_distribution_evolution"):
        filename = f"{stem}.png"
        expected = root / "supporting_diagnostics/long_horizon" / filename
        source = figure_paths.ROOT / "results/hierarchical_world_model/highD/supporting_diagnostics/long_horizon" / filename
        assert figure_paths.research_figure_path(source) == expected


def test_pdf_and_disguised_pdf_are_rejected_before_export():
    class Figure:
        def savefig(self, *args, **kwargs):
            raise AssertionError("Forbidden export reached Matplotlib")

    with pytest.raises(ValueError):
        figure_paths.save_research_figure(
            Figure(), figure_paths.FIGURES / "forbidden.pdf"
        )
    with pytest.raises(ValueError):
        figure_paths.save_research_figure(
            Figure(), figure_paths.FIGURES / "disguised.png", format="pdf"
        )


@pytest.mark.parametrize("failed_audit", [False, True])
def test_temporary_geometry_pdf_is_removed_after_success_or_audit_failure(failed_audit):
    class Figure:
        def savefig(self, path):
            path.write_bytes(b"temporary geometry")

    try:
        with figure_paths.temporary_geometry_pdf(Figure()) as path:
            assert path.read_bytes() == b"temporary geometry"
            assert not path.is_relative_to(figure_paths.ROOT)
            if failed_audit:
                raise RuntimeError("audit failed")
    except RuntimeError:
        assert failed_audit
    assert not path.exists()
    assert not path.parent.exists()


def test_external_destination_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="must identify a project directory"):
        figure_paths.research_figure_path(tmp_path / "loss.png")


def test_first_party_matplotlib_exports_use_the_shared_contract():
    root = figure_paths.ROOT
    violations = []
    for folder in (
        "process_dataset",
        "normalizing_flow",
        "diffusion",
        "hierarchical_world_model",
        "ads",
        "tools",
    ):
        for path in (root / folder).rglob("*.py"):
            if path.name == "figure_paths.py" or any(
                part in {"tests", "upstream", "source", "control_source", "nuplan_eval_packages", "__pycache__"}
                for part in path.parts
            ):
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and (node.func.attr in {"savefig", "errorbar"}
                         or any(key.arg in {"xerr", "yerr"} for key in node.keywords))
                ):
                    violations.append(str(path.relative_to(root)))
    assert not violations


def test_paper_tables_cannot_be_embedded_in_figures(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    monkeypatch.setattr(figure_paths, "FIGURES", tmp_path)
    fig = Figure()
    plot, table = fig.subplots(1, 2)
    plot.bar([0], [1])
    table.table(cellText=[["1"]], loc="center")
    with pytest.raises(ValueError, match="论文表格"):
        figure_paths.save_research_figure(fig, tmp_path / "mixed.png")
    assert not (tmp_path / "mixed.png").exists()


def test_missing_pairs_are_distinct_from_zero_changes():
    from matplotlib.figure import Figure

    from tools.plot_style import signed_heatmap

    ax = Figure().subplots()
    image = signed_heatmap(ax, [[0., float("nan")]], ["highD"], ["B1", "B2"], 1)
    assert image.get_array().mask.tolist() == [[False, True]]
    assert len(ax.patches) == 1 and ax.patches[0].get_hatch()
    assert not ax.texts and not ax.tables


def test_print_layout_does_not_move_between_audit_and_export(tmp_path, monkeypatch):
    """The PNG must retain the axes measured in the temporary print proof."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    from tools.plot_style import IEEE_SINGLE_WIDTH, PAPER_FIGURE_DPI, freeze_layout

    monkeypatch.setattr(figure_paths, "FIGURES", tmp_path)
    fig = Figure(figsize=(IEEE_SINGLE_WIDTH, 2.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    axes[0].set_ylabel("Count")
    axes[1].set_xlabel("Time (s)")
    freeze_layout(fig)
    bounds = [ax.get_position().bounds for ax in axes]
    with figure_paths.temporary_geometry_pdf(fig):
        pass
    path = figure_paths.save_research_figure(fig, tmp_path / "output.png")
    assert [ax.get_position().bounds for ax in axes] == bounds
    with Image.open(path) as image:
        assert image.width == round(IEEE_SINGLE_WIDTH * PAPER_FIGURE_DPI)
