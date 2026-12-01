"""Tests for the dictionary-driven PlotGenerator engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from detector_plots import PlotGenerator

X = np.linspace(0, 10, 50)
Y = np.sin(X)


@pytest.fixture
def pg() -> PlotGenerator:
    return PlotGenerator(default_figure={"size": (4, 3), "dpi": 40, "tight_layout": True})


@pytest.mark.parametrize(
    "dataset",
    [
        {"type": "line", "x": X, "y": Y, "label": "line"},
        {"type": "step", "x": X, "y": Y, "marker": "o"},
        {"type": "scatter", "x": X, "y": Y, "s": 5},
        {"type": "errorbar", "x": X, "y": Y, "yerr": 0.1, "fmt": "o"},
        {"type": "hist", "y": np.random.default_rng(0).normal(size=500)},
        {"type": "imshow", "y": np.outer(Y, Y)},
    ],
    ids=lambda d: d["type"],
)
def test_dataset_types_render(pg: PlotGenerator, dataset: dict, tmp_path: Path):
    out = tmp_path / f"{dataset['type']}.png"
    fig, ax = pg.plot(output_path=str(out), datasets=[dataset])
    assert out.is_file()
    assert ax.has_data()


def test_overlays_and_config(pg: PlotGenerator):
    fig, ax = pg.plot(
        datasets=[{"type": "line", "x": X, "y": Y, "label": "data"}],
        horizontal_lines=[{"y": 0.0, "label": "zero"}],
        vertical_lines=[{"x": 5.0}],
        shaded_regions=[{"xmin": 2, "xmax": 3, "label": "region"}],
        error_bands=[{"x": X, "y1": Y - 0.1, "y2": Y + 0.1}],
        annotations=[{"text": "peak", "xy": (1.57, 1.0)}],
        text_boxes=[{"lines": ["a", "b"], "loc": "lower right"}],
        axes={"xlabel": "Signal", "ylabel": "Resid", "title": "T",
              "subtitle": "S", "xlim": (0, 8)},
        legend={"loc": "upper left"},
    )
    assert ax.get_xlabel() == "Signal"
    assert ax.get_ylabel() == "Resid"
    assert ax.get_title() == "S"
    assert fig._suptitle is not None and fig._suptitle.get_text() == "T"
    assert ax.get_xlim() == (0, 8)
    legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert {"data", "region"} <= set(legend_labels)


def test_no_output_path_writes_nothing(pg: PlotGenerator, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pg.plot(datasets=[{"x": X, "y": Y}])
    assert list(tmp_path.iterdir()) == []


def test_log_scale(pg: PlotGenerator):
    _, ax = pg.plot(datasets=[{"x": X + 1, "y": np.exp(X)}],
                    axes={"yscale": "log"})
    assert ax.get_yscale() == "log"
