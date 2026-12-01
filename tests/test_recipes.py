"""Smoke tests: every public plot recipe renders a PNG from synthetic data."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.image import imread

import detector_plots as dp

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
LOW_DPI = {"dpi": 40}  # keep renders fast

_rng = np.random.default_rng(0)

# --- synthetic inputs --------------------------------------------------------

GAIN = 1.5
MEAN = np.linspace(100, 40000, 40)
VAR = MEAN / GAIN + 25.0
NOISE = np.sqrt(VAR)
SLOPE, INTERCEPT = np.polyfit(MEAN[:30], VAR[:30], 1)

EXPTIME = np.linspace(0.1, 20, 25)
SIGNAL = 2000.0 * EXPTIME + 50.0
RESID = _rng.normal(0, 0.2, EXPTIME.size)

IMAGE = _rng.normal(1000.0, 5.0, (64, 64))
MASK = _rng.random((64, 64)) > 0.95

CTE_SIG = np.logspace(2, 4.5, 8)
CTE = 1.0 - 1e-5 * (1.0 + 1e3 / CTE_SIG)
CTI = 1.0 - CTE
TRAIL = [50.0 * np.exp(-i / 2.0) for i in range(12)]
BASE = [0.5] * 12

HOURS = np.linspace(0, 24, 200)
TAU = np.logspace(-2, 1, 10)

# --- one entry per public recipe --------------------------------------------

CASES: dict[str, tuple[Callable[..., None], dict[str, Any]]] = {
    "plot_ptc": (dp.plot_ptc, {
        "all_mean_signals": MEAN, "all_variances": VAR,
        "fit_mean_signals": MEAN[:30], "fit_variances": VAR[:30],
        "excluded_mean_signals": MEAN[30:], "excluded_variances": VAR[30:],
        "ptc_gain_e_per_adu": GAIN, "ptc_slope": SLOPE, "ptc_intercept": INTERCEPT,
        "read_noise_e": 7.5,
    }),
    "plot_noise_vs_signal": (dp.plot_noise_vs_signal, {
        "all_mean_signals": MEAN, "all_noises": NOISE,
        "fit_mean_signals": MEAN[:30], "fit_noises": NOISE[:30],
        "excluded_mean_signals": MEAN[30:], "excluded_noises": NOISE[30:],
        "ptc_gain_e_per_adu": GAIN,
    }),
    "plot_variance_ratio": (dp.plot_variance_ratio, {
        "mean_signals": MEAN, "measured_variances": VAR,
        "expected_variances": VAR * 1.02, "title": "Variance ratio",
    }),
    "plot_variance_ratio_by_exposure": (dp.plot_variance_ratio_by_exposure, {
        "exposure_times": np.linspace(0.1, 20, MEAN.size), "measured_variances": VAR,
        "expected_variances": VAR * 1.02, "title": "Variance ratio",
    }),
    "plot_linearity_curve": (dp.plot_linearity_curve, {
        "exposure_times": EXPTIME, "mean_signals": SIGNAL,
        "fit_exposure_times": EXPTIME[:20], "fit_mean_signals": SIGNAL[:20],
        "title": "Linearity",
    }),
    "plot_linearity_residuals": (dp.plot_linearity_residuals, {
        "exposure_times": EXPTIME, "residuals_percent": RESID, "title": "Residuals",
    }),
    "plot_linearity_residuals_low": (dp.plot_linearity_residuals_low, {
        "exposure_times": EXPTIME, "residuals_global": RESID, "title": "Low residuals",
    }),
    "plot_image": (dp.plot_image, {"data": IMAGE, "title": "Image"}),
    "plot_superbias_image": (dp.plot_superbias_image, {
        "data": IMAGE, "title": "Superbias"}),
    "plot_deviation_map": (dp.plot_deviation_map, {
        "deviation_data": IMAGE - IMAGE.mean(), "title": "Deviation"}),
    "plot_2d_histogram": (dp.plot_2d_histogram, {"data": IMAGE, "title": "2D hist"}),
    "plot_clipped_mask": (dp.plot_clipped_mask, {"mask_data": MASK, "title": "Mask"}),
    "plot_histogram_log": (dp.plot_histogram_log, {"data": IMAGE, "title": "Log hist"}),
    "plot_noise_histogram": (dp.plot_noise_histogram, {
        "data": IMAGE, "title": "Noise hist"}),
    "plot_row_profile": (dp.plot_row_profile, {"data": IMAGE, "title": "Row"}),
    "plot_column_profile": (dp.plot_column_profile, {"data": IMAGE, "title": "Col"}),
    "plot_radial_profile": (dp.plot_radial_profile, {
        "radius": np.arange(30.0), "median": 1000 - np.arange(30.0),
        "std": np.full(30, 3.0), "title": "Radial",
    }),
    "plot_column_means": (dp.plot_column_means, {"data": IMAGE, "title": "Col means"}),
    "plot_row_medians": (dp.plot_row_medians, {"data": IMAGE, "title": "Row medians"}),
    "plot_full_well_vs_gain": (dp.plot_full_well_vs_gain, {
        "gain_labels": ["low", "medium", "high"],
        "full_well_values": np.array([80000.0, 40000.0, 15000.0]),
    }),
    "plot_cte_vs_signal": (dp.plot_cte_vs_signal, {
        "serial_signals": CTE_SIG, "serial_cte": CTE,
        "parallel_signals": CTE_SIG, "parallel_cte": CTE,
    }),
    "plot_cti_vs_signal": (dp.plot_cti_vs_signal, {
        "serial_signals": CTE_SIG, "serial_cti": CTI,
        "parallel_signals": CTE_SIG, "parallel_cti": CTI,
    }),
    "plot_deferred_charge_vs_signal": (dp.plot_deferred_charge_vs_signal, {
        "serial_signals": CTE_SIG, "serial_deferred": CTI * CTE_SIG,
        "serial_deferred_std": 0.1 * CTI * CTE_SIG,
    }),
    "plot_eper_edge_profiles": (dp.plot_eper_edge_profiles, {
        "edge_profiles": [[s] * 5 for s in CTE_SIG[:3]],
        "trailing_profiles": [[t * k for t in TRAIL] for k in (1, 2, 3)],
        "signal_levels": CTE_SIG[:3],
    }),
    "plot_eper_trailing_detail": (dp.plot_eper_trailing_detail, {
        "trailing_profile": TRAIL, "baseline_profile": BASE,
        "signal_level": 10000.0, "cte": 0.99999, "cti": 1e-5,
    }),
    "plot_exponential_profile_fit": (dp.plot_exponential_profile_fit, {
        "trailing_profile": TRAIL, "fit_profile": TRAIL, "f": 0.6, "r_squared": 0.99,
        "signal_level": 10000.0,
    }),
    "plot_transfer_fraction_vs_signal": (dp.plot_transfer_fraction_vs_signal, {
        "signals": CTE_SIG, "f_values": np.linspace(0.5, 0.7, CTE_SIG.size),
        "f_uncertainties": np.full(CTE_SIG.size, 0.02),
    }),
    "plot_corrected_cti_comparison": (dp.plot_corrected_cti_comparison, {
        "signals": CTE_SIG, "cti_raw": CTI, "cti_corrected": CTI * 0.5,
    }),
    "plot_stability_time_series": (dp.plot_stability_time_series, {
        "time_hours": HOURS,
        "panels": [
            {"y": 1000 + 0.1 * HOURS + _rng.normal(0, 0.5, HOURS.size),
             "ylabel": "Bias (ADU)", "trend": (0.1, 1000.0)},
            {"y": _rng.normal(0, 0.1, HOURS.size), "ylabel": "Gain change (%)",
             "reference": 0.0},
        ],
        "title": "Stability",
    }),
    "plot_allan_deviation": (dp.plot_allan_deviation, {
        "series": [{"tau": TAU, "adev": 0.1 / np.sqrt(TAU), "label": "bias"}],
        "title": "Allan deviation",
    }),
    "plot_stability_tile_map": (dp.plot_stability_tile_map, {
        "values": _rng.normal(0, 1, (4, 8)), "title": "Tiles",
    }),
}


def test_every_public_recipe_is_covered():
    public = {n for n in dp.__all__ if n not in ("PlotGenerator", "__version__")}
    assert public == set(CASES), (
        f"missing tests: {sorted(public - set(CASES))}; "
        f"stale tests: {sorted(set(CASES) - public)}"
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_recipe_writes_png(name: str, tmp_path: Path):
    func, kwargs = CASES[name]
    # Nested path also checks that parent directories are created.
    out = tmp_path / "nested" / f"{name}.png"
    func(**kwargs, output_path=str(out), **LOW_DPI)
    assert out.is_file(), f"{name} did not write {out}"
    assert out.read_bytes()[:8] == PNG_MAGIC


# --- behaviour checks ---------------------------------------------------------

@pytest.mark.parametrize("bad_gain", [0.0, -1.0])
def test_ptc_rejects_non_positive_gain(bad_gain: float, tmp_path: Path):
    kwargs = dict(CASES["plot_ptc"][1], ptc_gain_e_per_adu=bad_gain)
    with pytest.raises(ValueError, match="gain"):
        dp.plot_ptc(**kwargs, output_path=str(tmp_path / "ptc.png"))


def test_ptc_electron_units(tmp_path: Path):
    out = tmp_path / "ptc_e.png"
    dp.plot_ptc(**CASES["plot_ptc"][1], units="e-", loglog=True,
                output_path=str(out), **LOW_DPI)
    assert out.is_file()


def test_plot_image_rejects_non_2d(tmp_path: Path):
    with pytest.raises(ValueError):
        dp.plot_image(np.arange(10.0), title="1D", output_path=str(tmp_path / "x.png"))


def test_figsize_and_dpi_kwargs_control_output(tmp_path: Path):
    out = tmp_path / "sized.png"
    dp.plot_image(IMAGE, title="Sized", output_path=str(out),
                  figsize_x=4, figsize_y=3, dpi=50)
    h, w = imread(out).shape[:2]
    # Saved with bbox_inches="tight", so allow some slack around 200x150.
    assert 120 <= w <= 260 and 90 <= h <= 200, (w, h)
    assert w > h


def test_unknown_kwargs_are_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.DEBUG, logger="detector_plots"):
        dp.plot_image(IMAGE, title="Img", output_path=str(tmp_path / "x.png"),
                      not_a_real_option=1, **LOW_DPI)
    assert "not_a_real_option" in caplog.text
