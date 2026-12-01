# detector-plots

Plotting recipes for scientific detector characterization (CCD / CMOS):
photon transfer curves, linearity, variance ratios, charge transfer
efficiency, stability, and image diagnostics.

Each recipe is a single function that takes NumPy arrays plus fit results
and writes a consistently styled Matplotlib figure to disk. All recipes share
one dictionary-driven rendering engine, `PlotGenerator`, which you can also
use directly for custom plots.

## Installation

Requires Python 3.14+.

```bash
git clone https://github.com/peterdoherty/detector-plots.git
cd detector-plots
pip install -e .            # or: pip install -e ".[dev]" for test/lint tools
```

Runtime dependencies: `numpy`, `matplotlib`, `scipy`.

## Quick start

```python
import numpy as np
from detector_plots import plot_ptc, plot_image

# Synthetic photon transfer data (ADU)
gain = 1.5                                  # e-/ADU
mean = np.linspace(100, 40000, 40)
var = mean / gain + 25.0
slope, intercept = np.polyfit(mean[:30], var[:30], 1)

plot_ptc(
    all_mean_signals=mean, all_variances=var,
    fit_mean_signals=mean[:30], fit_variances=var[:30],
    excluded_mean_signals=mean[30:], excluded_variances=var[30:],
    ptc_gain_e_per_adu=gain, ptc_slope=slope, ptc_intercept=intercept,
    read_noise_e=7.5,
    units="e-",                             # or "ADU"
    output_path="out/ptc.png",              # parent dirs are created
    header_info={"instrument": "TestCam", "detector": "CCD0"},
)

plot_image(
    np.random.default_rng(0).normal(1000, 5, (256, 256)),
    title="Bias frame",
    output_path="out/bias.png",
    figsize_x=6, figsize_y=5, dpi=150,
)
```

Recipes save to `output_path` and close the figure. Pass `show=True` to
display it interactively instead.

## Available plots

| Module | Functions |
|---|---|
| `plot_ptc` | `plot_ptc`, `plot_noise_vs_signal` |
| `plot_variance` | `plot_variance_ratio`, `plot_variance_ratio_by_exposure` |
| `plot_linearity` | `plot_linearity_curve`, `plot_linearity_residuals`, `plot_linearity_residuals_low` |
| `plot_images` | `plot_image`, `plot_superbias_image`, `plot_deviation_map`, `plot_2d_histogram`, `plot_clipped_mask`, `plot_histogram_log`, `plot_noise_histogram`, `plot_row_profile`, `plot_column_profile`, `plot_radial_profile`, `plot_column_means`, `plot_row_medians`, `plot_full_well_vs_gain` |
| `plot_cte` | `plot_cte_vs_signal`, `plot_cti_vs_signal`, `plot_deferred_charge_vs_signal`, `plot_eper_edge_profiles`, `plot_eper_trailing_detail`, `plot_exponential_profile_fit`, `plot_transfer_fraction_vs_signal`, `plot_corrected_cti_comparison` |
| `plot_stability` | `plot_stability_time_series`, `plot_allan_deviation`, `plot_stability_tile_map` |

All functions are importable from the top-level `detector_plots` package.
See each function's docstring for its parameters.

## Common keyword arguments

Every recipe accepts these layout options through `**kwargs`:

| Keyword | Effect |
|---|---|
| `figsize_x`, `figsize_y` | Figure size in inches (both required) |
| `dpi` | Output resolution (default 300) |
| `xlim`, `ylim`, `xscale`, `yscale` | Axis limits and scales |
| `legend_loc`, `legend_fontsize`, `legend_frameon`, `legend_ncol` | Legend styling |
| `grid_visible`, `grid_linestyle`, `grid_color`, `grid_alpha` | Grid styling |
| `colorbar_visible`, `colorbar_label`, `colorbar_orientation`, `colorbar_shrink` | Colorbar (image plots) |
| `show` | Call `plt.show()` instead of closing the figure |

Many recipes also take `header_info` (a dict with `instrument`, `detector`,
`date_obs`, `mode`) and `hdu`, which are used to build a subtitle.
Unrecognized keywords are ignored and logged at DEBUG level.

## Custom plots with `PlotGenerator`

```python
from detector_plots import PlotGenerator

pg = PlotGenerator()
pg.plot(
    output_path="out/custom.png",
    datasets=[
        {"type": "scatter", "x": x, "y": y, "label": "data", "color": "C0"},
        {"type": "line", "x": x, "y": model, "label": "fit", "color": "k"},
    ],
    horizontal_lines=[{"y": 0.0, "label": "zero", "color": "gray"}],
    text_boxes=[{"lines": ["Gain: 1.50 e-/ADU"], "loc": "lower right"}],
    axes={"xlabel": "Signal (ADU)", "ylabel": "Residual (%)", "title": "My plot"},
)
```

Supported dataset types: `line`, `step`, `scatter`, `errorbar`, `hist`,
`imshow`. See the `PlotGenerator.plot` docstring for every option.

## Development

```bash
pip install -e ".[dev]"
ruff check src
mypy src
pytest
```

## License

GNU General Public License v3.0. Copyright (C) 2026 Smithsonian
Astrophysical Observatory. See [LICENSE](LICENSE) and [copyright](copyright).
