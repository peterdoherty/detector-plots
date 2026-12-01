"""The package version has a single source and matches installed metadata."""

from importlib.metadata import version

import detector_plots
from detector_plots import helpers, plot_generator


def test_version_is_single_sourced():
    assert detector_plots.__version__ == helpers.__version__
    assert plot_generator.__version__ == helpers.__version__


def test_version_matches_installed_metadata():
    # pyproject.toml reads the version from helpers.__version__; if this fails,
    # reinstall the package (pip install -e .) to refresh the metadata.
    assert version("detector-plots") == detector_plots.__version__
