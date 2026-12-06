"""What the installed package promises: it imports, it carries its files, it says which version it is and what it needs."""
import importlib
import importlib.metadata as metadata
import pathlib
import re

import pytest

pytestmark = pytest.mark.smoke

ROOT = pathlib.Path(__file__).resolve().parents[1]
PUBLIC = ["ns_fit", "mcmc_fit", "ns_output", "mcmc_output", "show_initial_guess", "calculate_model", "update_params",
          "fullplot", "get_ns_posterior_samples", "get_mcmc_posterior_samples", "q_to_u", "u_to_q", "GUI", "config"]


def test_the_package_imports_and_has_the_public_names():
    alexfitter = importlib.import_module("alexfitter")
    assert [name for name in PUBLIC if not hasattr(alexfitter, name)] == []


def test_the_installed_version_is_the_one_of_setup_py():
    declared = re.search(r'version\s*=\s*"([^"]+)"', (ROOT / "setup.py").read_text()).group(1)
    assert metadata.version("alexfitter") == declared


def test_the_package_carries_the_files_that_it_uses():
    package = pathlib.Path(importlib.import_module("alexfitter").__file__).parent
    assert (package / "GUI.ipynb").is_file()
    assert (package / "_static" / "_logos" / "logo_circ.png").is_file()  # the logo that GUI.ipynb shows


NEEDED_TO_IMPORT = {"seaborn", "tqdm", "statsmodels", "dynesty"}  # found by installing the wheel in an empty environment
NEEDED_TO_SAMPLE = {"h5py"}  # emcee's HDFBackend, which mcmc_fit uses


@pytest.mark.xfail(strict=True, reason="setup.py declares only ellc: `pip install alexfitter` and `import alexfitter` fails with "
                                       "ModuleNotFoundError: seaborn. SHERLOCK works because it declares them itself. "
                                       "When install_requires is completed this test passes: remove the xfail.")
def test_the_wheel_declares_what_the_package_imports():
    declared = {re.split(r"[<>=!~;\[ ]", requirement)[0].lower().replace("_", "-")
                for requirement in (metadata.requires("alexfitter") or [])}
    assert (NEEDED_TO_IMPORT | NEEDED_TO_SAMPLE) <= declared


def test_what_the_package_needs_to_import_is_installed_here():
    """The suite installs the packages that the wheel does not declare (tox.ini): this is the check that it did."""
    assert [name for name in sorted(NEEDED_TO_IMPORT | NEEDED_TO_SAMPLE) if importlib.util.find_spec(name) is None] == []
