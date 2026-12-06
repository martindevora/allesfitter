#!/bin/bash

set -e

run_tests=false
git_tag=""
for arg in "$@"; do
  if [[ "${arg}" == "--tests" ]]; then
    run_tests=true
  elif [[ -z "${git_tag}" ]]; then
    git_tag="${arg}"
  else
    echo "Unknown argument: ${arg}" >&2
    exit 1
  fi
done
if [[ -z "${git_tag}" ]]; then
  echo "Usage: $0 VERSION [--tests]" >&2
  exit 1
fi

CONDA_EXE="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "${CONDA_EXE}" ]]; then
  echo "Could not find conda. Set CONDA_EXE before running this script." >&2
  exit 1
fi
CONDA_BASE="$(${CONDA_EXE} info --base)"
export CONDA_EXE
export PATH="${CONDA_BASE}/condabin:${CONDA_BASE}/bin:${PATH}"

rm -f tests.log
rm -rf dist* .tox .pytest_cache build alexfitter-reqs *egg-info
"${CONDA_EXE}" env remove -n alexfitter-reqs -y 2>/dev/null || true
if [[ "${run_tests}" == true ]]; then
  # the stages of docs/TESTING.md that the release runs: gha and local, then the package that would be published
  "${CONDA_BASE}/bin/python" -m pip install -q tox-conda
  "${CONDA_BASE}/bin/python" -m tox -r -e py311-gha,py311-local > tests.log
  grep -q "congratulations" tests.log || { echo "Tests failed (tests.log); release aborted." >&2; exit 1; }
  bash tools/verify_package.sh python || { echo "The built package fails its check; release aborted." >&2; exit 1; }
else
  echo "Skipping tests (use --tests to run them)."
fi
"${CONDA_EXE}" create --override-channels -c conda-forge -n alexfitter-reqs python=3.10 -y
RELEASE_PYTHON="${CONDA_BASE}/envs/alexfitter-reqs/bin/python"
"${RELEASE_PYTHON}" -m pip install -U pip setuptools numpy==2.1.1
sed -i '23s/.*/version = "'${git_tag}'",/' setup.py
"${RELEASE_PYTHON}" -m pip install -e .
"${RELEASE_PYTHON}" -m pip list --format=freeze > requirements.txt
git add requirements.txt setup.py
git commit -m "Preparing release ${git_tag}"
git tag "${git_tag}" -m "New release"
git push
git push --tags
set +e
rm -rf alexfitter-reqs dist* .tox .pytest_cache build *egg-info
"${CONDA_EXE}" env remove -n alexfitter-reqs -y 2>/dev/null || true
