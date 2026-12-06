#!/bin/bash
# Builds alexfitter, installs what was built in a clean virtual environment and checks that it carries what it promises.
# What the tests of the repository cannot see, because they run on the source tree: a file missing from the package, an import
# that only works from the checkout, a dependency that is not declared.
# Usage: tools/verify_package.sh [python]   (default: python3, 3.11; needs gcc and gfortran: ellc is built from source)
set -e
PYTHON="${1:-python3}"
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

"${PYTHON}" -m pip install -q build
"${PYTHON}" -m build --outdir "${WORK}/dist" . > "${WORK}/build.log" 2>&1 || { tail -30 "${WORK}/build.log"; exit 1; }
"${PYTHON}" -m venv "${WORK}/venv"
"${WORK}/venv/bin/python" -m pip install -q "${WORK}"/dist/*.whl > "${WORK}/install.log" 2>&1 || { tail -30 "${WORK}/install.log"; exit 1; }

cd "${WORK}"   # away from the checkout, so that nothing is imported from the source tree
export MPLBACKEND=Agg
if "${WORK}/venv/bin/python" -W ignore -c "import alexfitter" > "${WORK}/import.log" 2>&1; then
  echo "FIXED: the wheel imports without the dependencies of tools/undeclared-dependencies.txt. Remove that file, its use in tox.ini"
  echo "       and in this script, and the xfail of test_the_wheel_declares_what_the_package_imports."
else
  echo "KNOWN: the wheel does not declare what it imports: $(tail -1 "${WORK}/import.log")"
  echo "       installing tools/undeclared-dependencies.txt, as SHERLOCK does with its own pins (docs/TESTING.md)"
  "${WORK}/venv/bin/python" -m pip install -q -r "${ROOT}/tools/undeclared-dependencies.txt" > "${WORK}/deps.log" 2>&1 \
    || { tail -30 "${WORK}/deps.log"; exit 1; }
fi
"${WORK}/venv/bin/python" -W ignore "${ROOT}/tools/check_installed.py" "${ROOT}/tests/data/crash_course"
"${WORK}/venv/bin/python" -m pip check
echo "package verified"
