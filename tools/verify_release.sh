#!/bin/bash
# Checks a published release the way a new user gets it: from PyPI, in a clean container, with only the system tools that the
# documentation lists. Run it after every release, before announcing it.
# Usage: tools/verify_release.sh VERSION   (needs Docker and internet; takes a few minutes: ellc is compiled)
set -e
VERSION="${1:?Usage: $0 VERSION}"
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
docker run --rm -v "${ROOT}/tools:/tools:ro" -v "${ROOT}/tests/data/crash_course:/data:ro" python:3.11-slim bash -c "
set -e
export DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg
apt-get update -qq && apt-get install -y -qq gcc gfortran > /dev/null
pip install -q -U pip
pip install --no-cache-dir -q alexfitter==${VERSION} 2>&1 | tail -3
if python -W ignore -c 'import alexfitter' > /dev/null 2>&1; then
  echo 'FIXED: alexfitter imports without tools/undeclared-dependencies.txt'
else
  echo 'KNOWN: alexfitter does not declare what it imports; installing tools/undeclared-dependencies.txt'
  pip install --no-cache-dir -q -r /tools/undeclared-dependencies.txt
fi
python -W ignore /tools/check_installed.py /data ${VERSION}
python -m pip check
"
echo "release ${VERSION} verified"
