#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../src:$PWD/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -n "${ELAN_HOME:-}" ]]; then export PATH="$ELAN_HOME/bin:$PATH"; fi
if [[ -d build/iv/usr/bin ]]; then export PATH="$PWD/build/iv/usr/bin:$PATH"; fi

rev=0b06afae38ece1838c779047f70e3143ae8686c2
if [[ ! -e upstream ]]; then
    git init -q upstream
    git -C upstream fetch -q --depth=1 https://github.com/huawei-csl/optilean.git "$rev"
    git -C upstream checkout -q --detach FETCH_HEAD
fi
if [[ "$(git -C upstream rev-parse HEAD)" != "$rev" || -n "$(git -C upstream status --porcelain)" ]]; then
    echo "Expected a clean OptiLean checkout at $rev in upstream/" >&2
    exit 1
fi

mkdir -p build
python mesh.py
python layout.py
python check.py
python -u simulate.py "$@"
