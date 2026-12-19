#!/usr/bin/env bash
# Lock Python 3.12 profiles with an explicitly installed uv; no package installation.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for profile in runtime local evaluation ci; do
  uv pip compile "requirements/$profile.in" --python-version 3.12 \
    --generate-hashes --output-file "requirements/$profile.lock" --quiet
 done
