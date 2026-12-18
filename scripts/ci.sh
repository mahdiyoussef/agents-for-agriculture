#!/usr/bin/env bash
# Run the same offline regression checks locally and in GitHub Actions.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
ci_python="${PYTHON:-python3}"
report_dir="${CI_REPORT_DIR:-.ci-reports}"
mkdir -p -- "$report_dir"

"$ci_python" -m pip check
"$ci_python" -m compileall -q src tests scripts eval
"$ci_python" -m pytest -m 'not slow' --strict-markers \
  --junitxml="$report_dir/pytest.xml" "$@"
"$ci_python" eval/run_eval.py --static --output-dir "$report_dir/static-eval"
"$ci_python" -m eval.farm_monitor_eval > "$report_dir/farm-eval.json"
cat -- "$report_dir/farm-eval.json"
