#!/usr/bin/env bash
# Usage: bash run_fbhp_sequential.sh [number_of_runs] [output_dir]
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
runs=${1:-2}
output=${2:-json_automl_f1_v0p5_pilot}
python=${PYTHON_BIN:-python3.8}
worker=fbhp_automl_comparison_v_0p5.py
[[ $runs =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid number of runs'; exit 2; }
command -v "$python" >/dev/null && [[ -f $worker ]] || { echo 'Python or worker not found'; exit 2; }
mkdir -p "$output/logs" || exit 2
# Prevent concurrent launches using the same output directory.
exec 9>"$output/.lock"
flock -n 9 || { echo 'Another benchmark is running in this directory'; exit 2; }
frameworks=(Fedot AutoSklearn TPOT AutoGluon H2O FLAML)
failed=0
complete_json() {
    "$python" - "$1" "$2" "$3" <<'PY'
import json, sys, math
try:
    with open(sys.argv[1]) as f:
        r = json.load(f)[0]
    n = int(sys.argv[2])
    ok = (r['status'] == 'complete' and r['run'] == n and
          r['seed'] == 1001 + 37*n and r['estimator'] == sys.argv[3] and
          len(r['y_pred']) == len(r['y_test']) == 199 and
          all(math.isfinite(x) for x in r['y_pred'] + r['y_test']))
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
}
for ((run=0; run<runs; run++)); do
    for framework in "${frameworks[@]}"; do
        printf -v key 'fbhp_automl_run_%02d_f1_%s_fbhp' "$run" "${framework,,}"
        json="$output/$key.json"
        if complete_json "$json" "$run" "$framework"; then
            echo "Skipping completed: $key"
            continue
        fi
        attempt=$(mktemp -d "$output/logs/${key}_XXXXXX") || exit 2
        # Preserve any failed/incomplete result before retrying.
        if [[ -f $json ]]; then mv -- "$json" "$attempt/previous.json" || exit 2; fi
        echo "Starting $key (seed=$((1001+37*run)))"
        free -h > "$attempt/memory_before.txt"
        "$python" -u "$worker" --frameworks "$framework" --start-run "$run" --runs 1 --output "$output" 2>&1 | tee "$attempt/run.log"
        rc=${PIPESTATUS[0]}
        free -h > "$attempt/memory_after.txt"
        echo "$rc" > "$attempt/exit_code.txt"
        if [[ $rc == 0 ]] && complete_json "$json" "$run" "$framework"; then
            echo "Completed: $key"
        else
            echo "FAILED: $key (exit=$rc); see $attempt"
            failed=$((failed+1))
        fi
    done
done
echo "Failed attempts in this launch: $failed"
(( failed == 0 ))
