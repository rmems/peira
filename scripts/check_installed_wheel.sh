#!/usr/bin/env bash
# Run from the repository root with the selected Python and uv on PATH.
set -euo pipefail

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

python --version
uv --version
printf '%s\n' 'uv_build==0.11.6' | tee "$scratch/build-constraints.txt"
uv build --wheel --force-pep517 --python "$(command -v python)" \
    --build-constraint "$scratch/build-constraints.txt" --out-dir "$scratch/dist"
wheel=("$scratch"/dist/*.whl)

uv venv --python "$(command -v python)" "$scratch/venv"
uv pip install --python "$scratch/venv/bin/python" "${wheel[0]}"

mkdir "$scratch/run" "$scratch/fixture"
cd "$scratch/run"
unset PYTHONPATH
"$scratch/venv/bin/python" -I - "${wheel[0]}" <<'PY'
import sys
from zipfile import ZipFile

with ZipFile(sys.argv[1]) as wheel:
    files = set(wheel.namelist())
assert {
    "peira/__init__.py",
    "benchmarks/cli.py",
    "benchmarks/runner.py",
    "benchmarks/wikitext/loader.py",
} <= files
resources = {
    name for name in files
    if not name.endswith(("/", ".py")) and ".dist-info/" not in name
}
assert resources == {
    "peira/data/swe_bench_live/baselines.json",
    "peira/data/swe_bench_live/multi_swe_bench_rust_239.json",
}, resources
PY

cat > "$scratch/fixture/smoke.jsonl" <<'JSON'
{"prompt":"The cat sat on the","reference":"mat"}
JSON
cat > "$scratch/fixture/smoke.json" <<'JSON'
{
  "run_name": "installed-wheel-smoke",
  "model": {"backend": "mock", "name": "fixture", "revision": "local"},
  "quantization": ["fp16"],
  "datasets": [{"name": "smoke", "source": "jsonl", "path": "smoke.jsonl"}]
}
JSON
"$scratch/venv/bin/peira" --help
"$scratch/venv/bin/peira" --config "$scratch/fixture/smoke.json" --output-dir reports
test -n "$(find reports/json -name '*.json' -type f -size +0c -print -quit)"
test -n "$(find reports/csv -name '*.csv' -type f -size +0c -print -quit)"
