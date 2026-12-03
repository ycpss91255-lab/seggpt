#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i44"
mkdir -p "$out"
prefix=
if [[ ${1:-} == python-slim ]]; then
    prefix=python-slim-
fi
date -u +%FT%TZ > "$out/${prefix}audit-date.txt"
rust_job=
if [[ -z $prefix ]]; then
crate=$(cat "$out/rust-source.txt")
docker run --rm -v "$workspace:/ws" \
    -e "I44_TOOLS=/ws/$(realpath --relative-to="$workspace" tools/deploy_quant)" -w "$crate" \
    -e CARGO_HOME=/ws/.cache/i44-cargo -e CARGO_TARGET_DIR=/ws/.cache/i44-geiger-target \
    -e RUSTUP_HOME=/ws/.cache/i44-rustup \
    seggpt-rust-spike:local bash -uo pipefail -c '
    out=/ws/output/i44
    rustc --version || exit
    export RUSTC="$(rustup which --toolchain 1.92.0 rustc)"
    "$RUSTC" --version
    cargo tree --locked --edges normal --no-dedupe -p seggpt_rs --prefix none --format "{p}" \
        | python "$I44_TOOLS/counts.py" > "$out/cargo-tree.txt"
    grep -Enr "\bunsafe\b" --include="*.rs" src > "$out/project-unsafe.txt"
    echo $? > "$out/project-unsafe.exit"
    for tool in audit geiger; do
        case "$tool" in
            audit) version=0.23.0; features=() ;;
            geiger) version=0.13.0; features=(--features vendored-openssl) ;;
        esac
        path="$CARGO_HOME/bin/cargo-$tool"
        if [[ ! -x "$path" ]]; then
            CARGO_TARGET_DIR=/ws/.cache/i44-tool-target cargo install --locked --jobs 4 --version "$version" "${features[@]}" "cargo-$tool" \
                > "$out/cargo-$tool-install.log" 2>&1 || continue
        fi
        "$path" --version
        if [[ "$tool" == audit ]]; then
            "$path" audit --db /ws/.cache/i44-advisory-db --json \
                > "$out/cargo-audit.json" 2> "$out/cargo-audit.log"
            echo $? > "$out/cargo-audit.exit"
            python -c "import json,sys; print(json.load(sys.stdin)[\"database\"][\"last-commit\"])" \
                < "$out/cargo-audit.json" > "$out/rustsec-revision.txt"
        else
            "$path" geiger --output-format Json --locked \
                > "$out/cargo-geiger.json" 2> "$out/cargo-geiger.log"
            echo $? > "$out/cargo-geiger.exit"
        fi
    done
' > "$out/rust-audit-tools.log" 2>&1 &
rust_job=$!
fi
docker run --rm -v "$workspace:/ws" -e PIP_CACHE_DIR=/ws/.cache/i44-pip \
    -e "I44_PIP_PREFIX=$prefix" \
    seggpt-rust-spike:local bash -euc '
    out=/ws/output/i44
    python -m venv /ws/.cache/i44-audit
    audit=/ws/.cache/i44-audit/bin
    "$audit/pip" install pip-audit==2.10.1
    "$audit/pip-audit" --version
    "$audit/python" -c "import json,sys; print(*[p[\"name\"]+\"==\"+p[\"version\"] for p in json.load(sys.stdin)], sep=chr(10))" \
        < "$out/${I44_PIP_PREFIX}pip-list.json" > "$out/${I44_PIP_PREFIX}python-pins.txt"
    status=0
    "$audit/pip-audit" -r "$out/${I44_PIP_PREFIX}python-pins.txt" --no-deps --disable-pip \
        --cache-dir /ws/.cache/i44-pypi-advisories --format=json \
        --output "$out/${I44_PIP_PREFIX}pip-audit.json" || status=$?
    echo "$status" > "$out/${I44_PIP_PREFIX}pip-audit.exit"
' > "$out/${prefix}pip-audit.log" 2>&1 &
python_job=$!
status=0
if [[ -n $rust_job ]]; then
    wait "$rust_job" || status=1
fi
wait "$python_job" || status=1
PYTHONDONTWRITEBYTECODE=1 python3 tools/deploy_quant/summarize.py "$out"
exit "$status"
