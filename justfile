set shell := ["bash", "-euo", "pipefail", "-c"]

tools := "tools/deploy_quant"

deploy-quant-test:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={{tools}} python3 -m unittest discover -s {{tools}}/tests

deploy-quant-build-rust:
    bash {{tools}}/build-rust.sh

deploy-quant-image implementation:
    bash {{tools}}/build-image.sh "{{implementation}}"

deploy-quant-inventory:
    bash {{tools}}/inventory.sh

deploy-quant-audit:
    bash {{tools}}/audit.sh

deploy-quant-load:
    workspace=$(bash {{tools}}/workspace.sh);         docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1         -v "$workspace:/ws" -w "/ws/$(realpath --relative-to="$workspace" .)"         seggpt-rust-spike:local python {{tools}}/load_check.py

deploy-quant-runtime samples="3":
    PYTHONDONTWRITEBYTECODE=1 python3 {{tools}}/runtime.py --samples "{{samples}}"

deploy-quant-runtime-slim samples="3":
    PYTHONDONTWRITEBYTECODE=1 python3 {{tools}}/runtime.py --samples "{{samples}}" --modes python-slim

deploy-quant-report:
    workspace=$(bash {{tools}}/workspace.sh); \
        PYTHONDONTWRITEBYTECODE=1 python3 {{tools}}/summarize.py "$workspace/output/i44"; \
        python3 {{tools}}/report.py < "$workspace/output/i44/rows.json" \
        > "$workspace/output/i44/summary.md"

# 傳入 --no-cache 可重建所有映像層。
rust-runtime-image *flags:
    docker build {{flags}} --target runtime -t seggpt-i40-runtime:local rust
    bash rust/runtime-check.sh

rust-runtime-test *flags:
    docker build {{flags}} --target test -t seggpt-i40-test:local rust
    docker run --rm --network none seggpt-i40-test:local

rust-runtime-smoke $model_dir:
    docker build --target smoke-tools -t seggpt-i40-smoke:local rust
    bash rust/runtime-gpu.sh "$model_dir"

rust-memory-baseline samples="3":
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/deploy_quant python3 tools/rust_memory/baseline.py --samples "{{samples}}"

rust-memory-python-ort-pair samples="3":
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/deploy_quant \
        python3 tools/rust_memory/baseline.py --python-ort-pair --samples "{{samples}}"

rust-memory-summary:
    workspace=$(bash {{tools}}/workspace.sh); \
        PYTHONDONTWRITEBYTECODE=1 python3 tools/rust_memory/summarize.py "$workspace/output/i54/baseline.json"

rust-memory-build:
    bash tools/rust_memory/build.sh

rust-memory-experiment name *options:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/deploy_quant python3 tools/rust_memory/experiment.py "{{name}}" {{options}}

rust-memory-verify name:
    workspace=$(bash {{tools}}/workspace.sh); \
        checkout="/ws/$(realpath --relative-to="$workspace" .)"; \
        docker run --rm --network none -v "$workspace:/ws" \
            -e PYTHONDONTWRITEBYTECODE=1 -e SEGGPT_WORKSPACE=/ws \
            -e "PYTHONPATH=$checkout/tools/onnx_export" \
            seggpt-rust-spike:local python "$checkout/tools/rust_memory/verify.py" "/ws/output/i54/{{name}}"

rust-memory-prebuild:
    bash tools/rust_memory/prebuild.sh

rust-memory-image target:
    docker build --target "{{target}}" -t "seggpt-i54-{{target}}:local" tools/rust_memory/docker

rust-memory-deployment *options:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/deploy_quant python3 tools/rust_memory/deployment.py {{options}}

rust-memory-experiment-summary:
    workspace=$(bash {{tools}}/workspace.sh); \
        PYTHONDONTWRITEBYTECODE=1 python3 tools/rust_memory/summarize.py "$workspace/output/i54" --experiments

rust-memory-scan label image:
    bash tools/rust_memory/scan.sh "{{label}}" "{{image}}"
