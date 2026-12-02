set shell := ["bash", "-euo", "pipefail", "-c"]

tools := "tools/deploy_quant"

deploy-quant-test:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={{tools}} python3 -m unittest discover -s {{tools}}/tests

deploy-quant-build-rust:
    bash {{tools}}/build-rust.sh

deploy-quant-image implementation:
    workspace=$(bash {{tools}}/workspace.sh); mkdir -p "$workspace/output/i44/binaries";         docker build --target "{{implementation}}-runtime"         --build-context "binaries=$workspace/output/i44/binaries"         -t "seggpt-i44-{{implementation}}:local" -f {{tools}}/docker/Dockerfile .

deploy-quant-inventory:
    bash {{tools}}/inventory.sh

deploy-quant-audit:
    bash {{tools}}/audit.sh

deploy-quant-load:
    workspace=$(bash {{tools}}/workspace.sh);         docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1         -v "$workspace:/ws" -w "/ws/$(realpath --relative-to="$workspace" .)"         seggpt-rust-spike:local python {{tools}}/load_check.py

deploy-quant-runtime samples="3":
    PYTHONDONTWRITEBYTECODE=1 python3 {{tools}}/runtime.py --samples "{{samples}}"

deploy-quant-report:
    workspace=$(bash {{tools}}/workspace.sh);         python3 {{tools}}/report.py < "$workspace/output/i44/rows.json"         > "$workspace/output/i44/summary.md"
