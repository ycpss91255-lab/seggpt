#!/usr/bin/env bash
set -euo pipefail
docker run --rm --pull=never --network none seggpt-i40-runtime:local --help |
    grep -F 'MODEL_DIR TARGET OUTPUT REF MASK'
