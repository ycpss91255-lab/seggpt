#!/usr/bin/env bash
set -euo pipefail

recipe=$(realpath "$(dirname "$0")/../justfile")
cache="$(just -f "$recipe" --evaluate workspace)/.cache"
mkdir -p "$cache"
workspace=$(mktemp -d "$cache/i36-workspace.XXXXXX")
trap 'rm -rf -- "$workspace"' EXIT
mkdir -p "$workspace/data/testset"

for layout in src .worktree/feat-36-rust-ort; do
    checkout="$workspace/$layout"
    mkdir -p "$checkout/rust"
    cp "$recipe" "$checkout/rust/justfile"
    derived=$(env -u SEGGPT_WORKSPACE just -f "$checkout/rust/justfile" --evaluate rust_dir)
    if [[ "$derived" != "/ws/$layout/rust" ]]; then
        echo "預期容器路徑 /ws/$layout/rust，實際值 $derived" >&2
        exit 1
    fi
done

mv "$workspace/data/testset" "$workspace/data/testset.hidden"
derived=$(SEGGPT_WORKSPACE="$workspace" just -f "$checkout/rust/justfile" --evaluate workspace)
if [[ "$derived" != "$workspace" ]]; then
    echo "預期 SEGGPT_WORKSPACE=$workspace，實際值 $derived" >&2
    exit 1
fi
derived=$(env -u SEGGPT_WORKSPACE just -f "$checkout/rust/justfile" --evaluate workspace)
if [[ "$derived" != "${cache%/.cache}" ]]; then
    echo "預期繼續往上找到 ${cache%/.cache}，實際值 $derived" >&2
    exit 1
fi

# Fixture 位於真實 workspace 下，將 fixture 根目錄模擬成搜尋邊界。
mkdir -p "$workspace/bin"
cat > "$workspace/bin/dirname" <<'SH'
#!/usr/bin/env bash
if [[ "$1" == "$SEGGPT_TEST_SEARCH_ROOT" ]]; then
    printf '/\n'
else
    exec "$SEGGPT_TEST_DIRNAME" "$@"
fi
SH
chmod +x "$workspace/bin/dirname"
if message=$(env -u SEGGPT_WORKSPACE PATH="$workspace/bin:$PATH" \
    SEGGPT_TEST_SEARCH_ROOT="$workspace" SEGGPT_TEST_DIRNAME="$(command -v dirname)" \
    just -f "$checkout/rust/justfile" --evaluate workspace 2>&1); then
    echo "找不到 data/testset 時應要求設定 SEGGPT_WORKSPACE" >&2
    exit 1
fi
if [[ "$message" != *"找不到 data/testset，請設定 SEGGPT_WORKSPACE"* ]]; then
    printf '%s\n' "$message" >&2
    exit 1
fi
