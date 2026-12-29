#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/8] Checking zero .github/workflows/ policy..."
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows/ directory is forbidden (CI must remain 100% local)"
    exit 1
fi

echo "[2/8] Checking zero external dependencies in Cargo.toml..."
if awk '/^\[dependencies\]/{f=1;next}/^\[/{f=0}f && /[^[:space:]]/ && !/^#/' crates/hotelling-core/Cargo.toml | grep -q .; then
    echo "FAIL: crates/hotelling-core/Cargo.toml must have zero external dependencies"
    exit 1
fi
if awk '/^\[dependencies\]/{f=1;next}/^\[/{f=0}f && /[^[:space:]]/ && !/^#/' crates/hotelling-cli/Cargo.toml | grep -v '^hotelling-core[[:space:]]*=' | grep -q .; then
    echo "FAIL: crates/hotelling-cli/Cargo.toml may only depend on hotelling-core"
    exit 1
fi

echo "[3/8] Checking zero unwrap()/expect()/unsafe in library/CLI src..."
if grep -rnE '\.(unwrap|expect)\(' crates/hotelling-core/src/; then
    echo "FAIL: unwrap()/expect() found in library code"
    exit 1
fi
if grep -rnE 'unsafe[[:space:]]*\{' crates/hotelling-core/src/ crates/hotelling-cli/src/; then
    echo "FAIL: unsafe block found"
    exit 1
fi

echo "[4/8] Checking repository file sizes (< 2 MB excluding target/.git)..."
BIG_FILES="$(find . -path './target' -prune -o -path './.git' -prune -o -type f -size +2M -print)"
if [ -n "$BIG_FILES" ]; then
    echo "FAIL: files > 2 MB detected:"
    echo "$BIG_FILES"
    exit 1
fi

echo "[5/8] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[6/8] Running cargo clippy (-D warnings) and cargo doc (-D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

echo "[7/8] Running cargo test --workspace (debug + release)..."
cargo test --workspace
cargo test --workspace --release

echo "[8/8] Running CLI smoke test (JSON validation)..."
cargo run --quiet --release -p hotelling-cli -- benchmark --paths 5000 --json > /tmp/hotelling_verify_bench.json
python3 -m json.tool /tmp/hotelling_verify_bench.json > /dev/null
rm -f /tmp/hotelling_verify_bench.json

echo "ALL CHECKS PASSED."
