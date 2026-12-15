# Local CI. Mirrors .github/workflows/ci.yml.
#   just setup      install deps and build the Rust extension (release)
#   just ci         the checks CI runs (fast suite, Rust extension built)
#   just ci-full    ci + slow benchmarks + the pure-Python suite without the extension
#   just test       fast pytest only
#   just ui         launch the play-vs-agent UI on http://127.0.0.1:8765

py := env_var_or_default("PY", "python")
jobs := env_var_or_default("JOBS", "4")

default:
    @just --list

setup:
    poetry install -E rust
    poetry run maturin develop --release -m crates/battleboats-py/Cargo.toml

build:
    poetry run maturin develop --release -m crates/battleboats-py/Cargo.toml

# Not a gate: a few files on main are not rustfmt-clean yet.
fmt:
    cargo fmt --all -- --check

rust-test:
    cargo test -p battleboats-core

test *args:
    poetry run pytest -n {{jobs}} {{args}}

# Same checks as the GitHub Actions CI job.
ci: rust-test
    poetry run python -c "import battleboats_core; assert battleboats_core.schema_version() == 1"
    poetry run pytest -n {{jobs}} tests/golden tests/test_rust_parity.py tests/test_rust_engine_facade.py -q
    poetry run pytest -n {{jobs}}

# Everything, including slow benchmarks and the suite with the extension hidden.
ci-full: ci
    poetry run pytest -o addopts= -m slow -q
    just python-only

# Pure-Python fallback: hide battleboats_core and run the suite on the reference engine.
python-only:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    printf 'raise ImportError("battleboats_core hidden for the python-only suite")\n' > "$tmp/battleboats_core.py"
    PYTHONPATH="$tmp" poetry run pytest -n {{jobs}} -q
    rm -rf "$tmp"

ui port="8765":
    poetry run python scripts/play_vs_agent.py --checkpoint-dir runs --port {{port}}
