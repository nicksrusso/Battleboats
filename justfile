# Local CI. Mirrors .github/workflows/ci.yml.
#   just setup      install deps and build the Rust extension (release)
#   just ci         the checks CI runs (fast suite, Rust extension built)
#   just ci-full    ci + slow benchmarks + the pure-Python suite without the extension
#   just test       fast pytest only
#   just ui         launch the play-vs-agent UI on http://127.0.0.1:8765

# Runner. In a fresh worktree, `poetry run` may create an empty env of its own;
# then pass PY=/path/to/venv/bin/python.
py := env_var_or_default("PY", "")
run := if py == "" { "poetry run python" } else { py }
pytest := if py == "" { "poetry run pytest" } else { py + " -m pytest" }
jobs := env_var_or_default("JOBS", "4")

default:
    @just --list

setup:
    poetry install -E rust
    {{run}} -m maturin develop --release -m crates/battleboats-py/Cargo.toml

build:
    {{run}} -m maturin develop --release -m crates/battleboats-py/Cargo.toml

# Not a gate: a few files on main are not rustfmt-clean yet.
fmt:
    cargo fmt --all -- --check

rust-test:
    cargo test -p battleboats-core

test *args:
    {{pytest}} -n {{jobs}} {{args}}

# Same checks as the GitHub Actions CI job.
ci: rust-test
    {{run}} -c "import battleboats_core; assert battleboats_core.schema_version() == 1"
    {{pytest}} -n {{jobs}}

# Everything, including slow benchmarks and the suite with the extension hidden.
ci-full: ci
    {{pytest}} -o addopts= -m slow -q
    just python-only

# Pure-Python fallback: hide battleboats_core and run the suite on the reference engine.
python-only:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp=$(mktemp -d)
    printf 'raise ImportError("battleboats_core hidden for the python-only suite")\n' > "$tmp/battleboats_core.py"
    PYTHONPATH="$tmp" {{pytest}} -n {{jobs}} -q
    rm -rf "$tmp"

ui port="8765":
    {{run}} scripts/play_vs_agent.py --checkpoint-dir runs --port {{port}}
