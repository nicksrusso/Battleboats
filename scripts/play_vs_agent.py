"""Local page to play a full game against random, scripted, or a checkpoint.

    poetry run python scripts/play_vs_agent.py --checkpoint-dir runs --port 8765

Open the printed URL. One game at a time. The board steps the Rust core by default (``--backend python`` for the
reference engine). The scripted opponent sees the
whole board; a checkpoint uses the same fog and action masks as training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from battleboats.ui.server import serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--device",
        default="auto",
        help="cpu, cuda, cuda:N, or auto. ROCm reports the AMD GPU as cuda.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "rust"),
        default="auto",
        help="Engine for the interactive board. auto (default) uses the Rust core "
        "when battleboats_core is built, else the Python reference engine.",
    )
    args = parser.parse_args()
    from battleboats.backend_select import resolve_backend

    backend = resolve_backend(args.backend)
    serve(args.host, args.port, args.checkpoint_dir, args.device, backend=backend)


if __name__ == "__main__":
    main()
