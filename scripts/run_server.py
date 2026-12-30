from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chunker.inference import OnnxChunker
from chunker.server import create_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local ONNX HTTP chunking server.")
    parser.add_argument(
        "--model-dir",
        default="outputs/minilm_v3_pruned45k",
        help="Directory containing ONNX model, tokenizer.json, and inference_config.json.",
    )
    parser.add_argument(
        "--model-file",
        default="model_int8.onnx",
        help="ONNX filename inside --model-dir.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (use 0 for an ephemeral port).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request HTTP access logs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    t0 = time.perf_counter()
    chunker = OnnxChunker(args.model_dir, model_file=args.model_file)
    load_ms = (time.perf_counter() - t0) * 1000.0

    model_info = {
        "model": chunker.config.get("model_name", Path(args.model_dir).name),
        "model_file": chunker.onnx_path.name,
    }
    server = create_server(
        chunker,
        host=args.host,
        port=args.port,
        model_info=model_info,
        quiet=args.quiet,
    )
    bound_host, bound_port = server.server_address[0], server.server_address[1]
    base_url = f"http://{bound_host}:{bound_port}"

    print(
        f"Chunker ONNX server ready in {load_ms:.1f} ms\n"
        f"  Model:  {model_info['model']} ({model_info['model_file']})\n"
        f"  Health: GET  {base_url}/health\n"
        f"  Chunk:  POST {base_url}/chunk\n"
        f"Press Ctrl-C to stop.",
        flush=True,
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down chunker server...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
