"""Serve one pinned assistant or simulator model on an authorized RunPod GPU pod."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bizagent_inference import InferenceEngine, create_server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Pinned role/model and manually verified RunPod deployment JSON")
    parser.add_argument("--artifact_dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--test-mode", action="store_true", help="CPU-only local random fixture; forbidden for real benchmark collection")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    key_env = config.get("api_key_env", "BIZAGENT_MODEL_API_KEY")
    artifact_env = config.get("artifact_key_env", key_env)
    api_key = os.environ.get(key_env, "")
    artifact_key = os.environ.get(artifact_env, "")
    # Validate secrets and deployment before downloading/loading any weights.
    if len(api_key) < 16 or len(artifact_key) < 16:
        parser.error("API and artifact key environment variables must contain private keys of at least 16 characters")
    if not args.test_mode:
        InferenceEngine._check_deployment(config)
    engine = InferenceEngine.from_config(config, args.artifact_dir, test_mode=args.test_mode)
    server = create_server(engine, api_key=api_key, artifact_key=artifact_key, host=args.host, port=args.port)
    print(json.dumps(engine.model_info, indent=2), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
