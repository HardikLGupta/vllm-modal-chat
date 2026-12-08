"""Entry point inside the GPU sandbox: fetch the pinned weights, then become the vLLM server.

Run as `python -m inference.bootstrap`.
"""

import os
import sys

from inference.config import ADAPTERS, BASE_MODEL, adapter_dir, vllm_serve_args


def main() -> None:
    # Installed with vLLM, so it exists only in the GPU image, not on our machine.
    from huggingface_hub import snapshot_download  # pyright: ignore[reportMissingImports]

    if not os.environ.get("VLLM_API_KEY"):        # vLLM reads its API key from here
        sys.exit("VLLM_API_KEY is not set; refusing to start an open server")

    print(f"[bootstrap] downloading {BASE_MODEL.repo}", flush=True)
    snapshot_download(BASE_MODEL.repo, revision=BASE_MODEL.revision)
    for name, repo in ADAPTERS.items():
        print(f"[bootstrap] downloading adapter {name}", flush=True)
        snapshot_download(repo.repo, revision=repo.revision, local_dir=adapter_dir(name))

    os.environ["HF_HUB_OFFLINE"] = "1"            # everything is local now: no surprise downloads
    os.dup2(sys.stdout.fileno(), sys.stderr.fileno())   # one log stream for the launcher to read
    print("[bootstrap] starting vLLM", flush=True)
    args = vllm_serve_args()
    os.execvp(args[0], args)                      # replace this process with vLLM


if __name__ == "__main__":
    main()
