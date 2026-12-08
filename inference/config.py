"""Settings for the vLLM server that runs on the Modal GPU.

Both sides read this file: the launcher (our side) and the bootstrap (inside the GPU
container), so they always agree.
"""

from dataclasses import dataclass

APP_NAME = "vllm-modal-chat"             # Modal app the GPU sandboxes run under
VOLUME_NAME = "vllm-modal-chat-cache"    # Modal Volume that caches weights and compiled kernels
CACHE_DIR = "/cache"                     # where the volume is mounted inside the sandbox

PYTHON_VERSION = "3.12"
VLLM_VERSION = "0.33.0"                  # pinned: 0.34.0 failed to start the engine in the Session 3 lab
PORT = 8000


@dataclass(frozen=True)
class HFRepo:
    """A Hugging Face repository pinned to one commit."""

    repo: str
    revision: str


BASE_MODEL = HFRepo("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
BASE_MODEL_NAME = "qwen2.5"              # the name requests use for the base model

# Adapter name (used in the request's `model` field) -> pinned repository.
ADAPTERS = {
    "ecommerce": HFRepo("mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned",
                        "1be604dd15401cc47bee2a47659a7e02311eb83d"),
}


def adapter_dir(name: str) -> str:
    """Where an adapter is stored in the sandbox. The commit is in the path, so a new pin
    never picks up stale files from the cache volume."""
    return f"{CACHE_DIR}/adapters/{name}/{ADAPTERS[name].revision}"


def vllm_serve_args() -> list[str]:
    """The `vllm serve` command line.

    The API key is not on it: vLLM reads it from the VLLM_API_KEY environment variable,
    which keeps it out of the startup log, where vLLM prints its arguments.
    """
    return [
        "vllm", "serve", BASE_MODEL.repo,
        "--revision", BASE_MODEL.revision,
        "--served-model-name", BASE_MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--max-model-len", "4096",               # longest conversation (prompt + answer) in tokens
        "--gpu-memory-utilization", "0.85",      # share of GPU memory vLLM may take
        "--max-cudagraph-capture-size", "64",    # record CUDA graphs for batches up to 64: faster start
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",   # tool calls, Qwen's format
        "--enable-lora",
        "--max-lora-rank", "16",                 # the ecommerce adapter is rank 16
        "--max-loras", "1",                      # adapter slots on the GPU: one adapter
        "--lora-modules", *(f"{name}={adapter_dir(name)}" for name in ADAPTERS),
    ]
