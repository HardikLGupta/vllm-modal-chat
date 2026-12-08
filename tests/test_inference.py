"""Unit tests for the GPU-side settings and the log reader. No GPU or Modal account needed."""

from inference.config import ADAPTERS, BASE_MODEL, BASE_MODEL_NAME, adapter_dir, vllm_serve_args
from inference.launcher import LogTail


def test_serve_args_pin_the_model_and_enable_tools_and_lora():
    args = vllm_serve_args()
    assert args[:3] == ["vllm", "serve", BASE_MODEL.repo]
    assert args[args.index("--revision") + 1] == BASE_MODEL.revision
    assert args[args.index("--served-model-name") + 1] == BASE_MODEL_NAME
    assert args[args.index("--tool-call-parser") + 1] == "hermes"
    assert "--enable-lora" in args and "--enable-auto-tool-choice" in args


def test_serve_args_never_carry_the_api_key():
    assert "--api-key" not in vllm_serve_args()


def test_every_adapter_is_served_from_its_pinned_directory():
    args = vllm_serve_args()
    assert args[args.index("--lora-modules") + 1:] == [f"{name}={adapter_dir(name)}" for name in ADAPTERS]
    assert all(repo.revision in adapter_dir(name) for name, repo in ADAPTERS.items())


def test_log_tail_redacts_the_api_key():
    log = LogTail(iter(["starting\n", "key=SECRET-KEY\n"]), secret="SECRET-KEY")
    log.thread.join(timeout=5)
    assert log.text() == "starting\nkey=[redacted]\n"
