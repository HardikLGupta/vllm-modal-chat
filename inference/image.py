"""The container image the GPU runs: Linux, Python, vLLM and our bootstrap code.

An image is a pre-built snapshot of a machine's disk. Every GPU container starts from
it, so nothing is installed at start time. Modal builds it on its own servers, in the
Modal account of the token owner, and caches it: only the first build is slow.

The model weights are not in the image. bootstrap.py downloads them onto the cache volume.

Run this file by itself to build the image ahead of time and watch the build log,
without starting a GPU. It uses the token saved by `modal token set`:

    python -m inference.image
"""

import modal

from inference.config import APP_NAME, CACHE_DIR, PYTHON_VERSION, VLLM_VERSION


def build_image() -> modal.Image:
    """Roughly the same as this Dockerfile:

        FROM python:3.12-slim
        RUN pip install vllm==0.33.0
        ENV HF_HOME=/cache/huggingface VLLM_CACHE_ROOT=/cache/vllm
        COPY inference/ /root/inference/
    """
    return (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)   # minimal Debian Linux with Python
        .uv_pip_install(f"vllm=={VLLM_VERSION}")                 # vLLM, PyTorch, CUDA libraries: the slow step
        .env({"HF_HOME": f"{CACHE_DIR}/huggingface",             # model downloads go to the cache volume
              "VLLM_CACHE_ROOT": f"{CACHE_DIR}/vllm"})           # and so do vLLM's compiled kernels
        .add_local_python_source("inference")                    # our code; added at container start,
    )                                                            # so editing it never triggers a rebuild


if __name__ == "__main__":
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    with modal.enable_output():                                  # print Modal's build log here
        build_image().build(app)
    print("Image ready. Later builds reuse it until this file changes.")
