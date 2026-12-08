from __future__ import annotations

from pathlib import Path
from typing import Optional
from torch.utils.cpp_extension import include_paths

from .cuda_init import load as jit_load  # 네 wrapper

# ---- paths
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = r"C:\Users\JiWoongChoi\pythonproject\circ_failure"

extra_include_paths = include_paths() + [
    _PROJECT_ROOT,
]

_EXT: Optional[object] = None


def load_slstm_ext(verbose: bool = True, H: int = 128, B: int = 64, num_heads: int = 1):
    global _EXT
    if _EXT is not None:
        return _EXT

    sources = [
        str(_THIS_DIR / "slstm.cc"),
        str(_THIS_DIR / "slstm_forward.cu"),
        str(_THIS_DIR / "slstm_backward.cu"),
        str(_THIS_DIR / "slstm_backward_cut.cu"),  # cut은 일단 제외
        str(_THIS_DIR / "slstm_pointwise.cu"),
        str(_THIS_DIR.parent / "util" / "blas.cu"),
    ]

    include_flags = [f"-I{p}" for p in extra_include_paths]

    macro_flags = [
        f"-DSLSTM_HIDDEN_SIZE={H}",
        f"-DSLSTM_BATCH_SIZE={B}",
        f"-DSLSTM_NUM_HEADS={num_heads}",
        "-DSLSTM_NUM_GATES=4",
        "-DSLSTM_NUM_STATES=4",
        "-DSLSTM_SIMPLE_AGG=1",
        "-DSLSTM_DTYPE_R=float",
        "-DSLSTM_DTYPE_B=float",
        "-DSLSTM_DTYPE_W=float",
        "-DSLSTM_DTYPE_G=float",
        "-DSLSTM_DTYPE_S=float",
        "-DSLSTM_DTYPE_A=float",
    ]

    extra_cflags = include_flags + macro_flags
    extra_cuda_cflags = include_flags + macro_flags

    _EXT = jit_load(
        name="slstm_cuda_v12",
        sources=sources,
        verbose=verbose,
        with_cuda=True,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
    )

    print("[DBG] _THIS_DIR =", _THIS_DIR)
    print("[DBG] sources =", sources)
    return _EXT