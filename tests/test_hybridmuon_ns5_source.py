from pathlib import Path

from deepmd_musa_replay.hybridmuon_native import (
    _LOCAL_LIMIT,
    _MAX_ADAM,
    _MAX_MATRICES,
    _WIDE_LIMIT,
)


ROOT = Path(__file__).resolve().parents[1]
KERNEL = (ROOT / "native" / "hybridmuon_ns5.mu").read_text()
BRIDGE = (ROOT / "native" / "musa_driver_bridge.cpp").read_text()

STATIC_SHARED_BYTES = 96 * 132 * 4 + 96 * 100 * 4 + 4 * 256 * 4 + 4 + 4


def test_generic_matrix_bounds_cover_all_hybridmuon_shapes():
    assert (_LOCAL_LIMIT, _WIDE_LIMIT) == (96, 128)
    assert (_MAX_MATRICES, _MAX_ADAM) == (16, 16)


def test_step_kernel_keeps_generic_tiles_in_shared_memory_within_s5000_limit():
    assert STATIC_SHARED_BYTES == 93_192
    assert STATIC_SHARED_BYTES <= 196_608
    assert KERNEL.count("__shared__ float") == 5
    assert "__shared__ float s_a[96 * R3_STRIDE_A]" in KERNEL
    assert "__shared__ float s_b[96 * R3_STRIDE_B]" in KERNEL
    assert "__shared__ float partial[4][256]" in KERNEL
    assert "const int tx = tid & 15" in KERNEL
    assert "const int ty = tid >> 4" in KERNEL
    assert "float x_reg[R3_TR][R3_TC]" in KERNEL
    assert "float q_reg[R3_TR][R3_TC]" in KERNEL
    assert "float acc[R3_TR][R3_TC]" in KERNEL
    assert "float av[R3_TR]" in KERNEL
    assert "float bv[R3_TC]" in KERNEL
    assert "#define R3_TR 6" in KERNEL
    assert "#define R3_TC 8" in KERNEL
    assert "__builtin_fmaf(av[i], bv[j], acc[i][j])" in KERNEL
    assert "workspace" not in KERNEL


def test_step_kernel_folds_optimizer_state_into_the_same_block():
    assert KERNEL.count("__global__") == 2
    assert "r3_hybridmuon_step(R3MuonBatch batch" in KERNEL
    assert "r3_hybridmuon_adam(R3AdamBatch batch" in KERNEL
    for token in (
        "if (batch.use_momentum)",
        "if (batch.use_magma)",
        "R3_MAGMA_EMA",
        "R3_MAGMA_MIN",
        "param_ptr[idx] * decay",
        "sqrtf(v / bias_corr2) + eps",
    ):
        assert token in KERNEL


def test_struct_layouts_mirror_between_kernel_and_bridge():
    for name in (
        "struct R3MuonBatch",
        "struct R3AdamBatch",
        "long long grad[R3_MAX_MATRICES]",
        "long long momentum[R3_MAX_MATRICES]",
        "long long magma[R3_MAX_MATRICES]",
        "float lr_scale[R3_MAX_MATRICES]",
        "float damping[R3_MAX_MATRICES]",
        "int use_momentum",
        "int use_magma",
        "long long exp_avg_sq[R3_MAX_ADAM]",
        "float bias_corr2[R3_MAX_ADAM]",
        "int numel[R3_MAX_ADAM]",
    ):
        assert name in KERNEL, name
        assert name in BRIDGE, name


def test_bridge_launches_generic_batched_kernels_without_workspace():
    assert "muModuleGetFunction(&hybridmuon_step, module, \"r3_hybridmuon_step\")" in BRIDGE
    assert "muModuleGetFunction(&hybridmuon_adam, module, \"r3_hybridmuon_adam\")" in BRIDGE
    assert "hybridmuon_step, static_cast<unsigned int>(count), 1, 1, 256, 1, 1, 0" in BRIDGE
    assert "hybridmuon_adam, static_cast<unsigned int>(count), 1, 1, 256, 1, 1, 0" in BRIDGE
    assert "workspace" not in BRIDGE
