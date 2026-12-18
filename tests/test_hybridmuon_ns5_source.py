from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL = (ROOT / "native" / "hybridmuon_ns5.mu").read_text()
BRIDGE = (ROOT / "native" / "musa_driver_bridge.cpp").read_text()


def test_ns5_recurrence_stays_in_shared_memory_within_s5000_limit():
    matrix_bytes = 96 * 96 * 4
    static_shared_bytes = 2 * matrix_bytes + 256 * 4
    assert static_shared_bytes == 74_752
    assert static_shared_bytes <= 74 * 1024
    assert static_shared_bytes <= 196_608
    assert KERNEL.count("__shared__ float") == 3
    assert "__shared__ float s_a[96 * 96]" in KERNEL
    assert "__shared__ float s_b[96 * 96]" in KERNEL
    assert "const int tx = tid & 15" in KERNEL
    assert "const int ty = tid >> 4" in KERNEL
    assert "float x_reg[6][6]" in KERNEL
    assert "float q_reg[6][6]" in KERNEL
    assert "float acc[6][6]" in KERNEL
    assert "float a_reg[6]" in KERNEL
    assert "float b_reg[6]" in KERNEL
    assert "workspace" not in KERNEL
    assert "const float value = update[index]" in KERNEL


def test_ns5_bridge_launches_ten_256_thread_blocks_without_workspace():
    assert "hybridmuon_ns5, 10, 1, 1, 256, 1, 1, 0" in BRIDGE
    assert "workspace" not in BRIDGE
