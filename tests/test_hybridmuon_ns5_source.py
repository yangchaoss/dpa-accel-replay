from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KERNEL = (ROOT / "native" / "hybridmuon_ns5.mu").read_text()
BRIDGE = (ROOT / "native" / "musa_driver_bridge.cpp").read_text()


def test_ns5_recurrence_stays_in_shared_memory_within_s5000_limit():
    matrix_bytes = 96 * 96 * 4
    static_shared_bytes = 4 * matrix_bytes + 256 * 4
    assert static_shared_bytes == 148_480
    assert static_shared_bytes <= 196_608
    assert KERNEL.count("__shared__ float") == 5
    assert "__shared__ float x_a[96 * 96]" in KERNEL
    assert "__shared__ float x_b[96 * 96]" in KERNEL
    assert "__shared__ float gram[96 * 96]" in KERNEL
    assert "__shared__ float gram_poly[96 * 96]" in KERNEL
    assert "workspace" not in KERNEL
    assert "const float value = update[index]" in KERNEL


def test_ns5_bridge_launches_ten_256_thread_blocks_without_workspace():
    assert "hybridmuon_ns5, 10, 1, 1, 256, 1, 1, 0" in BRIDGE
    assert "workspace" not in BRIDGE
