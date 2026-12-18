import pytest
import torch

from deepmd_musa_replay.compile2_guard import (
    Compile2Cache,
    DynamicDim,
    ProductEquals,
    StrideEqualsExtent,
    SymbolicContract,
)


CONTRACT = SymbolicContract(
    dimensions=(DynamicDim(0, 0, "nframe", 1, 32), DynamicDim(0, 1, "nodes_per_frame", 1, 256)),
    products=(ProductEquals(((0, 0), (0, 1)), 1080),),
    strides=(StrideEqualsExtent(0, 0, 0, 1),),
)


def test_10x108_and_15x72_share_guarded_train_entry():
    cache = Compile2Cache()
    calls = []

    def compile_fn(fn, example_args, contract):
        calls.append((tuple(example_args[0].shape), contract))
        return fn

    fn = lambda x: x.sum()
    for shape in ((10, 108), (15, 72), (10, 108)):
        x = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
        got = cache.call(fn, x, contract=CONTRACT, compile_fn=compile_fn)
        assert got == x.sum()
    assert len(calls) == 1
    assert cache.stats() == {"misses": 1, "hits": 2, "entries": 1}


def test_bad_relation_falls_back_before_compiled_call():
    cache = Compile2Cache()
    x = torch.ones((10, 107))
    got = cache.call(torch.sum, x, contract=CONTRACT)
    assert got == x.sum()
    assert cache.stats()["preguard_fallbacks"] == 1
    assert cache.stats()["entries"] == 0


def test_domains_and_exact_shape_keys_are_separate():
    cache = Compile2Cache()
    fn = lambda x: x.sum()
    for domain, shape in (("train", (10, 108)), ("validation", (10, 108)), ("train", (15, 72))):
        x = torch.ones(shape)
        cache.call(fn, x, domain=domain, contract=CONTRACT)
    assert cache.stats()["misses"] == 2
    assert cache.stats()["hits"] == 1


def test_compiled_exception_is_not_retried():
    cache = Compile2Cache()
    calls = []

    def fn(x):
        calls.append("eager")
        return x.sum()

    def compile_fn(fn, args, contract):
        def compiled(*args):
            calls.append("compiled")
            raise RuntimeError("compiled entry failure")
        return compiled

    x = torch.ones((10, 108))
    with pytest.raises(RuntimeError, match="compiled entry failure"):
        cache.call(fn, x, contract=CONTRACT, compile_fn=compile_fn)
    assert calls == ["compiled"]
    assert cache.stats()["entries"] == 0


def test_lru_is_bounded():
    cache = Compile2Cache(max_entries=1)
    fn = lambda x: x.sum()
    cache.call(fn, torch.ones(3))
    cache.call(fn, torch.ones(4))
    assert cache.stats()["entries"] == 1
    assert cache.stats()["evictions"] == 1
