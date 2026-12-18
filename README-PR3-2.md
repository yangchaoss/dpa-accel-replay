# PR-3.2 compile cache guard

`Compile2Cache` shares an entry across declared symbolic dimensions only when
all ranges, product relations, stride relations and full tensor metadata pass
before dispatch. It retains phase/domain, exact static sizes, storage offsets,
layout flags, and the input alias pattern. Unsupported inputs and failed guards
run the eager function before any compiled call. Exceptions from a compiled
call propagate without retry.

The compiler callback must produce a callable with symbolic dimensions matching
the declared contract. This helper does not infer guards from generated source
or certify a vendor AOT wrapper. `tests/test_compile2_guard.py` is standalone;
`tests/h_compile2_bench.py` measures a 40-call S5000 synthetic 10x108/15x72
shape workload. That probe is not a DeePMD `auto:1024` training acceptance.

`deepmd_musa_replay` extends its package search path so the independent PR-3.3
checkout can be added to `PYTHONPATH` alongside this source tree. For a
production wheel, combine the Python sources and build the shared distribution
once; do not install two wheels with the same distribution name separately.
