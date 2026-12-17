# Benchmarks

Operator benchmarks record shapes, dtype, device, warmup, synchronization policy, forward
and backward timing, and peak memory. Performance results do not substitute for numerical,
gradient, or model-quality validation.


## 4SAIL synthetic CPU memory probe

`sail_memory.py` supplies isolated, opt-in operators to the Ecole E000.16f
smoke harness. The fixture has two blocks, width 64, four heads, 32-symbol
segments, zero dropout, 4× adaptive MLPs and eight IDs including four reserved
IDs. Only CPU FP32 and adaptive execution are under test. The harness supplies
generated ABCD symbols and matched controls. No installed preset, operator
dispatch, dataset, tokenizer or checkpoint schema changes.

* `direct` evaluates the original residual MLP using its tensors directly.
* `batched` uses independent per-row fast weights, batched projections and
  matrix products, current query rows only, and one validity check per segment.
  Chunk length one preserves the reference sequential gradient anchors.
* `partial1` computes an inner partial derivative holding the key and value
  fixed using views of the incoming weights. The reference first write can
  also differentiate through the pre-read. Both retain the outer graph.
* `chunk16` evaluates 16 independent inner partial gradients at the incoming
  weights, then applies momentum, decay and causal post-reads in order.
  Comparing it with `partial1` isolates the anchor change. This prototype
  still has a sequential scan and can use more memory for expanded weights.

Both partial-gradient variants change model semantics. Do not interchange
their states or archive them as reference checkpoints. Use the same variant
for restoration and record the variant in the experiment fingerprint.
The prototypes use synbio-torch internals at the locked revision.

Run the synthetic tests from the ATCG-FM root.

```bash
PYTHONPATH=benchmarks uv run pytest -q benchmarks/test_sail_memory.py
```

The scalar oracle changes the evaluation point of the original one-row
gradient to check the chunked path independently. Tests include right padding,
stream isolation, suffix causality, carried gradients, higher derivatives,
per-parameter gradients, projection histories and state round trips.
Direct substitution must match exactly on the fixture. Batched operations
use FP32 absolute tolerance 3e-5 and relative tolerance 3e-4 against the
appropriate oracle. Timings and long-run quality must be assessed separately.
