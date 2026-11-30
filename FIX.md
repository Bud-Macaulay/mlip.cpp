# mlip.cpp performance audit (WASM CPU path)

Profile of `Model.predict` (energy + forces + stress), PET-MAD-XS (`pet-mad-xs.gguf`, 17 MB f32),
rock-salt NaCl cells, single-threaded WASM build, i5-6600K, Node 24.

## How it was measured

No native compiler was available on the audit machine, so the same C++ was compiled to WASM with
function names kept and profiled with Node's sampling profiler. The kernels are the same ones a
native build runs; native timings were **not** measured.

```bash
source ~/emsdk/emsdk_env.sh
emcmake cmake . -Bwasm-prof -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS="--profiling-funcs" -GNinja
cmake --build wasm-prof --target mlipcpp_wasm
node --cpu-prof --cpu-prof-interval 200 bench.mjs wasm-prof/bin/mlipcpp_wasm.js pet-mad-xs.gguf
```

`bench.mjs` loads the model, builds an n×n×n NaCl supercell (rattled by ±0.1 Å), calls
`predict` once to warm up, then times 10 calls. To get self time per function, sum
`timeDeltas` per sample node in the `.cpuprofile`, grouped by `callFrame.functionName`.

## Where the time goes

| self time                                          | 8 atoms | 216 atoms |
|----------------------------------------------------|--------:|----------:|
| matmul (`ggml_vec_dot_f32` + `ggml_compute_forward_mul_mat`) | 35 % | 69 % |
| **tensor copies (`ggml_compute_forward_dup`)**     | **43 %** | 11 %     |
| per-node graph overhead (`ggml_graph_compute_thread`) | 7 %  | 15 %      |
| mlip.cpp itself (neighbour list, graph build, setup) | < 1 % | < 1 %    |

Almost all of the time is in ggml. mlip.cpp's own code (the neighbour list, rebuilding the graph
from the IR on each call, and buffer allocation) costs less than 1 %.

## 1. Weights are re-transposed on every predict, very slowly (fixed experimentally)

**Cause.** Forces come from ggml's automatic backward pass. For `y = mul_mat(W, x)`, the gradient
with respect to `x` is built in `ggml_build_backward_expand` (`src/ggml.c`, `case GGML_OP_MUL_MAT`,
`src1_needs_grads` branch) as:

```c
struct ggml_tensor * src0_t = ggml_cont(ctx, ggml_transpose(ctx, src0));   // src0 = W
```

As a result, every `LINEAR` weight (32 of them) and every attention matmul operand is
transposed and copied again on **every** call, even though the weights never change. Weight
gradients themselves are correctly *not* computed: there is no `out_prod` in the profile.

**Why it is slow.** The copy of a transposed f32 tensor goes through the generic path in
`ggml_compute_forward_dup_bytes` (`src/ggml-cpu/ops.cpp`). This is the branch that ggml itself
marks `"this is not optimal - fix me"`: it makes one `memcpy(dst, src, type_size)` call per
element and reads the source column-wise.

**Fix (ggml, `src/ggml-cpu/ops.cpp`).** Add a fast path for 4-byte elements that copies 32×32
tiles with plain loads and stores. It speeds up every transposed `ggml_cont`, not only the
weights, and should help native builds and the Python wheels too.

```diff
--- a/src/ggml-cpu/ops.cpp
+++ b/src/ggml-cpu/ops.cpp
@@ -387,6 +387,32 @@
                     id += rs * (ne01 - ir1);
                 }
             }
+        } else if (type_size == 4) {
+            // Strided 4-byte source (typically a transpose, e.g. ggml_cont(ggml_transpose(W))
+            // in the mul_mat backward pass): copy in cache-sized tiles, plain loads/stores.
+            // Within a tile, consecutive i01 read consecutive memory when nb01 == 4.
+            const int64_t T = 32;
+            for (int64_t i03 = 0; i03 < ne03; i03++) {
+                for (int64_t i02 = 0; i02 < ne02; i02++) {
+                    const char * src_base = (const char *) src0->data + i02*nb02 + i03*nb03;
+                    char * dst_base = dst_ptr + ((i03*ne02 + i02)*ne01)*rs;
+                    for (int64_t b01 = ir0; b01 < ir1; b01 += T) {
+                        const int64_t e01 = MIN(b01 + T, ir1);
+                        for (int64_t b00 = 0; b00 < ne00; b00 += T) {
+                            const int64_t e00 = MIN(b00 + T, ne00);
+                            for (int64_t i01 = b01; i01 < e01; i01++) {
+                                uint32_t * d = (uint32_t *) (dst_base + i01*rs);
+                                const char * s = src_base + i01*nb01;
+                                for (int64_t i00 = b00; i00 < e00; i00++) {
+                                    uint32_t v;
+                                    memcpy(&v, s + i00*nb00, 4);
+                                    d[i00] = v;
+                                }
+                            }
+                        }
+                    }
+                }
+            }
         } else {
             //printf("%s: this is not optimal - fix me\n", __func__);
```

The change sits inside the existing `if (ggml_is_contiguous(dst))` block, in the case where the
source is not contiguous along its first dimension. The destination offset equals the `id` that
the original loop accumulates, `((i03*ne02 + i02)*ne01 + i01) * rs`, and each thread still
handles only its own rows `[ir0, ir1)`.

**Result** (profiling build with the profiler attached, so absolute times are inflated; compare
the ratios):

| atoms | before   | after    | speed-up |
|------:|---------:|---------:|---------:|
| 8     | 104 ms   | 44 ms    | 2.4×     |
| 216   | 1256 ms  | 1075 ms  | 1.17×    |

Energies and stresses are bit-identical before and after. The share of time in `dup` fell from
43 % to 13 % (8 atoms) and from 11 % to 3 % (216 atoms).

**Where it goes.** The change belongs in **peterspackman/ggml**: mlip.cpp pins it with
`GIT_TAG 7b2db3c7` in `CMakeLists.txt`. Make it a ggml branch or PR, then bump that tag in mlip.cpp.

## 2. Further opportunities (not implemented)

Listed by payoff relative to effort.

1. **Stop transposing constant weights at all (medium).** Even with the fast copy, re-transposing
   the weights is about 13 % of small-system time, and small systems are what relaxations and MD
   run on. Options:
   - keep the built graph and buffers across calls while `n_atoms` and `max_neighbors` are
     unchanged, and constant-fold nodes whose inputs are all weights (compute `Wᵀ` once, then
     drop those nodes from later graph runs);
   - or store `Wᵀ` next to `W` at load time and give ggml's `mul_mat` backward a way to use a
     precomputed transpose.

   Both need changes in mlip.cpp (`GraphModel::predict_single`) and in ggml.
2. **A WASM matmul microkernel (bigger project, biggest gain for large cells).** At 216 atoms,
   about 70 % of the time is matmul. In WASM it is one SIMD128 dot product per output element
   (`ggml_vec_dot_f32`), because ggml's tiled GEMM (`GGML_LLAMAFILE`, `llamafile/sgemm.cpp`)
   only has x86, ARM and PPC paths and is off for WASM. A register-blocked SIMD128 GEMM
   (XNNPACK-style 4×4 or 4×8 tiles) would plausibly be 2–3× faster on that part. Not measured.
3. **Neighbour padding (unmeasured).** Edge tensors are dense,
   `n_edges = n_atoms × max_neighbors` (`interp_.set_dimension` in `predict_single`). For uniform
   crystals the waste is small, but for slabs, surfaces, interfaces or molecules in vacuum, the
   cost follows the most-coordinated atom rather than the mean. To quantify, compare
   `max_neighbors` with the mean neighbour count on a real slab.
4. **Not worth it now.** The non-periodic neighbour list is O(N²)
   (`NeighborListBuilder::build_non_periodic`), and the graph is rebuilt from the IR on every call.
   Both are under 1 % of the time.

## Related: branch `wasm-stress-threads` (already pushed)

- `wasm: return stress for periodic systems`: `predictWithOptions` never set
  `PredictOptions::compute_stress`, so the JS API never returned stress.
- `wasm: copy arrays in bulk across the JS boundary`
- `build(wasm): disable OpenMP`: needed with Emscripten 7.x.
- Optional multithreaded CPU build (`cpu-mt` variant, `threads` option): 2.7× faster on
  4 cores at 216 atoms.
