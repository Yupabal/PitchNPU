# PitchFormer v1.0 — Hardware & Fixed-Point Architecture Specification

**PitchFormer** is an ultra-low-latency, pure-integer Tiny Transformer NPU designed in synthesizable Verilog RTL for the **Digilent Zybo Z7-20 (Zynq-7020)** SoC. It targets Automated Ball-Strike (ABS) and pitch-type classification directly from kinematic pitch trajectory sequences, eliminating all floating-point arithmetic and hardware dividers while achieving bit-exact parity between the Python Golden Model and RTL simulation.

---

## 1. Target Task & Performance Goal

* **Input**: A pitch trajectory sampled over $T = 8$ sequential time frames as the ball approaches home plate, with $F_{\text{in}} = 4$ kinematic features per frame: `(x, y, z, v)` (horizontal break/location, distance to plate, height above ground, instantaneous velocity), quantized to signed `INT8`.
* **Outputs (Multi-Task Head)**:
  1. **ABS Zone Call** (2 classes): `Ball` (class 0), `Strike` (class 1)
  2. **Pitch Type** (3 classes): `Fastball` (class 0), `Slider` (class 1), `Curveball` (class 2)
* **Latency Target**: `< 1 ms` end-to-end inference per pitch on Zybo Z7-20 PL (e.g., at 100 MHz clock, 1 ms = 100,000 cycles; pure compute is ~1,192 ideal systolic array cycles + data movement/nonlinear ops).

---

## 2. Model Topology & Tensor Dimensions

Every tensor dimension is a multiple of `4` to ensure **100% spatial alignment** (zero wasted edge lanes) on the `4×4` Systolic Array.

### 2.1 Hyperparameters

| Parameter | Symbol | Value | Hardware Rationale |
| :--- | :---: | :---: | :--- |
| Sequence Length | $T$ | `8` | Power of 2 (`>>> 3` mean pooling, two 4-row tiles) |
| Input Feature Dim | $F_{\text{in}}$ | `4` | Matches 1 column-tile of the `4×4` Systolic Array (`x, y, z, v`) |
| Model Hidden Dim | $D$ | `16` | $4 \times 4$ tiles; `>>> 4` mean-of-squares in RMSNorm |
| Attention Heads | $H$ | `2` | Clean split of $D = 16$ |
| Head Dimension | $d_k$ | `8` | $2 \times 4$ tiles per head |
| Encoder Layers | $L$ | `1` | Fits weights entirely in on-chip BRAM/registers (~2.4 KB) |
| FFN Hidden Dim | $D_{\text{ff}}$ | `32` | Expansion ratio $2\times$ ($8 \times 4$ tiles), ReLU activation |
| Classifier Output Dim | $C_{\text{pad}}$ | `8` | 2 ABS + 3 Pitch Type logits + 3 zero-padded lanes (multiple of 4) |

### 2.2 Layer-by-Layer Dataflow, Parameter Count, and MAC Breakdown

| Stage | Operation / Shape | Weight Bytes (`INT8`) | MACs per Pitch |
| :--- | :--- | :---: | :---: |
| **Input Projection** | `[8×4] × [4×16]` + bias `[16]` | `64` | `512` |
| **Positional Encoding** | Add learned/fixed PE `[8×16]` | `128` | `0` |
| **Pre-Norm 1 (RMSNorm)** | Normalize `[8×16]` with `gamma [16]` | `16` | `—` (LUT) |
| **Q, K, V Projections** | `3 × ([8×16] × [16×16])` | `768` | `6,144` |
| **Attention Scores** | 2 heads: `[8×8] × [8×8]^T` | `0` | `1,024` |
| **Int-Softmax** | Row-wise over `[8×8]` per head (scale $1/\sqrt{d_k}$ folded into requant) | `0` | `—` (LUT) |
| **Context ($P \times V$)** | 2 heads: `[8×8] × [8×8]` | `0` | `1,024` |
| **Output Projection + Residual** | `[8×16] × [16×16]` + Residual add | `256` | `2,048` |
| **Pre-Norm 2 (RMSNorm)** | Normalize `[8×16]` with `gamma [16]` | `16` | `—` (LUT) |
| **FFN Up + ReLU** | `[8×16] × [16×32]` + `ReLU` | `512` | `4,096` |
| **FFN Down + Residual** | `[8×32] × [32×16]` + Residual add | `512` | `4,096` |
| **Mean Pool** | Sum over $T=8$ rows, arithmetic shift `>>> 3` → `[1×16]` | `0` | `0` |
| **Classification Head** | `[1×16] × [16×8]` (lanes `0..1`: ABS, `2..4`: Type, `5..7`: pad) | `128` | `128` |
| **Total** | | **`2,400` B (~2.4 KB)** | **`19,072` MACs** |

*(Note: Optional INT32 biases and per-layer dyadic requantization constants `(M, S)` add negligible parameter metadata.)*

---

## 3. Pure-Integer Arithmetic Specification (Bit-Exact Python ↔ RTL)

To guarantee **0-bit discrepancy** between the Python Golden Model (`sw/`) and Verilog RTL (`rtl/`), every arithmetic stage uses fixed two's-complement integer operations with explicit bit widths and rounding.

### 3.1 GEMM & Dyadic Requantization

1. **MAC Accumulation**:
   * Operands: signed `INT8` activation `a` (`[-128, 127]`) and signed `INT8` weight `w` (`[-128, 127]`).
   * Product: `INT16` (`a * w`).
   * Accumulator: signed `INT32` (`acc += a * w` plus optional `INT32` bias).
2. **Dyadic Scale-Shift Requantization (`requant.v`)**:
   * Instead of floating-point scaling $y = \text{round}(s \cdot \text{acc})$, each layer uses an offline-calibrated unsigned multiplier $M \in [0, 65535]$ (`UINT16`) and right-shift $S \in [1, 31]$ (`UINT5`) such that $s \approx M / 2^S$.
   * **Exact Formula (Round-Half-Up in Two's Complement)**:
     ```text
     prod   = signed_int64(acc) * signed_int64(M)     // 48-bit signed intermediate
     rounded = (prod + (1 << (S - 1))) >>> S          // arithmetic right shift
     y_int8 = clip(rounded, -128, 127)                // symmetric INT8 saturation
     ```
   * **Python Equivalence**: Python integer `>>` on arbitrary-precision signed `int` performs exact arithmetic floor-shift identical to Verilog's `$signed(...) >>> S`.
   * **Attention $1/\sqrt{d_k}$ Scaling**: Since $d_k = 8$ is constant, $1/\sqrt{8}$ is folded directly into the dyadic `(M, S)` requantization factor after the $Q \times K^T$ GEMM.

### 3.2 Hardware-Friendly Integer Softmax (`int_softmax.v`)

Standard Softmax requires $\exp(x)$ and floating-point division. PitchFormer replaces both with a **3-stage pure-integer LUT pipeline** operating row-wise over $N = 8$ logits:

1. **Max Subtraction (Overflow Prevention)**:
   * Find row maximum $x_{\max} = \max_{j \in [0, 7]} x_j$.
   * Compute non-positive differences $d_j = x_j - x_{\max} \in [-255, 0]$.
2. **Exponential LUT (`ExpLUT`, 64 entries × `UINT8`)**:
   * Clamp $d_j$ to the supported input domain (e.g., $[-63, 0]$; values $< -63$ map to `0`).
   * Index `ExpLUT` directly with `-d_j` (or a quantized shift step) to produce $e_j \in [0, 255]$ (`UINT8`), representing $\lfloor 255 \cdot \exp(\Delta \cdot d_j) + 0.5 \rfloor$.
3. **Leading-One Normalized Reciprocal (`RecipLUT`, 64 entries × `UINT16`)**:
   * Sum row exponentials: $S = \sum_{j=0}^{7} e_j \in [1, 2040]$ (`UINT12`, guaranteed $\ge 1$ because $d_{j_{\max}} = 0 \implies e_{j_{\max}} = 255$).
   * Find the MSB position $k = \lfloor \log_2(S) \rfloor$ (`leading-one detector`, $k \in [8, 10]$ for $S \ge 255$, or general $k \in [0, 11]$).
   * Normalize $S$ into $[32, 63]$ by taking the top 6 significant bits starting from bit $k$ (shifting left or right by $|k - 5|$) to index a 64-entry `RecipLUT`, returning a normalized reciprocal mantissa $R$.
   * Multiply $e_j \times R$ and arithmetic right-shift by $k$ (plus fixed LUT scaling shift) to output normalized attention probabilities $p_j \in [0, 127]$ (`INT8` non-negative so $P \times V$ executes on the exact same signed `INT8` Systolic Array).

### 3.3 Hardware-Friendly Integer RMSNorm (`int_rmsnorm.v`)

RMSNorm avoids mean-subtraction variance passes while preserving Transformer stability:

1. **Mean of Squares (Divider-Free)**:
   * Given token vector $x \in \text{INT8}^{16}$ ($D = 16$):
   * Compute sum of squares: $SS = \sum_{i=0}^{15} x_i^2 \in [0, 16 \times 128^2 = 262144]$ (`UINT19`).
   * Compute mean square via shift: $MS = (SS + 8) \gg 4$ (or floor $SS \gg 4$, fixed identically in Python & RTL). Add fixed integer $\epsilon_{\text{int}} = 1$ to guarantee $MS \ge 1$.
2. **Leading-One Normalized Inverse Square Root (`InvSqrtLUT`, 64 entries × `UINT16`)**:
   * Detect MSB position $k = \lfloor \log_2(MS) \rfloor$ (`UINT5`).
   * Extract normalized 6-bit index $(k \bmod 2, \text{top } 5 \text{ mantissa bits})$ into a 64-entry `InvSqrtLUT` to obtain scaled $1/\sqrt{MS}$ mantissa $G$, together with right-shift offset derived from $\lfloor k / 2 \rfloor$.
3. **Affine Scale & Requantize**:
   * Multiply `x_i * G * gamma_i`, shift right, and saturate to `INT8` `[-128, 127]`.

### 3.4 Residual Connections

* Elementwise addition of two `INT8` tensors (or aligned fixed-point scales via dyadic `(M_a, M_b, S)` rescaling) saturated to `INT8` `[-128, 127]`.

---

## 4. Core NPU Hardware Architecture

### 4.1 4×4 Weight-Stationary Systolic Array (`systolic_array.v` + `pe.v`)

* **16 Processing Elements (`PE[0..3][0..3]`)** arranged in a 2D mesh.
* **Weight-Stationary Dataflow**:
  * A `4×4` weight tile is preloaded into PE local weight registers.
  * Activations (`INT8`) stream left-to-right across rows with 1-cycle diagonal skewing.
  * Partial sums (`INT32`) accumulate top-to-bottom down columns.
  * Supports arbitrary $M \times K \times N$ tiled GEMM where $M, K, N$ are multiples of 4.

```text
           W_tile preloaded in PE[r][c]
                   (INT8)
                      |
                      v
  Act[r=0] ---> [ PE00 ] ---> [ PE01 ] ---> [ PE02 ] ---> [ PE03 ]
                   |             |             |             |
  Act[r=1] ---> [ PE10 ] ---> [ PE11 ] ---> [ PE12 ] ---> [ PE13 ]
                   |             |             |             |
  Act[r=2] ---> [ PE20 ] ---> [ PE21 ] ---> [ PE22 ] ---> [ PE23 ]
                   |             |             |             |
  Act[r=3] ---> [ PE30 ] ---> [ PE31 ] ---> [ PE32 ] ---> [ PE33 ]
                   |             |             |             |
                   v             v             v             v
               Psum_0        Psum_1        Psum_2        Psum_3   (INT32 -> Requant -> INT8)
```

### 4.2 Baseline vs. Optimized Memory Subsystem (Portfolio Key Experiment)

To demonstrate quantitative microarchitectural optimization on Zybo Z7-20, two buffer topologies will be implemented and benchmarked under identical bit-exact workloads:

1. **Baseline — Single Buffer (`single_buf.v`)**:
   * Strict sequential phases: `LOAD_TILE` → `COMPUTE_SYSTOLIC` → `STORE_TILE`.
   * PEs stall completely during every external/scratchpad tile fetch.
2. **Optimized — Ping-Pong Double Buffer (`pingpong_buf.v`)**:
   * Dual-bank SRAM/BRAM (`Bank A`, `Bank B`) controlled by a `Ready/Valid` handshake FSM.
   * **Compute-Communication Overlap**: While the `4×4` Systolic Array computes on `Bank A`, the DMA/loader prefetches the next weight/activation tile into `Bank B`, swapping roles on tile completion.
3. **Measured Comparison Metrics**:
   * Total inference cycles per pitch
   * Memory stall cycles and stall percentage
   * Effective PE array utilization (%)
   * Vivado post-implementation area & timing: `LUT`, `FF`, `BRAM`, `DSP48E1`, and $F_{\max}$ (MHz)

### 4.3 Zybo Z7-20 SoC Integration (`axi_wrapper.v`)

```text
+-------------------------------------------------------------------+
|                     Zynq-7020 (Zybo Z7-20)                        |
|                                                                   |
|  +----------------------+       AXI4-Lite (Control / Status)      |
|  |  PS: ARM Cortex-A9   |------------------------------------+    |
|  |  + DDR3 Memory       |                                    |    |
|  +----------------------+                                    v    |
|             |                                          +----------+
|             v (HP0 Port)                               |PitchFormer|
|  +----------------------+   AXI4-Stream (S2MM / MM2S)  |   NPU    |
|  |      AXI-DMA IP      |<============================>|   IP     |
|  +----------------------+                              +----------+
+-------------------------------------------------------------------+
```

* **AXI4-Lite Slave**: Memory-mapped control (`START`, `SOFT_RESET`), status (`DONE`, `BUSY`), and hardware performance counters (`TOTAL_CYCLES`, `STALL_CYCLES`, `ACTIVE_CYCLES`) plus output logit readback.
* **AXI4-Stream / AXI-DMA**: High-bandwidth streaming of quantized pitch trajectory inputs and weights from DDR3 into NPU scratchpads.

---

## 5. 4-Step Implementation Roadmap

| Step | Scope | Deliverable & Done Criteria |
| :---: | :--- | :--- |
| **Step 1** | **Python Golden Model & Dataset** | Generate physics-based 3D baseball pitch dataset (Fastball/Slider/Curveball + ABS strike zone), train FP32 `PitchFormer`, implement 100% pure-integer Bit-Accurate Golden Model + LUT generators, export weights/activations/test vectors as `.hex` files to `sw/hex/`. |
| **Step 2** | **Core RTL & Single-Buffer Baseline** | Implement `pe.v`, `systolic_array.v`, `requant.v`, `int_softmax.v`, `int_rmsnorm.v`, `single_buf.v`, and top-level FSM. Verify 100% bit-exact match vs. Python across test pitches via `iverilog`/`cocotb` and log baseline cycle counts. |
| **Step 3** | **Ping-Pong Double Buffer Optimization** | Upgrade to `Ready/Valid` Ping-Pong Double Buffer (`pingpong_buf.v`). Generate quantitative Baseline vs. Double Buffer cycle, stall, and PE utilization comparison tables and plots in `docs/`. |
| **Step 4** | **Zybo Z7-20 SoC Deployment** | Wrap NPU with `axi_wrapper.v` (AXI4-Lite + AXI-Stream/DMA), build Vivado Block Design for Zybo Z7-20, implement Vitis IDE ARM C bare-metal driver, and measure ARM CPU vs. PitchFormer NPU speedup on real hardware. |
