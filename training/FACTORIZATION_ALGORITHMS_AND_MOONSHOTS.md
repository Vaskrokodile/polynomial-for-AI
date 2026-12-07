# Polynomial & Near-Linear-Time Factorization Algorithms for AI: Complete Landscape & Moonshots

> **Scope:** A comprehensive mathematical, algorithmic, and systems-engineering blueprint for near-linear-time factorization of **weights**, **activations**, **gradients**, **optimizer states**, and **computational operators**—from production-ready Randomized Numerical Linear Algebra (RandNLA) to high-risk, paradigm-shifting moonshots.

---

## Table of Contents

1. [Executive Overview & The Three Kinds of "Factorization"](#1-executive-overview--the-three-kinds-of-factorization)
   - [Summary Taxonomy Table](#summary-taxonomy-table)
2. [Core Algorithmic Primitives for Near-Linear-Time Factorization](#2-core-algorithmic-primitives-for-near-linear-time-factorization)
   - [2.1 Why Naive Exact SVD / QR / HOSVD Fails on Modern GPUs](#21-why-naive-exact-svd--qr--hosvd-fails-on-modern-gpus)
   - [2.2 Randomized Numerical Linear Algebra (RandNLA)](#22-randomized-numerical-linear-algebra-randnla)
   - [2.3 One-Pass Streaming Sketching & Nyström Approximation](#23-one-pass-streaming-sketching--nyström-approximation)
   - [2.4 GPU-Native SVD-Free Orthogonalization](#24-gpu-native-svd-free-orthogonalization)
   - [2.5 Loss-Aware & Second-Order Weighted Factorization](#25-loss-aware--second-order-weighted-factorization)
3. [Full Algorithm Catalog by Target Tensor](#3-full-algorithm-catalog-by-target-tensor)
   - [A. Weight Tensors (Compression, Quantization, Fast Structured Layers)](#a-weight-tensors-compression-quantization-fast-structured-layers)
   - [B. Activation Tensors (KV-Cache, Long Context, Streaming & Interpretability)](#b-activation-tensors-kv-cache-long-context-streaming--interpretability)
   - [C. Gradient & Optimizer State Tensors (Post-Training, RL, Pre-Training)](#c-gradient--optimizer-state-tensors-post-training-rl-pre-training)
4. [The Complete Moonshot Frontier (10 Paradigm-Shifting Algorithms)](#4-the-complete-moonshot-frontier-10-paradigm-shifting-algorithms)
   - [Moonshot 1: Hyper-Dimensional Lattice-Factorized Weights](#moonshot-1-hyper-dimensional-lattice-factorized-weights-leech-λ24--barneswall--polar-code-weights)
   - [Moonshot 2: Zero-Materialization Implicit-Weight Training on Geometric/Tensor Manifolds](#moonshot-2-zero-materialization-implicit-weight-training-on-geometrictensor-manifolds)
   - [Moonshot 3: Cross-Layer 3D/4D Global Weight-Volume Factorization](#moonshot-3-cross-layer-3d4d-global-weight-volume-factorization)
   - [Moonshot 4: Fisher-Metric Null-Space & Grassmannian Geodesic Post-Training](#moonshot-4-fisher-metric-null-space--grassmannian-geodesic-post-training)
   - [Moonshot 5: AlphaTensor-Style Bilinear Complexity Discovery for Fused Transformer Blocks](#moonshot-5-alphatensor-style-bilinear-complexity-discovery-for-fused-transformer-blocks)
   - [Moonshot 6: Tropical (max, +) & Finite-Field / Boolean-Ring Factorization for Multiplier-Free AI](#moonshot-6-tropical-max---finite-field--boolean-ring-factorization-for-multiplier-free-ai)
   - [Moonshot 7: Quantum-Inspired Dequantized Sublinear Factorization](#moonshot-7-quantum-inspired-dequantized-sublinear-factorization-length-squared-sampling)
   - [Moonshot 8: MDL-Optimal "Factorization as Intelligence"](#moonshot-8-mdl-optimal-factorization-as-intelligence-algorithmic-compression-during-training)
   - [Moonshot 9: Nonlinear Implicit-Coordinate Weight Factorization (SRAM-Evaluated Hyperkernels)](#moonshot-9-nonlinear-implicit-coordinate-weight-factorization-sram-evaluated-hyperkernels)
   - [Moonshot 10: Token-Conditioned Dynamic-Rank & Dynamic-Bitwidth Factorization](#moonshot-10-token-conditioned-dynamic-rank--dynamic-bitwidth-factorization)
5. [GPU Hardware Engineering Playbook](#5-gpu-hardware-engineering-playbook)
6. [Staged Experimental Roadmap (Tier 1 → Tier 2 → Tier 3 Moonshots)](#6-staged-experimental-roadmap-tier-1--tier-2--tier-3-moonshots)

---

## 1. Executive Overview & The Three Kinds of "Factorization"

When discussing **"polynomial-time factorization"** in the context of artificial intelligence, three fundamentally distinct mathematical domains often get conflated:

1. **Integer Factorization ($N = p \cdot q$):**
   - *Complexity status:* Sub-exponential classically (General Number Field Sieve); polynomial-time on fault-tolerant quantum computers (Shor's algorithm).
   - *Direct AI impact:* **Negligible.** Deep learning operates on continuous, noisy, high-dimensional geometry rather than exact multiplicative number theory. By the pigeonhole principle and Kolmogorov complexity, factoring an arbitrary $n$-bit integer into prime powers cannot compress arbitrary weight tensors—the prime factors and exponents still require $\approx n$ bits on average.
   - *The two real bridges to AI:*
     1. **Symbolic/Math Tool Use:** A fast factoring oracle strengthens neuro-symbolic solvers on number-theoretic tasks.
     2. **The Lattice Reduction Spillover (Wild Card):** If a classical polynomial-time integer factoring breakthrough were achieved via fundamentally faster algorithms for **high-dimensional Euclidean lattices**—specifically the Shortest Vector Problem (**SVP**) or Closest Vector Problem (**CVP**)—those exact lattice decoders would immediately revolutionize **ultra-low-bit vector quantization** (1–2 bits/weight), which reduces directly to solving CVP on dense sphere-packing lattices.

2. **Polynomial Factorization ($f(x) = g(x)h(x)$ over $\mathbb{Z}[x]$, $\mathbb{F}_q[x]$, or $\mathbb{R}[x_1,\dots,x_k]$):**
   - *Complexity status:* Already polynomial-time (Berlekamp, Cantor–Zassenhaus, LLL/van Hoeij, Kaltofen). "Better" means near-linear time $O(d \log^{O(1)} d)$ or scalable multivariate factorization.
   - *Direct AI impact:* **Niche infrastructure.** Matters for **zkML / verifiable inference** (Reed–Solomon list decoding in FRI/STARK polynomial commitment schemes), **neuro-symbolic formal verification** (cylindrical algebraic decomposition and polynomial invariants), and **State-Space Models (SSMs)** (where rational transfer functions and Number Theoretic / Fast Fourier Transforms dominate, though fast polynomial *multiplication* matters more than factoring).

3. **Matrix, Tensor, Structured, and Lattice Factorization (The High-Leverage AI Frontier):**
   - *Complexity status:* Exact decompositions (SVD, HOSVD, CP, exact CVP) are cubic or NP-hard. Dropping them to **polynomial and specifically near-linear time**—$O(mn)$, $O(mn \log n)$, or $O(\mathrm{nnz}(A) + (m+n)r^2)$—is where breakthroughs directly produce:
     - **Extreme model compression & ultra-low-bit quantization** (2-bit to sub-2-bit with minimal perplexity loss),
     - **Dramatically faster pre-training and RL post-training** (slashing optimizer VRAM and HBM traffic),
     - **Long-context KV-cache scaling** ($O(dr)$ per token instead of $O(d^2)$),
     - **Mechanistic interpretability, continual learning, and sharper generalization.**

### Summary Taxonomy Table

| Algorithm Family | Target Tensor | Asymptotic Complexity | Memory Profile | Primary AI Benefit | Maturity / Risk Tier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SRHT / CountSketch RandSVD** | Weights, Gradients | $O(mn \log n)$ or $O(\mathrm{nnz}(A))$ | $O((m+n)r)$ | Fast low-rank compression & subspace init | **Tier 1 (Production)** |
| **One-Pass Tropp Sketch / Nyström** | Activations, KV-Cache | $O(mnr)$ single pass | $O((m+n)r)$ | Streaming KV compression, no matrix re-read | **Tier 1 (Production)** |
| **Cholesky-QR2 / Newton–Schulz** | Gradients, Momentum | $O(mr^2)$ / $O(mn \min(m,n))$ Tensor Core GEMMs | $O(mr)$ / $O(mn)$ | SVD-free orthogonalization (Muon, GaLore) | **Tier 1 (Production)** |
| **Hadamard + Whitened LR + $E_8$ Lattice** | Weights | $O(mn \log n)$ | $O(mn \cdot b/8)$ ($b \approx 2$) | SOTA 2-bit quantization (QuIP#/QTIP) | **Tier 1 (Production)** |
| **Monarch / Butterfly Projection** | Weights | $O(d^{3/2})$ / $O(d \log d)$ | $O(d^{3/2})$ / $O(d \log d)$ | Full-rank fast layers without dense $d^2$ | **Tier 2 (Research)** |
| **TT-Cross / MaxVol Fiber Sampling** | 3D/4D+ Tensors | $O(N_{\text{modes}} d r^2)$ (sublinear) | $O(N_{\text{modes}} d r^2)$ | Compressing massive embeddings & 4D blocks | **Tier 2 (Research)** |
| **Fused Backward Projection (GaLore+)** | Gradients | $O(mnr)$ fused | $O(mr + nr)$ (no $mn$ HBM) | Massive VRAM drop in post-training / RL | **Tier 2 (Research)** |
| **Frequent Directions / GROUSE** | Streaming Activations | $O(dr)$ per token | $O(dr)$ | Worst-case deterministic KV subspace tracking | **Tier 2 (Research)** |
| **Leech $\Lambda_{24}$ / Polar-Code Weights** | Weights | $O(mn)$–$O(mn \log n)$ | $1.0\text{–}1.5$ bits/weight | Near-Shannon-limit quantization | **Tier 3 (Moonshot)** |
| **Zero-Mat Implicit Tensor Manifolds** | Weights & Updates | $O(d \log d)$–$O(d r^2)$ | Never stores dense $W$ | Train trillion-param-effective nets in small VRAM | **Tier 3 (Moonshot)** |
| **Cross-Layer 3D/4D Volume Factorization** | Multi-layer Stack | $O(L d r^2)$ | Shared cross-layer cores | Eliminates depthwise parameter redundancy | **Tier 3 (Moonshot)** |
| **Fisher Null-Space Grassmannian RL** | Post-training Updates | $O(mnr)$ | $O((m+n)r)$ | Catastrophic-forgetting-free RL/post-training | **Tier 3 (Moonshot)** |
| **AlphaTensor Bilinear Block Discovery** | Transformer Operators | Sub-cubic / fewer tiles | Reduced accumulator/SRAM | Faster fundamental matmul/attention kernels | **Tier 3 (Moonshot)** |
| **Tropical / $\mathbb{F}_2$ / Ternary Factorization** | Weights & Activations | $O(mn)$ bit/add ops | 1–1.58 bits/weight | Multiplier-free silicon & ultra-low-energy AI | **Tier 3 (Moonshot)** |
| **Tang Length-Squared Sampling** | Attention / Linear Ops | $O(\mathrm{poly}(r, \log d))$ | Sublinear samples | Sublinear approximate attention/regression | **Tier 3 (Moonshot)** |
| **MDL-Optimal Factorization During Training** | Weights + Topology | $O(mn \log n)$ | Sparse/low-MDL circuits | Grokking, modularity, OOD generalization | **Tier 3 (Moonshot)** |
| **SRAM Hyperkernel Coordinate Factoring** | Weights | $O(mn)$ compute, $O((m+n)r)$ HBM | Tiny factor tables | Converts memory-bound GEMV into compute-bound | **Tier 3 (Moonshot)** |
| **Token-Dynamic Rank & Bitwidth Routing** | Weights & Activations | $O(d r(x))$ adaptive | Variable per token | 5–10x inference speedup on easy tokens | **Tier 3 (Moonshot)** |

---

## 2. Core Algorithmic Primitives for Near-Linear-Time Factorization

### 2.1 Why Naive Exact SVD / QR / HOSVD Fails on Modern GPUs

For a matrix $W \in \mathbb{R}^{m \times n}$ (assuming $m \ge n$):
- **Exact SVD / QR:** Costs $O(mn^2)$ FLOPs. For $d = 8192$ in an LLM MLP ($8192 \times 28672$), one exact SVD takes ~1000x longer than a forward GEMM.
- **The `cuSOLVER` / CPU-Sync Bottleneck:** Traditional bidiagonalization and Householder QR involve sequential column-by-column panel factorizations with low arithmetic intensity. They cannot saturate FP16/BF16/FP8 Tensor Cores and frequently trigger host-device synchronization stalls.
- **The HBM Bandwidth Wall:** On modern GPUs (e.g., H100/B200), memory bandwidth (~3–8 TB/s) grows far slower than Tensor Core FLOPs (~1000–4500 TFLOPs). Any factorization algorithm that makes multiple un-fused passes over an $m \times n$ matrix in HBM will lose on wall-clock time even if its asymptotic FLOP count is lower.

To achieve **true near-linear wall-clock time**, algorithms must hit both:
1. **Asymptotic bound:** $O(mn)$, $O(mn \log n)$, or $O(\mathrm{nnz}(A) + (m+n)r^2)$.
2. **Hardware bound:** Minimal HBM round-trips, pure Tensor Core GEMMs or register-level butterflies, zero `cuSOLVER` calls inside inner training loops.

---

### 2.2 Randomized Numerical Linear Algebra (RandNLA)

Given $A \in \mathbb{R}^{m \times n}$ and target rank $r$, choose oversampling $p \in [8, 16]$ and sketch dimension $k = r + p$.

#### 1. Halko–Martinsson–Tropp (HMT) Randomized SVD
1. Draw test matrix $\Omega \in \mathbb{R}^{n \times k}$.
2. Form sample matrix $Y = A \Omega \in \mathbb{R}^{m \times k}$.
3. Run $q \in \{0, 1, 2\}$ **power (subspace) iterations** with re-orthogonalization to prevent floating-point collapse of small singular values:
   $$Q \leftarrow \mathrm{orth}(Y), \quad Z \leftarrow \mathrm{orth}(A^\top Q), \quad Y \leftarrow A Z$$
4. Orthonormalize $Q \leftarrow \mathrm{orth}(Y)$ ($m \times k$).
5. Project onto small matrix $B = Q^\top A \in \mathbb{R}^{k \times n}$ and take tiny SVD $B = \tilde{U} \Sigma V^\top$ in $O(n k^2)$ time.
6. Recover $U = Q \tilde{U}_{:, :r}$.

#### 2. Subsampled Randomized Hadamard Transform (SRHT) — $O(mn \log n)$
Instead of a dense Gaussian $\Omega$ (which costs $O(mnk)$), construct:
$$\Omega = \sqrt{\frac{n}{k}} \, D H R$$
where:
- $D \in \{\pm 1\}^{n \times n}$ is a random Rademacher diagonal sign flip,
- $H \in \mathbb{R}^{n \times n}$ is the normalized Walsh–Hadamard matrix (applied via Fast Walsh–Hadamard Transform in $O(n \log n)$ per row with zero matrix allocation),
- $R \in \mathbb{R}^{n \times k}$ is a uniform random column subsampling operator.

**Complexity:** Computing $Y = A \Omega$ drops from $O(mnk)$ to **$O(mn \log n)$** (or $O(mn \log k)$ using subsampled butterfly trees).

#### 3. CountSketch / OSNAP (Sparse Johnson–Lindenstrauss) — $O(\mathrm{nnz}(A))$
- **CountSketch:** Each column $j \in \{1,\dots,n\}$ is hashed to a single bucket $h(j) \in \{1,\dots,k\}$ with random sign $s(j) \in \{\pm 1\}$.
  - Computing $Y = A \Omega$ requires **exactly one pass** over the nonzero entries of $A$: $O(\mathrm{nnz}(A))$ additions/subtractions, zero multiplications.
  - Variance is slightly higher than SRHT; standard practice uses **OSNAP** ($s \approx 2\text{–}4$ nonzeros per column) or follows CountSketch with a tiny Gaussian/SRHT mix.

---

### 2.3 One-Pass Streaming Sketching & Nyström Approximation

When $A$ cannot be stored or read twice (e.g., streaming token activations, dynamic KV caches, or massive activation calibration batches):

#### Two-Sided Sketch (Tropp et al., 2017)
Maintain three independent small sketches updated linearly as $A = \sum_t \Delta_t$ arrives:
$$Y = A \Omega \in \mathbb{R}^{m \times k}, \qquad W = \Psi A \in \mathbb{R}^{\ell \times n}, \qquad Z = \Psi A \Phi \in \mathbb{R}^{\ell \times \ell}$$
(with $\ell \approx 2k$ for stability). Reconstruction touches **only** $(Y, W, Z)$:
1. $Q = \mathrm{orth}(Y)$
2. Solve least-squares $X = (\Psi Q)^\dagger W$
3. Return rank-$r$ approximation $\hat{A} = Q [X]_r$ (or symmetric Nyström $\hat{A} = (A\Omega)(\Omega^\top A \Omega)^\dagger (A\Omega)^\top$ when $A \succeq 0$).

- **Complexity:** Strictly **one pass** over $A$, $O(\mathrm{nnz}(A))$ with sparse sketches, $O((m+n)k)$ state memory.

---

### 2.4 GPU-Native SVD-Free Orthogonalization

To eliminate `cuSOLVER` bottlenecks completely inside randomized SVD and optimizers:

#### 1. Cholesky-QR2 (for tall-skinny $Y \in \mathbb{R}^{m \times k}$, $m \gg k$)
Naive Cholesky-QR ($G = Y^\top Y$, $R = \mathrm{chol}(G)$, $Q = Y R^{-1}$) fails when condition number $\kappa(Y) > 10^8$ in FP32 (or $\sim 10^3$ in BF16). Running it **twice** restores machine-precision orthogonality:
1. $Q_1 = Y \, \mathrm{chol}(Y^\top Y + \epsilon I)^{-1}$
2. $Q_2 = Q_1 \, \mathrm{chol}(Q_1^\top Q_1)^{-1}$
- **Hardware win:** 99% of FLOPs sit in two tall-skinny `SYRK`/`GEMM` calls ($Y^\top Y$) and two `TRSM` calls on a tiny $k \times k$ matrix. Runs at near-peak Tensor Core utilization.

#### 2. Newton–Schulz / Polar Express Iterations (for Polar Factor $U V^\top$)
Given $G = U \Sigma V^\top$, the nearest orthogonal/semi-orthogonal matrix is the polar factor $\mathrm{polar}(G) = U V^\top$. Instead of SVD, normalize $X_0 = G / \|G\|_F$ and iterate odd-degree matrix polynomials:
$$X_{t+1} = a_t X_t + b_t (X_t X_t^\top) X_t + c_t (X_t X_t^\top)^2 X_t$$
- With tuned coefficients (as used in the **Muon** optimizer, or minimax Chebyshev-like schedules such as **Polar Express**), **5–6 iterations** in pure **BF16 Tensor Core GEMMs** drive singular values onto $[0.7, 1.3]$ (or $[1-\epsilon, 1+\epsilon]$) without a single division, square root, or SVD call.

---

### 2.5 Loss-Aware & Second-Order Weighted Factorization

Minimizing unweighted Frobenius norm $\|W - \hat{W}\|_F$ degrades LLM accuracy catastrophically because outlier input channels carry disproportionate activation variance.

#### Output-Distortion Objective
Given calibration/streaming activations $X \in \mathbb{R}^{n \times B}$ for linear layer $Y = W X$:
$$\min_{\operatorname{rank}(\hat{W}) \le r} \| (W - \hat{W}) X \|_F^2 = \min_{\operatorname{rank}(\hat{W}) \le r} \operatorname{tr}\!\big((W - \hat{W}) H (W - \hat{W})^\top\big), \quad H = X X^\top$$

**Exact Whitening Reduction (ASVD / SVD-LLM / GPTQ-style):**
1. Factor empirical covariance $H + \lambda I = S S^\top$ (exact Cholesky of $n \times n$ matrix, or fast $O(n)$ diagonal RMS $S = \operatorname{diag}(\sqrt{\mathbb{E}[x_j^2]})$, or block-diagonal/K-FAC).
2. Whiten weights: $\tilde{W} = W S$.
3. Apply any **near-linear-time factorization** to $\tilde{W} \approx \tilde{U} \tilde{V}^\top$ (or quantized/structured form).
4. Unwhiten: $\hat{W} = \tilde{U} (\tilde{V}^\top S^{-1})$.

For full end-to-end loss sensitivity $\mathcal{L}(W) - \mathcal{L}(\hat{W}) \approx \frac{1}{2} \operatorname{vec}(\Delta W)^\top F \operatorname{vec}(\Delta W)$, replace $X X^\top$ with the **K-FAC Fisher approximation** $F \approx \mathbb{E}[dY dY^\top] \otimes \mathbb{E}[X X^\top]$, yielding **two-sided whitening** $\tilde{W} = S_L^\top W S_R$ in $O(mn)$ time once the $m \times m$ and $n \times n$ factors are computed.

---

## 3. Full Algorithm Catalog by Target Tensor

### A. Weight Tensors (Compression, Quantization, Fast Structured Layers)

#### A1. Incoherent Rotation + Whitened Low-Rank + Lattice Quantization (QuIP# / QTIP / SVDQuant Lineage)
*Target:* 1.5 to 4 bits/weight with near-FP16 perplexity.
1. **Incoherence Processing ($O(mn \log n)$):** Apply randomized orthogonal Hadamard transforms $W' = H_L D_L W D_R H_R^\top$ (where $D_L, D_R \in \{\pm 1\}$) via Fast Walsh–Hadamard Transform. By concentration of measure, worst-case entry magnitude drops from $O(1)$ to $O(\sqrt{\log(mn)/(mn)})$, turning heavy-tailed outlier weights into near-i.i.d. Gaussians.
2. **Coherent Low-Rank Extraction ($O(mnr)$):** Run activation-whitened 1-pass RandSVD on $W'$ to peel off a tiny FP16/BF16 low-rank branch $L_1 L_2$ ($r \approx 16\text{–}64$) that captures residual directional structure.
3. **Lattice Vector Quantization ($O(mn)$):** Partition residual $R = W' - L_1 L_2$ into $d_L$-dimensional blocks (e.g., $d_L = 8$ for $E_8$ lattice, or trellis-coded bitstreams) and solve CVP per block against the lattice codebook (e.g., $E_8$ nearest-point algorithm runs in ~20 scalar ops per 8 weights).
4. **Alternating Residual Refinement (LoftQ / SVDQuant):** Repeat 2–4 iterations:
   $$L_1, L_2 \leftarrow \operatorname{RandSVD}_r(W' - Q(R)), \qquad R_{\text{new}} = W' - L_1 L_2$$
   jointly minimizing total quantization + truncation distortion.

#### A2. Structured Full-Rank Matrix Factorizations
When low-rank $U V^\top$ destroys high-frequency capacity (e.g., MLPs, embeddings, spatial mixers), factor dense $d \times d$ matrices into sparse structured products that retain **full rank** in near-linear time:
- **Monarch Matrices ($O(d^{3/2})$):**
  $$M = P \, B_1 \, P^\top \, B_2$$
  where $B_1, B_2$ are block-diagonal matrices with $\sqrt{d}$ blocks of size $\sqrt{d} \times \sqrt{d}$, and $P$ is a fixed transpose permutation.
  - **Key algorithmic property:** Reshaping a dense matrix $W \in \mathbb{R}^{d \times d}$ into $(\sqrt{d}, \sqrt{d}, \sqrt{d}, \sqrt{d})$ reduces **exact optimal Frobenius projection** onto the Monarch manifold to $\sqrt{d}$ independent rank-1 SVDs of tiny $\sqrt{d} \times \sqrt{d}$ slices—costing only $O(d^2)$ once (or $O(d^{3/2})$ if approximated via RandSVD) and **$O(d^{3/2})$** per forward/backward pass on Tensor Cores.
- **Butterfly / Kaleidoscope Matrices ($O(d \log d)$):**
  $W = \prod_{\ell=1}^{\log_2 d} B_\ell$ where each $B_\ell$ has $2 \times 2$ block-diagonal butterfly butterflies at stride $2^\ell$. Achieves $O(d \log d)$ inference/training; exact projection of a dense matrix via hierarchical dyadic low-rank decomposition (butterfly factorization) runs in $O(d^2 \log d)$ or $O(d^{3/2})$ with randomized sketching.
- **Sum-of-Kronecker ($W \approx \sum_{k=1}^r A_k \otimes B_k$):**
  Reshaping $W \in \mathbb{R}^{m_1 m_2 \times n_1 n_2}$ into $\mathcal{R}(W) \in \mathbb{R}^{(m_1 n_1) \times (m_2 n_2)}$ turns optimal Kronecker factorization into a single **rank-$r$ RandSVD** of $\mathcal{R}(W)$ (Van Loan–Pitsianis rearrangement).

#### A3. Higher-Order Tensor Networks (Embeddings, MoE Experts, Conv Kernels)
Reshape an $N$-dimensional weight tensor (or a reshaped $d \times d$ matrix of shape $d_1 \times \dots \times d_K$):
- **Tensor-Train (TT / Matrix Product Operator - MPO):**
  $$W(i_1,\dots,i_K; j_1,\dots,j_K) = G_1[i_1, j_1] \, G_2[i_2, j_2] \cdots G_K[i_K, j_K]$$
  where $G_k \in \mathbb{R}^{r_{k-1} \times d_k \times d_k' \times r_k}$. Parameter count drops from $\prod d_k^2$ to $O(K d^2 r^2)$—logarithmic in total dimension if $d_k$ is fixed.
- **TT-Cross / MaxVol Approximation (Sublinear Factorization):**
  Instead of computing $K$ full-tensor SVDs (which requires reading all $d^K$ entries), **TT-Cross** samples only $O(K d r^2)$ fibers using the **MaxVol** (maximum-volume submatrix) heuristic, building a near-optimal TT decomposition in time **strictly sublinear** in the dense tensor size.
- **Tucker / Randomized HOSVD:**
  Factor $\mathcal{W} \approx \mathcal{G} \times_1 U_1 \times_2 U_2 \dots \times_K U_K$ by running randomized SVD along each mode unfolding $W_{(k)}$ independently in parallel.

#### A4. Low-Rank + Sparse + Quantized ($W \approx Q + L_1 L_2 + S$)
- Combines **Robust PCA** (peeling off top $0.1\%\text{–}1\%$ catastrophic outlier entries into sparse CSR/CSC mask $S$) with **RandSVD** ($L_1 L_2$) and **low-bit bulk quantization** ($Q$) via 3–5 alternating hard-thresholding + randomized SVD passes in $O(mnr)$ total time.

---

### B. Activation Tensors (KV-Cache, Long Context, Streaming & Interpretability)

Activation matrices $A \in \mathbb{R}^{T \times d}$ grow linearly with sequence length $T$ and cannot be stored un-compressed at million-token contexts.

#### B1. One-Pass Streaming Sketches
- Maintain compressed sketches of $K$ and $V$ tokens as they stream in (`CountSketch` or `SRHT` along sequence or head dimension), achieving sublinear KV cache memory with bounded attention inner-product error via Johnson–Lindenstrauss guarantees.

#### B2. Frequent Directions (Deterministic Worst-Case Subspace Tracking)
A streaming analog of SVD requiring **$O(T d r)$ total time ($O(dr)$ amortized per token)** and **$O(dr)$ memory**:
1. Maintain sketch $B \in \mathbb{R}^{2r \times d}$ (zero-padded initially).
2. Insert new activation row $a_t$ into an empty row of $B$.
3. Whenever $B$ becomes full ($2r$ rows):
   - Compute SVD of tiny $2r \times d$ matrix $B = U \Sigma V^\top$ (or randomized/Cholesky-QR eigendecomposition of $B B^\top \in \mathbb{R}^{2r \times 2r}$ in $O(r^2 d)$!).
   - Shrink squared singular values: $\tilde{\sigma}_i^2 = \max(\sigma_i^2 - \sigma_r^2, 0)$.
   - Set $B \leftarrow \tilde{\Sigma} V^\top$ (top $r$ rows remain nonzero; bottom $r$ rows are zeroed).
- **Guarantee:** $\lVert A^\top A - B^\top B \rVert_2 \le \frac{1}{r} \lVert A - A_r \rVert_F^2$—strictly deterministic, zero random failure probability.

#### B3. Online Oja's Rule & GROUSE (Grassmannian Rank-1 Subspace Tracking)
- Updates an orthonormal basis $U_t \in \mathbb{R}^{d \times r}$ on the Grassmann manifold $\mathrm{Gr}(r, d)$ in **$O(dr)$ FLOPs per token** via geodesic rank-1 steps—handling non-stationary distributions across long contexts or multi-turn episodes without matrix re-reads.

#### B4. Learned Amortized Bottlenecks (Multi-Head Latent Attention / MLA)
- Replaces runtime KV factorization with a trained projection $c_t^{\text{KV}} = W^{\text{DKV}} h_t \in \mathbb{R}^{d_c}$ ($d_c \ll n_h d_h$), caching only $c_t^{\text{KV}}$ and absorbing $W^{\text{UK}}$ into $W_Q$ at inference (for non-RoPE dimensions). Inference cost is a single $O(d d_c)$ GEMM with zero online factorization overhead.

#### B5. Sparse Dictionary Factorization (SAEs, Top-K SAEs, Transcoders, NMF)
- Factorizes superpositioned activations $x \in \mathbb{R}^d$ into an overcomplete sparse code $z \in \mathbb{R}^M$ ($M \gg d$, $\lVert z \rVert_0 = k \ll d$):
  $$x \approx D z, \qquad z = \operatorname{TopK}(W_{\text{enc}}(x - b_{\text{dec}}))$$
- **AI impact:** Decomposes entangled neural representations into interpretable monosemantic features for steering, safety auditing, hallucination detection, and targeted knowledge editing.

---

### C. Gradient & Optimizer State Tensors (Post-Training, RL, Pre-Training)

In AdamW, storing model weights + gradients + first/second moments ($m, v$) consumes $16\text{–}20\times$ the weight footprint. Factoring gradients & optimizer states cuts VRAM and inter-GPU AllReduce bandwidth dramatically.

#### C1. Warm-Started Lazy Subspace Tracking (GaLore / Q-GaLore / FLoRA)
Instead of running a fresh SVD every $T = 100\text{–}200$ steps:
1. Initialize $P_0 \in \mathbb{R}^{m \times r}$ via 1-pass RandSVD.
2. At update interval $t \equiv 0 \pmod T$, warm-start **1–2 power iterations** from $P_{t-T}$:
   $$Y = G_t (G_t^\top P_{t-T}), \qquad P_t = \text{Cholesky-QR2}(Y)$$
   Because gradient eigenspaces rotate slowly along smooth loss valleys, warm-started 1-step power iteration achieves nearly identical subspace alignment to exact SVD at **$O(mnr)$ pure GEMM cost**.
3. Project gradient $R_t = P_t^\top G_t \in \mathbb{R}^{r \times n}$, run AdamW strictly on $(R_t, m_t, v_t)$ of size $r \times n$, and lift update $\Delta W_t = \eta P_t \tilde{R}_t$.

#### C2. Zero-Materialization Fused Backward Projection
Standard autograd for $Y = X W^\top$ computes $G = dY^\top X \in \mathbb{R}^{m \times n}$ in HBM, *then* projects $R = P^\top G$.
- **Near-linear HBM breakthrough:** Rearrange associativity inside a custom autograd/Triton backward kernel:
  $$R = P^\top (dY^\top X) = (dY \, P)^\top X$$
- Notice $dY \, P$ has shape $(B \cdot T) \times r$! **The $m \times n$ gradient matrix $G$ is never materialized in HBM at all.** Both memory and HBM bandwidth drop by $n/r$ (often $8\times\text{–}32\times$).

#### C3. Spectral & Kronecker-Preconditioned Optimizers (Muon, Shampoo, SOAP)
- **Muon (Momentum Orthogonalized by Newton–Schulz):** Computes the polar factor $UV^\top$ of the 2D momentum matrix $M_t$ using 5 Newton–Schulz iterations in BF16. Geometrically performs steepest descent in the **spectral norm** rather than Frobenius/Euclidean norm, equalizing learning rates across all singular directions and accelerating training/post-training by ~1.3–2x in tokens-to-loss.
- **Shampoo / SOAP:** Maintains left and right Kronecker preconditioners $L_t = \sum G_\tau G_\tau^\top \in \mathbb{R}^{m \times m}$ and $R_t = \sum G_\tau^\top G_\tau \in \mathbb{R}^{n \times n}$, updating in their factored eigenbasis ($Q_L^\top G Q_R$) with Adam (SOAP) without ever forming the $mn \times mn$ Hessian.

#### C4. Sketched / Quantized Gradients + Error Feedback (EF21 / SketchySGD)
When compressing gradients aggressively via CountSketch or low-bit quantization $\mathcal{C}(G_t)$ for distributed AllReduce or low-VRAM updates:
$$e_{t+1} = G_t - \mathcal{C}(G_t + e_t)$$
Feeding the dropped residual $e_t$ back into the next step guarantees unbiased long-horizon convergence even when $\mathcal{C}(\cdot)$ drops 95%+ of gradient energy per step.

---

## 4. The Complete Moonshot Frontier (10 Paradigm-Shifting Algorithms)

These are high-risk, high-reward research directions where a genuine algorithmic breakthrough could rewrite AI scaling laws, bit-efficiency, or generalization.

---

### Moonshot 1: Hyper-Dimensional Lattice-Factorized Weights (Leech $\Lambda_{24}$ / Barnes–Wall / Polar-Code Weights)
- **Core Idea:** Current SOTA lattice quantization uses 8-dimensional $E_8$ or small trellis codes (~2 bits/weight). Information theory (Shannon's rate-distortion theorem for Gaussian sources) says optimal vector quantization approaches the theoretical floor $R(D) = \frac{1}{2}\log_2(\sigma^2 / D)$ only as block dimension $d_L \to \infty$.
- **The Algorithm:** Partition incoherent (Hadamard-rotated) weights into 24D (**Leech lattice $\Lambda_{24}$**), 32D/64D (**Barnes–Wall lattices $BW_{32}, BW_{64}$**), or **Polar-Code / LDPC lattice ensembles** ($d_L = 128\text{–}1024$). Replace NP-hard exact CVP with **Successive Cancellation List (SCL) decoding**, belief propagation, or a tiny GPU-register **neural/learned sphere decoder** running in $O(d_L \log d_L)$ per block.
- **Why It's Hard:** High-dimensional CVP decoding inside a GPU GEMM inner loop must unpack weights directly in SRAM/registers at >3 TB/s without lookup-table bank conflicts.
- **Payoff:** **1.0 to 1.3 bits per weight** with FP16-equivalent intelligence—fitting a frontier 400B-parameter model comfortably into ~60 GB of consumer memory.

---

### Moonshot 2: Zero-Materialization Implicit-Weight Training on Geometric/Tensor Manifolds
- **Core Idea:** Why train dense $d \times d$ matrices only to compress them afterward? Keep the entire model **born and trained natively** on a compact manifold $\mathcal{M}$ (e.g., **MERA**, **Tree Tensor Networks**, **Butterfly-Monarch hybrids**, or **Cayley-parameterized orthogonal sheaves**) where dense $W$ *never exists* in memory at any point in pre-training, post-training, or inference.
- **The Algorithm:** Parameterize each layer as a low-dimensional structured network $W(\theta)$ with $O(d \log d)$ or $O(dr)$ parameters, and optimize directly via **Riemannian / Woodbury–Cayley retractions** and natural gradient / Gauss–Newton steps computed directly on the manifold tangent space without materializing ambient $d^2$ tensors.
- **Why It's Hard:** Low-parameter manifolds often suffer from barren plateaus, poor conditioning, and saddle traps during early optimization compared to overparameterized dense matrices.
- **Payoff:** Scaling effective expressivity to $d = 65536+$ per layer with $10\times\text{–}50\times$ lower parameter and optimizer memory from step zero.

---

### Moonshot 3: Cross-Layer 3D/4D Global Weight-Volume Factorization
- **Core Idea:** Almost all compression and LoRA/GaLore methods factorize **each matrix independently** ($W_\ell \approx U_\ell V_\ell^\top$). Yet transformers exhibit massive **cross-layer, cross-head, and cross-expert redundancy** across depth $L$.
- **The Algorithm:** Stack all $L$ layers of $W_Q, W_K, W_V, W_O$ or FFN matrices into a 4D tensor $\mathcal{W} \in \mathbb{R}^{L \times H \times d \times d}$ and decompose jointly via **Coupled Tensor-Train / Shared-Dictionary Tucker**:
  $$\mathcal{W}_{\ell, h} \approx \sum_{k=1}^{R} c_{\ell, h, k} \, (A_k B_k^\top) \quad \text{or} \quad \mathcal{W} = \mathcal{G} \times_1 U_{\text{layer}} \times_2 U_{\text{head}} \times_3 U_{\text{in}} \times_4 U_{\text{out}}$$
  computed in near-linear time via randomized multi-mode sketching or TT-Cross.
- **Why It's Hard:** Activation whitening varies per layer ($X_\ell X_\ell^\top$), making coupled weighted objectives non-separable across depth; requires alternating block-coordinate projections with cross-layer K-FAC/Fisher weights.
- **Payoff:** Discovers reusable "universal algorithmic circuits" shared across layers, unlocking $2\times\text{–}4\times$ tighter compression than per-layer factorization and enabling instantaneous layer-count/depth elasticity.

---

### Moonshot 4: Fisher-Metric Null-Space & Grassmannian Geodesic Post-Training
- **Core Idea:** RL and SFT post-training frequently cause **catastrophic forgetting**, alignment tax, or mode collapse because unconstrained updates overwrite high-curvature directions encoding pre-trained world knowledge.
- **The Algorithm:** Maintain a sketched **low-rank top-$k$ Fisher / activation eigenspace** $U_{\text{core}} \in \mathbb{R}^{d \times k}$ representing critical pre-trained capabilities (updated via one-pass Frequent Directions / warm-started RandSVD). Project every post-training/RL gradient strictly into the **Fisher-orthogonal complement** $(I - U_{\text{core}} U_{\text{core}}^\top)$—or evolve a low-rank adapter along exact **Grassmannian geodesics** constrained to stay orthogonal to $U_{\text{core}}$.
- **Why It's Hard:** True task interference is nonlinear across layers (activating downstream layers even when layer-$\ell$'s output looks orthogonal locally); requires fast cross-layer Jacobian-vector sketch propagation.
- **Payoff:** **Zero-forgetting continual RL & domain specialization**—adding new reasoning, coding, or tool-use skills without degrading base intelligence or safety alignment.

---

### Moonshot 5: AlphaTensor-Style Bilinear Complexity Discovery for Fused Transformer Blocks
- **Core Idea:** Matrix factorization usually factors *weights*. Instead, factor **the computation tensor itself**. Standard $C = A B$ is a 3-tensor $T_{n,m,p}$ whose rank equals the minimum number of multiplications (e.g., Strassen found rank 7 for $2\times 2$ instead of 8; AlphaTensor found rank 47 for $4\times 4$ over $\mathbb{F}_2$ and 76 over $\mathbb{Z}$).
- **The Algorithm:** Formulate the bilinear/multilinear tensor representing **fused multi-head attention** ($\operatorname{Softmax}(Q K^\top) V$ linearized or tile-approximated) or **SwiGLU + Quantized Dequant-GEMM** for exact GPU Tensor Core tile shapes ($16\times 16\times 16$ FP8/BF16), and use RL/GFlowNets/SAT-assisted local search to discover **hardware-optimal low-rank bilinear decompositions** that minimize *total Tensor Core instructions + SRAM spills*, not just scalar multiplications.
- **Why It's Hard:** Asymptotic sub-cubic algorithms often blow up numerical stability (large coefficients in FP8/BF16) and register pressure.
- **Payoff:** A permanent algorithmic speedup across **all** models sharing that block architecture—without changing a single weight value.

---

### Moonshot 6: Tropical $(\max, +)$ & Finite-Field / Boolean-Ring Factorization for Multiplier-Free AI
- **Core Idea:** Floating-point multiplication dominates silicon area and energy (~10–30x more energy than integer addition or bitwise logic). What if neural weights and activations are factored over alternative algebraic structures?
- **Two Variants:**
  1. **Tropical Factorization ($(\mathbb{R} \cup \{-\infty\}, \max, +)$):** Approximate $W \approx U \odot_{\text{trop}} V$ where $(U \odot_{\text{trop}} V)_{ij} = \max_k (U_{ik} + V_{kj})$. Matrix multiplication reduces to **additions and $\max$ comparisons** (piecewise-linear convex geometry matching ReLU networks natively!).
  2. **$\mathbb{F}_2$ / Ternary $\{-1,0,+1\}$ Basis Factorization (BitNet / XOR-Net Extensions):** Factor arbitrary FP16 weight matrices as a weighted sum of binary/ternary rank-1 factors:
     $$W \approx \sum_{k=1}^{r} \alpha_k \, b_k c_k^\top, \qquad b_k \in \{-1,+1\}^m,\; c_k \in \{-1,+1\}^n$$
     solved greedily or via continuous-relaxation + lattice rounding in $O(mnr)$ time.
- **Why It's Hard:** Tropical matrix rank behaves wildly compared to Euclidean rank (NP-hard exact decomposition); discrete basis factorization hits rugged non-convexity.
- **Payoff:** **100% multiplier-free inference** using only integer add/max or XNOR+popcount—delivering $10\times\text{–}50\times$ energy efficiency on edge, neuromorphic, and custom ASIC hardware.

---

### Moonshot 7: Quantum-Inspired Dequantized Sublinear Factorization (Length-Squared Sampling)
- **Core Idea:** Following Ewin Tang's quantum-inspired dequantization framework: if a matrix $A \in \mathbb{R}^{m \times n}$ is stored in a **length-squared sampling tree** (where rows/entries can be sampled in $O(\log mn)$ time proportional to $A_{ij}^2 / \lVert A \rVert_F^2$), then low-rank approximation, matrix multiplication, and ridge regression can run in **$O(\mathrm{poly}(r, \kappa, \epsilon^{-1}, \log(mn)))$** time—**exponentially faster than $O(mn)$**!
- **The Algorithm:** Maintain lightweight dynamic $\ell_2$-norm segment trees (or GPU prefix-sum pyramids) over attention keys/values or huge retrieval embeddings, enabling **sublinear-time approximate attention** and **sublinear ridge/LoRA solves** for ultra-massive context lengths ($T \ge 10^7$) or billion-item memory banks.
- **Why It's Hard:** The polynomial dependence on condition number $\kappa$ and $1/\epsilon^4$ is often huge unless matrices have genuinely fast spectral decay (low stable rank); maintaining dynamic trees on GPUs adds latency for small $T$.
- **Payoff:** First truly **sublinear** $O(\mathrm{polylog}(T))$ attention/memory-bank factorization for lifelong agentic contexts.

---

### Moonshot 8: MDL-Optimal "Factorization as Intelligence" (Algorithmic Compression During Training)
- **Core Idea:** Deep learning generalization—and phenomena like **grokking** (sudden jump from memorization to perfect OOD generalization)—corresponds directly to the network discovering a **low-description-length factorized representation** of the underlying data-generating algorithm.
- **The Algorithm:** Instead of passive L2 weight decay, integrate an explicit differentiable **Minimum Description Length (MDL) / Spectral-Tensor-Rank regularizer** computed in near-linear time via sketched Schatten-$p$ norms ($p \in (0, 1]$) or quantized entropy bounds of factorized cores—actively forcing weights to collapse into minimal reusable sub-circuits *during* training and RL.
- **Why It's Hard:** Excessive rank/MDL penalty early in training kills exploration and traps the optimizer in underfitting fixed points; requires annealing schedules tied to validation gradient variance.
- **Payoff:** Models that **grok reliably at scale**, use far fewer parameters for higher reasoning accuracy, resist spurious memorization, and expose clean modular sub-networks.

---

### Moonshot 9: Nonlinear Implicit-Coordinate Weight Factorization (SRAM-Evaluated Hyperkernels)
- **Core Idea:** Linear factorization $W_{ij} \approx \sum_{k=1}^r u_{ik} v_{jk}$ is limited by linear rank: simple geometric patterns (like identity matrices, band-diagonal shifts, or sinusoidal positional kernels) have rank $d$ linearly, yet have **tiny Kolmogorov complexity**.
- **The Algorithm:** Factor weights via a **tiny nonlinear coordinate map** evaluated on the fly inside GPU shared memory / registers:
  $$W_{ij} = \phi_\theta(u_i, v_j) \quad \text{or} \quad W_{ij} = \sum_{k=1}^r \sigma\!\big(a_k^\top [u_i; v_j] + b_k\big)$$
  where $u_i, v_j \in \mathbb{R}^c$ ($c \approx 4\text{–}16$) are tiny coordinate tables that fit 100% inside L1/SRAM, and $\phi_\theta$ is a 2-layer micro-MLP or polynomial/Fourier kernel evaluated in registers during the GEMM tile load.
- **Why It's Hard:** Must execute $\phi_\theta$ inside a custom CUTLASS/Triton epilogue/prologue fast enough that extra register FLOPs stay hidden behind HBM latency.
- **Payoff:** **Full-rank matrices compressed $20\times\text{–}100\times$ in HBM**—turning memory-bandwidth-bound autoregressive LLM decoding (batch=1–8) into compute-bound speedups.

---

### Moonshot 10: Token-Conditioned Dynamic-Rank & Dynamic-Bitwidth Factorization
- **Core Idea:** Not all tokens require the same representational rank or precision. Predicting `"the"` after `"United States of"` needs rank 4 at 1 bit; solving a subtle algebraic lemma needs full rank at 4–8 bits.
- **The Algorithm:** Decompose every weight matrix hierarchically by singular value & residual hierarchy:
  $$W = \underbrace{Q_1(L_0 R_0)}_{\text{1-bit base, rank } r_0} + \underbrace{Q_2(L_1 R_1)}_{\text{+2-bit refinement, rank } r_1} + \underbrace{\Delta W_{\text{hi}}}_{\text{high-rank / high-bit tail}}$$
  A lightweight per-token entropy/difficulty router $g(x_t) \to (k_t, b_t)$ decides on the fly how many hierarchical factor tiers to materialize and sum for token $t$.
- **Why It's Hard:** Batching heterogeneous per-token ranks/bitwidths across warp lanes causes warp divergence unless grouped via token-sorting / Mixture-of-Depths-style micro-batches.
- **Payoff:** **5–10x faster average inference FLOPs and HBM reads** with zero loss on hard reasoning benchmarks (allocate compute strictly where uncertainty demands it).

---

## 5. GPU Hardware Engineering Playbook

An $O(mn \log n)$ factorization algorithm on paper can easily run **slower** than dense FP16 `cublasGemmEx` if it fights GPU architecture. Follow these four non-negotiable engineering rules:

1. **Minimize HBM Bytes Moved, Not Just FLOPs:**
   - Modern GPUs have $\sim 300\text{–}500\text{ FLOP/byte}$ arithmetic intensity balance points. Any standalone `sketch()`, `hadamard()`, or `quantize()` kernel that reads/writes $W$ from HBM separately wastes the entire gain.
   - **Rule:** Fuse randomized Hadamard transforms, whitening scalings, and low-rank/lattice projections inside **single Triton / CUTLASS fused kernels** so intermediate tiles remain in **SRAM/registers**.

2. **Stay Tensor-Core Native (Zero `cuSOLVER`, Zero Host Sync):**
   - Replace every `torch.linalg.svd`, `qr`, or `eigh` inside training/inference loops with **Cholesky-QR2** or **5-step BF16/FP8 Newton–Schulz**.
   - Keep all factor dimensions ($r$, sketch $k$, block size) padded to **multiples of 16 or 64** (or 128 for FP8/FP4 MMA tiles) so Tensor Cores never fall back to slow SIMT CUDA cores.

3. **Exploit Warm Starts & Temporal Coherence:**
   - Across training steps and adjacent sequence chunks, weight/gradient/activation subspaces evolve smoothly.
   - A **1-step warm-started subspace iteration** initialized from $P_{t-1}$ consistently matches a 5-step cold-started SVD at $1/5$th the cost.

4. **Benchmark End-to-End Task Metrics vs. Wall-Clock & VRAM (Never Synthetic Error Alone):**
   - Always measure **PPL / downstream accuracy** (e.g., GSM8K, HumanEval, MMLU, Pass@1) against **wall-clock ms/token**, **peak allocated VRAM**, and **HBM bytes transferred**—never stop at synthetic Frobenius norm $\lVert W - \hat{W}\rVert_F$, which routinely misleads on outlier channels.
   - Compare directly against strong baselines: dense BF16, **LoRA**, **GaLore**, **Muon**, **AWQ**, and **QuIP#**.

---

## 6. Staged Experimental Roadmap (Tier 1 → Tier 2 → Tier 3 Moonshots)

A pragmatic build sequence to validate ideas fast before investing kernel-engineering months:

### Phase 1: Tier 1 Fast Wins (Days 1–7)
- **Experiment 1A (Fused Warm-Started Gradient Projection):** Implement a custom `autograd.Function` computing $(dY \, P)^\top X$ directly without materializing $dY^\top X$, paired with warm-started 1-step power iteration + Cholesky-QR2 every $T=100$ steps.
  - *Kill/Keep Criterion:* Must cut optimizer + gradient VRAM by $\ge 4\times$ on a 1B–7B model while matching or beating LoRA/GaLore loss per wall-clock hour.
- **Experiment 1B (FWHT + Whitened RandSVD + $E_8$/Block-Codebook Quantization):** Build a calibration-whitened 1-pass RandSVD + alternating refinement loop over Hadamard-rotated weights.
  - *Kill/Keep Criterion:* Beat naive RTN/GPTQ at 2–3 bits/weight on perplexity in $< 5$ minutes calibration on a single GPU.

### Phase 2: Tier 2 Structural Breakthroughs (Weeks 2–4)
- **Experiment 2A (Monarch/Butterfly Reshaped Projection + Hybrid LoRA):** Factor dense MLP layers into Monarch $O(d^{3/2})$ blocks + small sparse/low-rank residual; train with Muon (Newton–Schulz polar updates).
  - *Kill/Keep Criterion:* Achieve parity with dense BF16 at $\le 60\%$ parameter count and strictly faster end-to-end step time via Triton block-diagonal GEMMs.
- **Experiment 2B (One-Pass Frequent Directions KV-Cache):** Replace sliding-window eviction in long-context attention with $O(dr)$ Frequent Directions sketch updates per layer/head.
  - *Kill/Keep Criterion:* Beat H2O / StreamingLLM on Needle-in-a-Haystack / multi-hop retrieval at equal KV byte budget.

### Phase 3: Tier 3 Moonshot Sprints (Months 2+)
- **Sprint 3A (Moonshot 4 — Fisher Null-Space Grassmannian RL):** Track sketched Fisher core $U_{\text{core}}$ from pre-trained/SFT checkpoints and constrain GRPO/PPO updates to the orthogonal complement. Measure base-capability retention vs. RL target gain.
- **Sprint 3B (Moonshot 9 — SRAM Hyperkernel Coordinate Weights):** Prototype a Triton GEMV/GEMM kernel where $W_{ij} = \phi_\theta(u_i, v_j)$ is synthesized inside registers on the fly, benchmarking tokens/sec at batch=1 against dense FP16 and 4-bit AWQ.
- **Sprint 3C (Moonshot 1 — 24D/32D Polar-Lattice Weights):** Test a GPU-friendly 24D Leech or 32D polar-code CVP decoder in Triton against $E_8$ on rate-distortion vs. decoding throughput.
