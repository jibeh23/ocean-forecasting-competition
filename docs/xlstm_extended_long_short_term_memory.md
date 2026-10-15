# xLSTM: Extended Long Short-Term Memory

**Authors:** Maximilian Beck* (1,2,3), Korbinian Pöppel* (1,2,3), Markus Spanring (1), Andreas Auer (1,2), Oleksandra Prudnikova (1), Michael Kopp, Günter Klambauer (1,2,3), Johannes Brandstetter (1,2,3), Sepp Hochreiter (1,2,3)  
*\*Equal contribution*

**Affiliations:**
1. ELLIS Unit, LIT AI Lab, Institute for Machine Learning, JKU Linz, Austria
2. NXAI Lab, Linz, Austria
3. NXAI GmbH, Linz, Austria

**Publication:** [arXiv:2405.04517v2](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2405.04517) [cs.LG] (6 Dec 2024)  
**Official Repository:** [https://github.com/NX-AI/xlstm](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FNX-AI%2Fxlstm)

## Abstract

In the 1990s, the constant error carousel and gating were introduced as the central ideas of the Long Short-Term Memory (LSTM). Since then, LSTMs have stood the test of time and contributed to numerous deep learning success stories, in particular they constituted the first Large Language Models (LLMs). However, the advent of the Transformer technology with parallelizable self-attention at its core marked the dawn of a new era, outpacing LSTMs at scale. We now raise a simple question: How far do we get in language modeling when scaling LSTMs to billions of parameters, leveraging the latest techniques from modern LLMs, but mitigating known limitations of LSTMs? Firstly, we introduce exponential gating with appropriate normalization and stabilization techniques. Secondly, we modify the LSTM memory structure, obtaining: (i) **sLSTM** with a scalar memory, a scalar update, and new memory mixing, (ii) **mLSTM** that is fully parallelizable with a matrix memory and a covariance update rule. Integrating these LSTM extensions into residual block backbones yields xLSTM blocks that are then residually stacked into xLSTM architectures. Exponential gating and modified memory structures boost xLSTM capabilities to perform favorably when compared to state-of-the-art Transformers and State Space Models, both in performance and scaling.

## 1. Introduction & Core Limitations of Standard LSTMs

The original Long Short-Term Memory (LSTM) introduced the constant error carousel and gating to overcome the vanishing gradient problem in recurrent neural networks:

$$c_t = f_t c_{t-1} + i_t z_t, \qquad h_t = o_t \psi(c_t) \tag{1}$$

Here, the constant error carousel is the additive update of the cell state $c_{t-1}$ by cell inputs $z_t$, moderated by sigmoid gates: the input gate $i_t$ and forget gate $f_t$ control the cell state update, while the output gate $o_t$ controls the hidden state $h_t$ after cell state normalization/squashing $\psi$.

Despite its historical success across text generation, reinforcement learning (AlphaStar, OpenAI Five, magnetic tokamak control), and hydrology, the classic LSTM suffers from **three fundamental limitations** that allowed Transformers to overtake it:

1. **Inability to revise storage decisions:** Standard sigmoid gates struggle to overwrite a stored value when a more relevant input arrives later in a sequence (demonstrated on the *Nearest Neighbor Search* task, where standard LSTM suffers high MSE compared to xLSTM and Transformers). **xLSTM solves this via exponential gating.**
2. **Limited storage capacities:** Information must be compressed into scalar cell states $c_t \in \mathbb{R}$, causing degraded perplexity on rare tokens (demonstrated on *Wikitext-103 Rare Token Prediction* across token frequency partitions). **xLSTM solves this via a matrix memory ($C_t \in \mathbb{R}^{d \times d}$) in mLSTM.**
3. **Lack of parallelizability due to memory mixing:** Recurrent hidden-to-hidden connections ($h_{t-1} \to h_t$) enforce sequential time-step processing. **mLSTM solves this by abandoning hidden-to-hidden memory mixing in favor of a parallelizable covariance update rule.**

## 2. Extended Long Short-Term Memory (xLSTM) Formulation

xLSTM introduces two new memory cell variants—**sLSTM** (scalar memory with memory mixing) and **mLSTM** (matrix memory with parallel covariance updates)—and embeds them into pre-LayerNorm residual backbones.

### 2.1 Review of Vanilla LSTM

At time step $t$, the scalar LSTM cell updates are defined as:

$$\begin{aligned}
c_t &= f_t c_{t-1} + i_t z_t && \text{cell state} \quad (2) \\
h_t &= o_t \tilde{h}_t, \qquad \tilde{h}_t = \psi(c_t) && \text{hidden state} \quad (3) \\
z_t &= \varphi(\tilde{z}_t), \qquad \tilde{z}_t = \boldsymbol{w}_z^\top \boldsymbol{x}_t + r_z h_{t-1} + b_z && \text{cell input} \quad (4) \\
i_t &= \sigma(\tilde{i}_t), \qquad \tilde{i}_t = \boldsymbol{w}_i^\top \boldsymbol{x}_t + r_i h_{t-1} + b_i && \text{input gate} \quad (5) \\
f_t &= \sigma(\tilde{f}_t), \qquad \tilde{f}_t = \boldsymbol{w}_f^\top \boldsymbol{x}_t + r_f h_{t-1} + b_f && \text{forget gate} \quad (6) \\
o_t &= \sigma(\tilde{o}_t), \qquad \tilde{o}_t = \boldsymbol{w}_o^\top \boldsymbol{x}_t + r_o h_{t-1} + b_o && \text{output gate} \quad (7)
\end{aligned}$$

In vectorized form ($\boldsymbol{c}_t \in \mathbb{R}^d$, Appendix A.1, Equations 28–33), input weight vectors become matrices $\boldsymbol{W}_z, \boldsymbol{W}_i, \boldsymbol{W}_f, \boldsymbol{W}_o$ and recurrent weights become matrices $\boldsymbol{R}_z, \boldsymbol{R}_i, \boldsymbol{R}_f, \boldsymbol{R}_o \in \mathbb{R}^{d \times d}$.

### 2.2 sLSTM (Scalar LSTM with Exponential Gating & Memory Mixing)

To enable LSTMs to revise storage decisions dynamically, sLSTM introduces exponential activation functions for the input gate (and optionally the forget gate) alongside a **normalizer state** $n_t$ that tracks the weighted sum of gates:

$$\begin{aligned}
c_t &= f_t c_{t-1} + i_t z_t && \text{cell state} \quad (8) \\
n_t &= f_t n_{t-1} + i_t && \text{normalizer state} \quad (9) \\
h_t &= o_t \tilde{h}_t, \qquad \tilde{h}_t = c_t / n_t && \text{hidden state} \quad (10) \\
z_t &= \varphi(\tilde{z}_t), \qquad \tilde{z}_t = \boldsymbol{w}_z^\top \boldsymbol{x}_t + r_z h_{t-1} + b_z && \text{cell input} \quad (11) \\
i_t &= \exp(\tilde{i}_t), \qquad \tilde{i}_t = \boldsymbol{w}_i^\top \boldsymbol{x}_t + r_i h_{t-1} + b_i && \text{input gate} \quad (12) \\
f_t &= \sigma(\tilde{f}_t) \text{ OR } \exp(\tilde{f}_t), \qquad \tilde{f}_t = \boldsymbol{w}_f^\top \boldsymbol{x}_t + r_f h_{t-1} + b_f && \text{forget gate} \quad (13) \\
o_t &= \sigma(\tilde{o}_t), \qquad \tilde{o}_t = \boldsymbol{w}_o^\top \boldsymbol{x}_t + r_o h_{t-1} + b_o && \text{output gate} \quad (14)
\end{aligned}$$

#### Numerical Stabilization of Exponential Gates

Because $\exp(\tilde{i}_t)$ and $\exp(\tilde{f}_t)$ can overflow in floating-point arithmetic, sLSTM introduces an auxiliary **stabilizer state** $m_t$ that cancels out in the ratio $c_t / n_t$ and has zero gradient with respect to the loss:

$$\begin{aligned}
m_t &= \max\left(\log(f_t) + m_{t-1}, \, \log(i_t)\right) && \text{stabilizer state} \quad (15) \\
i'_t &= \exp\left(\log(i_t) - m_t\right) = \exp(\tilde{i}_t - m_t) && \text{stabilized input gate} \quad (16) \\
f'_t &= \exp\left(\log(f_t) + m_{t-1} - m_t\right) && \text{stabilized forget gate} \quad (17)
\end{aligned}$$

Replacing $(i_t, f_t)$ with $(i'_t, f'_t)$ leaves both the forward output $h_t$ and all parameter gradients mathematically identical (proven in Appendix A.2, Equations 52–58). To prevent exploding gradients over long contexts in the backward pass, the recurrent gradient magnitude $\delta_{\boldsymbol{h}_t}^R$ is clipped to $10$.

#### New Memory Mixing Across Cells Within Heads

In vectorized sLSTM (Equations 34–40), the recurrent matrices $\boldsymbol{R}_z, \boldsymbol{R}_i, \boldsymbol{R}_f, \boldsymbol{R}_o$ are structured as **block-diagonal matrices** across $N_h$ heads, reducing recurrent parameters to $d^2 / N_h$. Memory mixing occurs across cells *within* each head, but never *across* distinct heads.

### 2.3 mLSTM (Matrix LSTM with Covariance Update Rule)

To expand storage capacity, mLSTM replaces the scalar cell $c \in \mathbb{R}$ with a matrix memory $\boldsymbol{C}_t \in \mathbb{R}^{d \times d}$. Inspired by Bidirectional Associative Memories (BAMs) and Fast Weight Programmers, storing a key vector $\boldsymbol{k}_t \in \mathbb{R}^d$ and value vector $\boldsymbol{v}_t \in \mathbb{R}^d$ at step $t$ follows the covariance update rule:

$$\boldsymbol{C}_t = \boldsymbol{C}_{t-1} + \boldsymbol{v}_t \boldsymbol{k}_t^\top \tag{18}$$

Integrated into the gated xLSTM framework, the forget gate acts as a scalar decay rate, the input gate acts as a scalar learning rate, and retrieval is performed via matrix-vector multiplication with a query vector $\boldsymbol{q}_t \in \mathbb{R}^d$:

$$\begin{aligned}
\boldsymbol{C}_t &= f_t \boldsymbol{C}_{t-1} + i_t \boldsymbol{v}_t \boldsymbol{k}_t^\top && \text{cell state} \quad (19) \\
\boldsymbol{n}_t &= f_t \boldsymbol{n}_{t-1} + i_t \boldsymbol{k}_t && \text{normalizer state} \quad (20) \\
\boldsymbol{h}_t &= \boldsymbol{o}_t \odot \tilde{\boldsymbol{h}}_t, \qquad \tilde{\boldsymbol{h}}_t = \frac{\boldsymbol{C}_t \boldsymbol{q}_t}{\max\left\{\left|\boldsymbol{n}_t^\top \boldsymbol{q}_t\right|, \, 1\right\}} && \text{hidden state} \quad (21) \\
\boldsymbol{q}_t &= \boldsymbol{W}_q \boldsymbol{x}_t + \boldsymbol{b}_q && \text{query input} \quad (22) \\
\boldsymbol{k}_t &= \frac{1}{\sqrt{d}} \boldsymbol{W}_k \boldsymbol{x}_t + \boldsymbol{b}_k && \text{key input} \quad (23) \\
\boldsymbol{v}_t &= \boldsymbol{W}_v \boldsymbol{x}_t + \boldsymbol{b}_v && \text{value input} \quad (24) \\
i_t &= \exp(\tilde{i}_t), \qquad \tilde{i}_t = \boldsymbol{w}_i^\top \boldsymbol{x}_t + b_i && \text{input gate} \quad (25) \\
f_t &= \sigma(\tilde{f}_t) \text{ OR } \exp(\tilde{f}_t), \qquad \tilde{f}_t = \boldsymbol{w}_f^\top \boldsymbol{x}_t + b_f && \text{forget gate} \quad (26) \\
\boldsymbol{o}_t &= \sigma(\tilde{\boldsymbol{o}}_t), \qquad \tilde{\boldsymbol{o}}_t = \boldsymbol{W}_o \boldsymbol{x}_t + \boldsymbol{b}_o && \text{output gate} \quad (27)
\end{aligned}$$

Because $\boldsymbol{n}_t^\top \boldsymbol{q}_t$ can approach zero, the denominator is lower-bounded by $\max\{|\boldsymbol{n}_t^\top \boldsymbol{q}_t|, 1\}$.

#### Parallel mLSTM Training Formulation (Appendix A.3)

Because mLSTM has no hidden-to-hidden recurrent connections ($\boldsymbol{h}_{t-1}$ does not feed into the gates), all time steps $t \in \{1, \dots, T\}$ for a full sequence $\boldsymbol{X} \in \mathbb{R}^{T \times d}$ can be computed in parallel during training. Define the lower-triangular cumulative forget matrix $\boldsymbol{F} \in \mathbb{R}^{T \times T}$ and input gate matrix $\tilde{\boldsymbol{I}} \in \mathbb{R}^{T \times T}$:

$$F_{ij} = \begin{cases} 0 & \text{for } i < j \\ 1 & \text{for } i = j \\ \prod_{k=j+1}^i \sigma(\tilde{f}_k) & \text{for } i > j \end{cases} \quad (71), \qquad \tilde{I}_{ij} = \begin{cases} 0 & \text{for } i < j \\ \tilde{i}_j & \text{for } i \ge j \end{cases} \quad (72)$$

Using log-space row-wise stabilization $\tilde{\boldsymbol{D}} = \log \boldsymbol{F} + \tilde{\boldsymbol{I}}$ and $\boldsymbol{D}' = \exp(\tilde{\boldsymbol{D}} - \max_j \tilde{\boldsymbol{D}}_{ij})$ (Equations 74–75), all hidden states $\boldsymbol{H} \in \mathbb{R}^{T \times d}$ are computed in parallel via matrix multiplications:

$$\tilde{\boldsymbol{C}}' = \frac{\boldsymbol{Q}\boldsymbol{K}^\top}{\sqrt{d}} \odot \boldsymbol{D}', \qquad \boldsymbol{C} = \frac{\tilde{\boldsymbol{C}}'}{\max\left(\left|\sum_{j=1}^T \tilde{C}'_{ij}\right|, \, \exp(-\max \tilde{\boldsymbol{D}})\right)}, \qquad \boldsymbol{H} = \sigma(\tilde{\boldsymbol{O}}) \odot (\boldsymbol{C}\boldsymbol{V}) \tag{77–78}$$

### 2.4 xLSTM Blocks and Residual Architecture

Motivated by Cover's Theorem (non-linearly embedded patterns are more linearly separable in higher-dimensional spaces), xLSTM integrates sLSTM and mLSTM into two specialized pre-LayerNorm residual blocks:

| Feature / Component | sLSTM Block (Post Up-Projection) | mLSTM Block (Pre Up-Projection) |
| :--- | :--- | :--- |
| **Backbone Style** | Transformer-style (summarize in original space, then project up) | State-Space-style (project up first, summarize in high-dim space, project down) |
| **Up-Projection Factor ($PF$)** | Post-sLSTM Gated MLP with $PF = 4/3$ (GeLU activation) | Pre-mLSTM linear up-projection with $PF = 2$ (split into cell path + external Swish gate) |
| **Causal Convolution** | Dimension-wise causal Conv1d ($k=4$) + Swish before $i, f$ gates | Dimension-wise causal Conv1d ($k=4$) + Swish before block-diagonal $q, k$ projections ($BS=4$) |
| **Value ($v$) Path** | Combined via 4-head block-diagonal linear + recurrent layer | Feeds directly into mLSTM, bypassing the causal convolution |
| **Normalization** | Head-wise GroupNorm ($NH=4$) + LayerNorm | Head-wise GroupNorm ($NH=4$) + learnable skip connection (`LSkip`) |
| **Memory Mixing** | Yes (recurrent connections within each of the 4 heads) | No (fully parallelizable across sequence length $T$) |

**Architecture Notation (`xLSTM[a:b]`):** Denotes the ratio $a:b$ of mLSTM blocks to sLSTM blocks. For example, in a 48-block model, `xLSTM[7:1]` uses 42 mLSTM blocks and 6 sLSTM blocks (placed at block indices `[3, 5, 7, 40, 42, 44]`), whereas `xLSTM[1:0]` uses 100% mLSTM blocks. No positional encodings are needed or used in xLSTM.

### 2.5 Memory and Speed Considerations

* **Complexity:** Unlike Transformers with $O(T^2)$ compute and $O(T)$ KV-cache memory growth, xLSTM maintains **linear computation $O(T)$** and **constant memory $O(1)$** with respect to sequence length.
* **Kernel Speed:** While sLSTM cannot be parallelized across time due to recurrent memory mixing, custom register-level CUDA kernels execute sLSTM less than $2\times$ slower than parallel mLSTM. Unoptimized mLSTM kernels run roughly $4\times$ slower than FlashAttention-2 or Mamba's selective scan, offering room for further hardware optimization.

## 3. Expressivity & Comparison to Related Work

While Retention (RetNet), RWKV-5/6, Linear Transformer, GLA, and HGRN2 also use matrix states or gating, they **abandon hidden-to-hidden memory mixing** to preserve parallel training. Consequently, Transformers, State Space Models (S4, S5, H3, Mamba), and linear RNNs cannot solve state-tracking problems (such as tracking parity or finite-state automata across arbitrary sequence lengths) because their state updates commute or lack non-linear recurrent transitions. By combining **sLSTM blocks** (which retain memory mixing) with **mLSTM blocks** (which provide massive key-value matrix capacity), hybrid `xLSTM[a:b]` architectures achieve both state tracking and high-capacity associative recall.

## 4. Experimental Evaluation & Benchmarks

### 4.1 Synthetic Tasks: State Tracking, Associative Recall & Long Range Arena

#### Formal Languages & Chomsky Hierarchy (Length Extrapolation: Trained on $L \le 40$, Tested on $L \in [40, 256]$)

Scaled accuracy ($0.0 = \text{random}$, $1.0 = \text{perfect}$) across formal language tasks from Figure 4 demonstrate that architectures without memory mixing fail completely on regular state-tracking grammars like **Parity** and **Mod Arithmetic (w/o Brackets)**:

| Model | Bucket Sort (CS) | Missing Duplicate (CS) | Mod Arith w/ Brackets (DCF) | Solve Equation (DCF) | Cycle Nav (Reg) | Even Pairs (Reg) | Mod Arith w/o Brackets (Reg) | Parity (Reg) | Majority | Majority Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama** | 0.92 | 0.08 | 0.02 | 0.02 | 0.04 | 1.00 | 0.03 | 0.03 | 0.37 | 0.13 |
| **Mamba** | 0.69 | 0.15 | 0.04 | 0.05 | 0.86 | 1.00 | 0.05 | 0.13 | 0.69 | 0.45 |
| **Retention** | 0.13 | 0.03 | 0.03 | 0.03 | 0.05 | 0.51 | 0.04 | 0.05 | 0.36 | 0.12 |
| **Hyena** | 0.30 | 0.06 | 0.05 | 0.02 | 0.06 | 0.93 | 0.04 | 0.04 | 0.36 | 0.18 |
| **RWKV-4** | 0.54 | 0.21 | 0.06 | 0.07 | 0.13 | 1.00 | 0.07 | 0.06 | 0.63 | 0.13 |
| **RWKV-5** | 0.49 | 0.15 | 0.08 | 0.08 | 0.26 | 1.00 | 0.15 | 0.06 | 0.73 | 0.34 |
| **RWKV-6** | 0.96 | 0.23 | 0.09 | 0.09 | 0.31 | 1.00 | 0.16 | 0.22 | 0.76 | 0.24 |
| **LSTM (Block)** | **0.99** | 0.15 | **0.76** | 0.50 | 0.97 | 1.00 | 0.91 | **1.00** | 0.58 | 0.27 |
| **LSTM** | 0.94 | 0.20 | 0.72 | 0.38 | 0.93 | 1.00 | **1.00** | **1.00** | **0.82** | 0.33 |
| **xLSTM[0:1]** | 0.84 | 0.23 | 0.57 | **0.55** | **1.00** | 1.00 | **1.00** | **1.00** | 0.75 | 0.22 |
| **xLSTM[1:0]** | 0.97 | **0.33** | 0.03 | 0.03 | 0.86 | 1.00 | 0.04 | 0.04 | 0.74 | 0.46 |
| **xLSTM[1:1]** | 0.70 | 0.20 | 0.15 | 0.24 | 0.80 | 1.00 | 0.60 | **1.00** | 0.64 | **0.50** |

#### Multi-Query Associative Recall (MQAR)

Tested at context length $2048$ with up to $256$ key-value pairs (and extrapolated to $8192$ tokens in Appendix B.1.2), `xLSTM[1:1]` and `xLSTM[1:0]` outperform Mamba, RWKV-5, and RWKV-6 across all model dimensions, matching Transformer recall at $D \ge 256$ while maintaining constant memory when extrapolating to $8192$ tokens.

#### Long Range Arena (LRA) Benchmark (Table 6)

| Model | Retrieval Acc ↑ | ListOps Acc ↑ | Pathfinder Acc ↑ | G-Image Acc ↑ | RGB-Image Acc ↑ | Mean Rank ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Baseline** | 0.500 | 0.100 | 0.500 | 0.100 | 0.100 | — |
| **Llama** | 0.845 | 0.379 | 0.887 | 0.541 | 0.629 | 5.2 |
| **Mamba** | 0.902 | 0.325 | **0.992** | 0.689 | **0.765** | 2.2 |
| **RWKV-4** | 0.898 | 0.389 | 0.914 | 0.691 | 0.757 | 3.0 |
| **LSTM** | Fail | 0.275 | Fail | 0.675 | 0.718 | 5.4 |
| **LSTM (Block)** | 0.880 | **0.495** | Fail | 0.690 | 0.756 | 3.4 |
| **xLSTM** | **0.906** | 0.411 | 0.919 | **0.695** | 0.761 | **1.6** |

### 4.2 Method Comparison and Ablations on SlimPajama (15B Tokens)

All models (~350M–450M scale, context length 2048) were trained for one epoch on 15B tokens of SlimPajama:

| Model | Model Class | Params (M) | SlimPajama (15B) Validation PPL ↓ |
| :--- | :--- | :---: | :---: |
| **GPT-3** | Transformer | 356 | 14.26 |
| **Llama** | Transformer | 407 | 14.25 |
| **H3** | State Space Model (SSM) | 420 | 18.23 |
| **Mamba** | State Space Model (SSM) | 423 | 13.70 |
| **Hyena** | Linear Transformer / Long Conv | 435 | 17.59 |
| **RetNet** | Linear Transformer | 431 | 16.23 |
| **GLA** | Linear Transformer | 412 | 16.15 |
| **RWKV-4** | RNN | 430 | 15.62 |
| **RWKV-5** | RNN (Matrix State) | 456 | 14.25 |
| **RWKV-6** | RNN (Matrix State) | 442 | 15.03 |
| **HGRN** | RNN | 411 | 17.59 |
| **HGRN2** | RNN (State Expansion) | 411 | 14.32 |
| **xLSTM[7:1]** | Extended LSTM (Hybrid mLSTM + sLSTM) | 408 | 13.48 |
| **xLSTM[1:0]** | Extended LSTM (mLSTM Only) | 409 | **13.43** |

#### Component-Wise Ablation Study (Morphing Vanilla LSTM into xLSTM, Table 2 Top)

| Model | Stepwise Modification | Exponential Gating | Matrix Memory | Params (M) | SlimPajama (15B) PPL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LSTM** | Vanilla Multi-Layer LSTM (24 layers, $d=1536$) | No | No | 607.8 | 2417.86 |
| **LSTM** | + Pre-LayerNorm ResNet Backbone | No | No | 506.1 | 35.46 |
| **LSTM** | + Post Up-Projection Gated MLP Backbone | No | No | 505.9 | 26.01 |
| **xLSTM[0:1]** | + Exponential Gating (sLSTM) | Yes | No | 427.3 | 17.70 |
| **xLSTM[7:1]** | + Matrix Memory (mLSTM in Pre Up-Projection) | Yes | Yes | 408.4 | **13.48** |

#### Gating & Block Structure Ablations (Table 2 Bottom & Table 8)

* **Learnable Input-Dependent Gates:** Making both the forget gate and input gate learnable and input-dependent improves `xLSTM[1:0]` perplexity from `13.95` (fixed bias-only gates) to **`13.43`**.
* **Matrix Memory Block Design:** Placing mLSTM inside a **pre up-projection block with a dimension-wise causal convolution** achieves **`13.43` PPL**, substantially outperforming a pre up-projection block without convolution (`15.41` PPL) and a post up-projection block with $\text{ReLU}^2$ (`13.90` PPL).

### 4.3 Large-Scale LLM Evaluation on SlimPajama (300B Tokens)

#### Sequence Length Extrapolation (Trained at 2,048 Tokens $\to$ Evaluated at 16,384 Tokens, Figure 7)

| Model (1.3B Size) | SlimPajama (300B) PPL at 16k Context ↓ |
| :--- | :---: |
| **Llama** | 337.83 |
| **Mamba** | 14.00 |
| **RWKV-4** | 13.75 |
| **xLSTM[1:0]** | 9.01 |
| **xLSTM[7:1]** | **8.92** |

#### Validation Perplexity & Downstream Zero-Shot Reasoning (Table 3, 300B Tokens)

| Scale | Model | Params (M) | SlimPajama PPL ↓ | LAMBADA PPL ↓ | LAMBADA Acc ↑ | HellaSwag Acc ↑ | PIQA Acc ↑ | ARC-E Acc ↑ | ARC-C Acc ↑ | WinoGrande Acc ↑ | Average Acc ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **125M** | RWKV-4 | 169.4 | 16.66 | 54.72 | 23.77 | 34.03 | 66.00 | 47.94 | 24.06 | 50.91 | 41.12 |
| **125M** | Llama | 162.2 | 15.89 | 39.21 | 31.54 | 34.09 | 65.45 | 45.33 | 23.63 | 50.67 | 41.78 |
| **125M** | Mamba | 167.8 | 15.08 | 27.76 | 34.14 | 36.47 | 66.76 | **48.86** | 24.40 | 51.14 | 43.63 |
| **125M** | xLSTM[1:0] | 163.8 | 14.63 | **25.98** | **36.52** | 36.74 | 65.61 | 47.81 | 24.83 | **51.85** | 43.89 |
| **125M** | xLSTM[7:1] | 163.7 | **14.60** | 26.59 | 36.08 | **36.75** | **66.87** | 48.32 | **25.26** | 51.70 | **44.16** |
| **350M** | RWKV-4 | 430.5 | 12.62 | 21.57 | 36.62 | 42.47 | 69.42 | 54.46 | 25.43 | 51.22 | 46.60 |
| **350M** | Llama | 406.6 | 12.19 | 15.73 | 44.19 | 44.45 | 69.15 | 52.23 | 26.28 | 53.59 | 48.32 |
| **350M** | Mamba | 423.1 | 11.64 | 12.83 | 46.24 | 47.55 | 69.70 | 55.47 | 27.56 | 54.30 | 50.14 |
| **350M** | xLSTM[1:0] | 409.3 | **11.31** | **11.49** | **49.33** | **48.06** | 69.59 | 55.72 | 26.62 | **54.38** | 50.62 |
| **350M** | xLSTM[7:1] | 408.4 | 11.37 | 12.11 | 47.74 | 47.89 | **71.16** | **56.61** | **27.82** | 53.28 | **50.75** |
| **760M** | RWKV-4 | 891.0 | 10.55 | 10.98 | 47.43 | 52.29 | 72.69 | 58.84 | 28.84 | 55.41 | 52.58 |
| **760M** | Llama | 834.1 | 10.60 | 9.90 | 51.41 | 52.16 | 70.95 | 56.48 | 28.75 | 56.67 | 52.74 |
| **760M** | Mamba | 870.5 | 10.24 | 9.24 | 50.84 | 53.97 | 71.16 | 60.44 | 29.78 | 56.99 | 53.86 |
| **760M** | xLSTM[1:0] | 840.4 | **9.86** | 8.09 | 54.78 | 55.72 | 72.69 | **62.75** | **32.59** | **58.17** | **56.12** |
| **760M** | xLSTM[7:1] | 839.7 | 9.91 | **8.07** | **55.27** | **56.12** | **72.74** | 61.36 | 29.61 | 56.43 | 55.26 |
| **1.3B** | RWKV-4 | 1515.2 | 9.83 | 9.84 | 49.78 | 56.20 | 74.70 | 61.83 | 30.63 | 55.56 | 54.78 |
| **1.3B** | Llama | 1420.4 | 9.44 | 7.23 | 57.44 | 57.81 | 73.12 | 62.79 | 31.74 | 59.04 | 56.99 |
| **1.3B** | Mamba | 1475.3 | 9.14 | 7.41 | 55.64 | 60.45 | 74.43 | **66.12** | **33.70** | 60.14 | 58.41 |
| **1.3B** | xLSTM[1:0] | 1422.6 | **8.89** | **6.86** | **57.83** | **60.91** | 74.59 | 64.31 | 32.59 | **60.62** | **58.48** |
| **1.3B** | xLSTM[7:1] | 1420.1 | 9.00 | 7.04 | 56.69 | 60.26 | **74.92** | 65.11 | 32.34 | 59.27 | 58.10 |

#### PALOMA Benchmark Evaluation Across 571 Text Domains (Table 4, 1.3B Scale Summary)

At the 1.3B parameter scale (trained on 300B tokens), **`xLSTM[1:0]` achieves lower perplexity than Mamba on 568 out of 571 domains (99.5%)**, lower than Llama on 486 out of 571 domains (85.1%), and lower than RWKV-4 on 570 out of 571 domains (99.8%):

| Model (1.3B) | C4 | MC4-EN | Wikitext-103 | Penn Treebank | RedPajama | RefinedWeb | Dolma | M2D2 S2ORC | M2D2 Wiki | C4 Domains | Dolma Subreddits | Dolma Coding | Overall Mean PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RWKV-4** | 14.51 | 12.04 | 13.73 | 19.37 | 5.62 | 18.25 | 10.11 | 13.46 | 12.10 | 12.87 | 22.85 | 3.25 | 13.18 |
| **Llama** | 13.93 | 10.44 | 11.74 | **15.92** | 5.29 | 17.03 | 9.35 | 11.61 | 11.53 | 12.24 | 22.63 | 2.74 | 12.04 |
| **Mamba** | 13.35 | 10.40 | 11.76 | 16.65 | 5.21 | 16.50 | 9.17 | 11.73 | 11.18 | 11.83 | 21.43 | 2.83 | 11.84 |
| **xLSTM[7:1]** | 13.31 | 10.21 | **11.32** | 16.00 | 5.16 | 16.48 | 9.11 | 11.61 | 11.10 | 11.76 | 21.50 | 2.75 | 11.69 |
| **xLSTM[1:0]** | **13.13** | **10.09** | 11.41 | **15.92** | **5.10** | **16.25** | **9.01** | **11.43** | **10.95** | **11.60** | **21.29** | **2.73** | **11.58** |

#### Scaling Laws & Inference Throughput (Figures 8 & 9)

* **Power-Law Scaling:** Across 125M, 350M, 760M, and 1.3B parameter sizes on 300B tokens, xLSTM follows a parallel linear log-log scaling slope with a consistently lower perplexity offset than Mamba, Llama, and RWKV-4.
* **Generation Throughput:** During autoregressive generation on an NVIDIA A100-80GB GPU, Llama scales quadratically in time and runs out of memory (OOM) at batch sizes $\ge 64$ (for 2,048 prefill), whereas `xLSTM[1:0]` and `xLSTM[7:1]` scale linearly with sequence length and sustain batch sizes up to $2,048$, achieving higher token throughput (`tokens/s`) than both Llama and Mamba.

## 5. Limitations & Engineering Trade-offs

1. **Sequential sLSTM Bottleneck:** Memory mixing in sLSTM prohibits parallelization across time steps; although custom register-level CUDA kernels make sLSTM less than $2\times$ slower than mLSTM, it remains sequential.
2. **Unoptimized mLSTM Kernels:** Current mLSTM CUDA kernels are approximately $4\times$ slower than FlashAttention or Mamba's selective scan, leaving room for FlashAttention-style tiling optimizations.
3. **Matrix Computation Overhead:** Processing $d \times d$ matrices in mLSTM increases FLOPs, though parallel GPU execution keeps wall-clock overhead small.
4. **Forget Gate Initialization Sensitivity:** Forget gate biases require careful initialization (typically equidistant in $[3, 6]$ or power-law block-dependent) to preserve long-range gradient flow.
5. **Fixed-Size Matrix Memory Capacity:** Because $\boldsymbol{C}_t \in \mathbb{R}^{d \times d}$ does not grow with sequence length, extremely long contexts beyond 16k tokens could eventually saturate the matrix memory.
6. **Hyperparameter Optimization:** Due to compute cost, architectures and hyperparameters were not exhaustively tuned at the largest scales.

## 6. Conclusion

By augmenting the classical LSTM with **exponential gating** (with log-space stabilization), **multi-head memory mixing (sLSTM)**, and a **parallelizable covariance matrix memory (mLSTM)** embedded in residual pre-LayerNorm backbones, xLSTM overcomes the revision, storage capacity, and parallelization bottlenecks of traditional LSTMs. Scaled to billions of parameters on 300B tokens, xLSTM outperforms state-of-the-art Transformers (Llama) and State Space Models (Mamba, RWKV) in validation perplexity, length extrapolation, and zero-shot reasoning benchmarks, while offering linear sequence scaling for language modeling, reinforcement learning, time-series forecasting, and physical system modeling.
