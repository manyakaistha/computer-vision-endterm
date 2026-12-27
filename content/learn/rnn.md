A recurrent neural network (RNN) reads an ordered sequence one item at a time and updates a running summary vector called the hidden state. In the DA5006 end term, questions cover forward-pass steps, input/output layouts, vanishing and exploding gradients with their fixes, LSTM and GRU gates, and parameter counts.

:::pre You need
- Matrix multiplication: a matrix of shape $m \times n$ times a vector of length $n$ yields length $m$. See [the maths page](learn-foundations.html).
- Chain rule: differentiating nested functions multiplies step derivatives. See [the backprop page](learn-backprop.html).
- Sigmoid and tanh: $\sigma(z) = \frac{1}{1+e^{-z}} \in (0,1)$ (max slope $0.25$); $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1,1)$ (max slope $1$).
- Elementwise product $\odot$: $(a \odot b)_i = a_i b_i$.
- Parameter counts: an $m \times n$ matrix has $mn$ weights; a bias vector adds $m$. See [the maths page](learn-foundations.html).
- CNN feature vectors: a 2D CNN maps each video frame to a vector. See [the CNN size page](learn-cnnsize.html).
:::

## What gets asked

Counts below cover the 5 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Total marks | Typical marks per part |
| :--- | :--- | :--- | :--- |
| Vanishing and exploding gradients (causes and fixes) | 3 of 5 | 5 | 1 to 2 |
| Gating, architectures, and input/output layouts | 2 of 5 | 7 | 2 to 3 |
| Parameter counts (RNN, LSTM, GRU) | 1 of 5 | 4 | 4 |

Two 2024 end-term patterns sit outside that window: scalar forward pass (Sep 2024, 2 marks) and metric/concept matching such as BLEU and StyleNet (Jan 2024, 2 marks). Both are included briefly below.

## Unrolling the recurrent step

A plain feedforward layer handles each input independently and forgets what came before. An RNN keeps a hidden state vector $h_t$ that carries a summary of steps $1$ through $t - 1$ into step $t$. The exact same weight matrices are applied at every timestep, so drawing the loop out as a chain of copies is called unrolling.

<figure><svg viewBox="0 0 700 305" role="img" aria-label="Unrolled vanilla RNN across three timesteps with shared weights U, W, and V and backward BPTT gradient arrow"><defs><marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker><marker id="arr-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker><marker id="arr-y" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#f2c57c"/></marker></defs><text x="350" y="25" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">Same matrices U, W, V are reused at every step</text><circle cx="190" cy="60" r="19" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="190" y="65" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16">o₁</text><circle cx="370" cy="60" r="19" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="370" y="65" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16">o₂</text><circle cx="550" cy="60" r="19" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="550" y="65" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16">o₃</text><line x1="190" y1="120" x2="190" y2="82" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr-g)"/><text x="206" y="106" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">V</text><line x1="370" y1="120" x2="370" y2="82" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr-g)"/><text x="386" y="106" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">V</text><line x1="550" y1="120" x2="550" y2="82" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr-g)"/><text x="566" y="106" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">V</text><rect x="26" y="124" width="58" height="44" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.6"/><text x="55" y="151" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16">h₀</text><rect x="148" y="120" width="84" height="52" rx="10" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="190" y="151" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="600">h₁</text><rect x="328" y="120" width="84" height="52" rx="10" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="370" y="151" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="600">h₂</text><rect x="508" y="120" width="84" height="52" rx="10" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="550" y="151" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="600">h₃</text><text x="662" y="152" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="18">...</text><line x1="84" y1="146" x2="144" y2="146" stroke="#5cd6b8" stroke-width="2.2" marker-end="url(#arr-t)"/><text x="114" y="137" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="15">W</text><line x1="232" y1="146" x2="324" y2="146" stroke="#5cd6b8" stroke-width="2.2" marker-end="url(#arr-t)"/><text x="278" y="137" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="15">W</text><line x1="412" y1="146" x2="504" y2="146" stroke="#5cd6b8" stroke-width="2.2" marker-end="url(#arr-t)"/><text x="458" y="137" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="15">W</text><line x1="592" y1="146" x2="640" y2="146" stroke="#5cd6b8" stroke-width="2.2" marker-end="url(#arr-t)"/><circle cx="190" cy="228" r="19" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="190" y="233" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16">x₁</text><circle cx="370" cy="228" r="19" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="370" y="233" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16">x₂</text><circle cx="550" cy="228" r="19" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="550" y="233" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16">x₃</text><line x1="190" y1="209" x2="190" y2="176" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr-g)"/><text x="206" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">U</text><line x1="370" y1="209" x2="370" y2="176" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr-g)"/><text x="386" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">U</text><line x1="550" y1="209" x2="550" y2="176" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr-g)"/><text x="566" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">U</text><line x1="560" y1="268" x2="180" y2="268" stroke="#f2c57c" stroke-width="2" stroke-dasharray="6,5" marker-end="url(#arr-y)"/><text x="370" y="292" text-anchor="middle" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="15">BPTT gradient multiplies by one Jacobian per step</text></svg><figcaption>Figure 1. An unrolled vanilla RNN over three timesteps. Every step reuses the same $U$, $W$, and $V$ matrices (also written $W_{xh}$, $W_{hh}$, and $W_{hy}$ in 2026 papers). During training, gradients travel backward along the dashed path.</figcaption></figure>

At each step $t$, a vanilla RNN computes:

$$h_t = \phi(W_{xh} x_t + W_{hh} h_{t-1} + b_h), \qquad o_t = W_{hy} h_t + b_y$$

Here $x_t \in \mathbb{R}^{d_{\text{in}}}$ is the current input, $h_{t-1}, h_t \in \mathbb{R}^{d_h}$ are the previous and new hidden states, $W_{xh}$ has shape $d_h \times d_{\text{in}}$, $W_{hh}$ has shape $d_h \times d_h$, $b_h \in \mathbb{R}^{d_h}$ is the hidden bias, and $\phi$ is a nonlinear activation (usually $\tanh$ or $\sigma$).

The papers switch between three naming styles for the exact same arrows:

| Role | 2026 end terms | 2024 paper | 2025 stacked quiz |
| :--- | :--- | :--- | :--- |
| Input to hidden | $W_{xh}$ | $U$ | $U_1, U_2$ |
| Hidden to hidden | $W_{hh}$ | $W$ | $V_1, V_2$ |
| Hidden to output | $W_{hy}$ | $V$ | $W$ |

Check the diagram labels before plugging in numbers.

### Matrix-vector step and activation refresher

Multiplying a $2 \times 3$ matrix $W$ by a vector $x$ of length $3$ takes one dot product per row:

$$\begin{bmatrix} 1 & -1 & 2 \\ 0 & 3 & -2 \end{bmatrix} \begin{bmatrix} 2 \\ 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 1(2) + (-1)(1) + 2(-1) \\ 0(2) + 3(1) + (-2)(-1) \end{bmatrix} = \begin{bmatrix} -1 \\ 5 \end{bmatrix}$$

After adding the bias, an activation $\phi$ runs element by element. Two derivatives matter throughout this topic:

$$\sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr) \le 0.25, \qquad \tanh'(z) = 1 - \tanh^2(z) \le 1$$

At $z = 0$, $\sigma(0) = 0.5000$ gives peak slope $\sigma'(0) = 0.2500$, while $\tanh(0) = 0.0000$ gives peak slope $\tanh'(0) = 1.0000$. At $z = 1$, $\tanh(1) = 0.7616$, so its slope already drops to $1 - 0.7616^2 = 0.4200$.

### Worked scalar forward pass

Take a 3-step scalar RNN with $h_0 = 0$, inputs $x_1 = 1, x_2 = 0, x_3 = -2$, weights $U = 2, W = 0.5, V = 3$, bias $b_h = 0.1$, sigmoid hidden activation $\sigma$, and linear output:

- Step 1 ($x_1 = 1$): $z_1 = 2(1) + 0.5(0) + 0.1 = 2.1$, so $h_1 = \sigma(2.1) = 0.8909$ and $o_1 = 3(0.8909) = 2.6727$.
- Step 2 ($x_2 = 0$): $z_2 = 2(0) + 0.5(0.8909) + 0.1 = 0.5455$, so $h_2 = \sigma(0.5455) = 0.6331$ and $o_2 = 3(0.6331) = 1.8992$.
- Step 3 ($x_3 = -2$): $z_3 = 2(-2) + 0.5(0.6331) + 0.1 = -3.5835$, so $h_3 = \sigma(-3.5835) = 0.0270$ and $o_3 = 3(0.0270) = 0.0811$.

Notice that even when $x_2 = 0$, you must keep $W h_1$ and still pass the sum through $\sigma$. If a question says to ignore bias, drop $b_h = 0.1$, which gives $h_1 = \sigma(2) = 0.8808$, $h_2 = \sigma(0.4404) = 0.6084$, and $o_2 = 1.8251$.

{{pyq:6406531046060}}

## Input and output layouts

RNNs support several shapes depending on how many sequence items enter and how many predictions leave. Always count sequence tokens (words, frames, audio samples), not raw pixels inside one image.

| Layout | Inputs | Outputs | Typical task |
| :--- | :--- | :--- | :--- |
| One-to-one | 1 | 1 | Image classification (standard CNN) |
| One-to-many | 1 | Sequence ($T$) | Image captioning, music generation |
| Many-to-one | Sequence ($T$) | 1 | Movie review sentiment, ECG classification |
| Many-to-many (equal length) | Sequence ($T$) | Sequence ($T$) | Named entity recognition, per-frame video tagging |
| Many-to-many (unequal length) | Sequence ($T_1$) | Sequence ($T_2$) | Machine translation (English to Hindi) via encoder-decoder |

An encoder-decoder splits an unequal many-to-many task in two: an encoder reads all $T_1$ input tokens into a summary state, and a decoder generates $T_2$ output tokens one by one. In contrast, named entity recognition emits one tag per input token, so input and output lengths match.

{{pyq:6406531431355}}

## Backpropagation through time

Training unrolls the RNN into a computation graph of length $T$ and runs reverse-mode differentiation from the last step back to the first. That algorithm is Backpropagation Through Time (BPTT). Because the same matrix $W_{hh}$ is used at every step, the total loss $L = \sum_{t=1}^T L_t$ contributes gradients to $W_{hh}$ from every timestep:

$$\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} \frac{\partial L_t}{\partial W_{hh}}$$

### Chain rule across steps

To see why earlier steps multiply more derivatives, take a 2-step scalar $\tanh$ RNN with $h_0 = 0$, $x_1 = 1$, $x_2 = -0.5$, $w_{hh} = 0.8$, $w_{xh} = 1$, and $b = 0$:

- Step 1: $z_1 = 0.8(0) + 1(1) = 1.0000$, so $h_1 = \tanh(1) = 0.7616$.
- Step 2: $z_2 = 0.8(0.7616) + 1(-0.5) = 0.1093$, so $h_2 = \tanh(0.1093) = 0.1088$.
- One-step derivative: $1 - h_2^2 = 0.9882$, so $\frac{\partial h_2}{\partial h_1} = (1 - h_2^2) w_{hh} = 0.9882 \times 0.8 = 0.7905$.
- Direct dependence of $h_2$ on $w_{hh}$: $(1 - h_2^2) h_1 = 0.9882 \times 0.7616 = 0.7526$.

In vector form, the one-step Jacobian (matrix of partial derivatives of $h_k$ with respect to $h_{k-1}$) for $\tanh$ is:

$$J_k = \frac{\partial h_k}{\partial h_{k-1}} = \operatorname{diag}\!\bigl(1 - h_k^2\bigr)\, W_{hh}$$

Passing a gradient from step $T$ back to step $t$ multiplies all step Jacobians in between:

$$\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} J_k$$

Even a single-layer vanilla RNN becomes deep across time when $T$ is large. The repeated multiplications happen horizontally across timesteps, not only vertically across stacked hidden layers.

{{pyq:6406532136830}}

## Vanishing and exploding gradients

The spectral norm $\lVert A \rVert_2$ is the largest singular value of matrix $A$, measuring the maximum amount $A$ can stretch a vector. Applying it to the BPTT product gives:

$$\left\lVert \frac{\partial h_T}{\partial h_t} \right\rVert_2 \le \prod_{k=t+1}^{T} \lVert J_k \rVert_2$$

If each factor $\lVert J_k \rVert_2$ stays below $1$, the product decays exponentially to zero (**vanishing gradient**), so early inputs stop receiving useful learning signals. If each factor stays above $1$, the product can blow up exponentially (**exploding gradient**), causing unstable weight updates and NaN losses.

### Numeric example over 20 timesteps

Assume a scalar recurrent cell ($d_h = 1$) where the step factor $J_k = \phi'(z_k)\, w$ stays constant for $T = 20$ steps:

| Case | $\phi'$ | $w$ | Factor | Step 10 | Step 20 | Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Small $\tanh$ | $0.70$ | $0.8$ | $0.56$ | $0.00303$ | $9.20 \times 10^{-6}$ | Vanishes |
| Large $\tanh$ | $0.70$ | $2.0$ | $1.40$ | $28.9$ | $837$ | Explodes |
| Sigmoid | $0.25$ | $1.0$ | $0.25$ | $9.54 \times 10^{-7}$ | $9.09 \times 10^{-13}$ | Vanishes |
| ReLU ($z > 0$) | $1.00$ | $2.0$ | $2.00$ | $1{,}024$ | $1.05 \times 10^{6}$ | Explodes |
| Orthogonal | $1.00$ | $1.0$ | $1.00$ | $1.00$ | $1.00$ | Stable |

### Gradient clipping in numbers

Gradient clipping picks a threshold $\tau$. If the gradient norm exceeds $\tau$, it rescales the gradient vector to length $\tau$ while keeping its direction:

$$g_{\text{clip}} = \begin{cases} \frac{\tau}{\lVert g \rVert_2} g & \text{if } \lVert g \rVert_2 > \tau \\ g & \text{otherwise} \end{cases}$$

For $g = (6, 8)$ and $\tau = 5$: $\lVert g \rVert_2 = \sqrt{6^2 + 8^2} = 10 > 5$, so scale by $5 / 10 = 0.5$ to get $g_{\text{clip}} = (3, 4)$ with norm $5$. For a vanished gradient $g = (10^{-6}, 0)$, the norm is already below $\tau = 5$, so clipping leaves it untouched.

### Which fix treats which problem

| Technique | Exploding | Vanishing | Why |
| :--- | :--- | :--- | :--- |
| Gradient clipping | Fixes | No | Caps large norms only |
| LSTM / GRU gates | Stabilizes | Fixes | Additive highway and bounded gates |
| Orthogonal / identity init | Mitigates | Mitigates | Singular values start at $1$ |
| ReLU | Worsens | Helps | Slope $1$ for $z > 0$, unbounded above |
| Sigmoid | No | Worsens | Max slope $0.25$; $\lvert w \rvert > 4$ still explodes |
| Reversing sequence | No | No | Seq2seq alignment trick only |

:::note Disputed May 2025 key
The May 2025 morning key marked reversing the input sequence (D) as a gradient fix alongside A and C. It only shortens early translation dependencies (Sutskever et al., 2014) and is not a general fix for vanishing or exploding gradients.
:::

{{pyq:6406531862833}}

## LSTM gates and GRU compared

A vanilla RNN overwrites its hidden state completely at each step. Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) cells add learned sigmoid gates (values between $0$ and $1$) that act like soft valves, regulating how much old memory to keep and how much new information to write. Gates add nonlinearities; they do not remove them, and they keep the model sensitive to sequence order.

<figure><svg viewBox="0 0 700 348" role="img" aria-label="LSTM cell diagram showing top additive cell-state highway, forget gate, input gate, candidate cell state, output gate, and hidden state output"><defs><marker id="la-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker><marker id="la-y" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#f2c57c"/></marker><marker id="la-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker></defs><rect x="92" y="24" width="516" height="270" rx="16" fill="#17202b" stroke="#425164" stroke-width="2"/><text x="112" y="54" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">Additive cell-state highway</text><text x="44" y="86" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">cₜ₋₁</text><line x1="68" y1="80" x2="192" y2="80" stroke="#5cd6b8" stroke-width="2.6" marker-end="url(#la-t)"/><line x1="226" y1="80" x2="376" y2="80" stroke="#5cd6b8" stroke-width="2.6" marker-end="url(#la-t)"/><line x1="410" y1="80" x2="626" y2="80" stroke="#5cd6b8" stroke-width="2.6" marker-end="url(#la-t)"/><text x="658" y="86" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">cₜ</text><circle cx="210" cy="80" r="15" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="210" y="86" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="18">×</text><circle cx="394" cy="80" r="15" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="394" y="86" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="19">+</text><circle cx="556" cy="80" r="4" fill="#5cd6b8"/><line x1="556" y1="80" x2="556" y2="103" stroke="#5cd6b8" stroke-width="2" marker-end="url(#la-t)"/><rect x="526" y="106" width="60" height="32" rx="14" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="556" y="128" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15">tanh</text><line x1="556" y1="138" x2="556" y2="160" stroke="#5cd6b8" stroke-width="2" marker-end="url(#la-t)"/><circle cx="556" cy="178" r="15" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/><text x="556" y="184" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="18">×</text><line x1="571" y1="178" x2="626" y2="178" stroke="#f2c57c" stroke-width="2.4" marker-end="url(#la-y)"/><text x="658" y="184" text-anchor="middle" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">hₜ</text><circle cx="394" cy="150" r="15" fill="#1e2732" stroke="#8b99a9" stroke-width="1.8"/><text x="394" y="156" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="18">×</text><line x1="394" y1="135" x2="394" y2="99" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><text x="44" y="264" text-anchor="middle" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">hₜ₋₁</text><line x1="68" y1="258" x2="488" y2="258" stroke="#f2c57c" stroke-width="2.2"/><text x="142" y="328" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">xₜ</text><line x1="142" y1="308" x2="142" y2="258" stroke="#8b99a9" stroke-width="2.2"/><circle cx="142" cy="258" r="4" fill="#f2c57c"/><line x1="210" y1="258" x2="210" y2="236" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><line x1="304" y1="258" x2="304" y2="236" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><line x1="394" y1="258" x2="394" y2="236" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><line x1="488" y1="258" x2="488" y2="236" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><rect x="180" y="196" width="60" height="36" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="210" y="220" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="17">σ</text><line x1="210" y1="196" x2="210" y2="99" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><text x="190" y="152" text-anchor="end" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">fₜ</text><rect x="274" y="196" width="60" height="36" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="304" y="220" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="17">σ</text><polyline points="304,196 304,150 375,150" fill="none" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><text x="336" y="142" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">iₜ</text><rect x="364" y="196" width="60" height="36" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="394" y="220" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15">tanh</text><line x1="394" y1="196" x2="394" y2="169" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><text x="415" y="188" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">c̃ₜ</text><rect x="458" y="196" width="60" height="36" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.8"/><text x="488" y="220" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="17">σ</text><polyline points="488,196 488,178 537,178" fill="none" stroke="#8b99a9" stroke-width="2" marker-end="url(#la-g)"/><text x="514" y="170" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">oₜ</text><text x="210" y="282" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">forget</text><text x="304" y="282" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">input</text><text x="394" y="282" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">cand.</text><text x="488" y="282" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">output</text></svg><figcaption>Figure 2. An LSTM cell at timestep $t$. The cell state $c$ runs across the top through only one multiply (forget gate $f$) and one add (scaled candidate $i$ times $\tilde{c}$), giving gradients a direct path across long sequences.</figcaption></figure>

### LSTM equations, gate by gate

An LSTM tracks two vectors of length $d_h$: a long-term cell state $c_t$ and a short-term hidden state $h_t$.

$$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f) \qquad \text{(forget gate: keeps part of } c_{t-1}\text{)}$$
$$i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i) \qquad \text{(input gate: scales new content)}$$
$$\tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c) \qquad \text{(candidate cell content)}$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \qquad \text{(additive cell-state update)}$$
$$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o) \qquad \text{(output gate: exposes part of } c_t\text{)}$$
$$h_t = o_t \odot \tanh(c_t) \qquad \text{(hidden state output)}$$

Along the top highway, the direct derivative is $\frac{\partial c_t}{\partial c_{t-1}} = f_t$. When the forget gate stays close to $1$, gradients flow backward across many steps without collapsing toward zero.

**Worked scalar LSTM step.** Let $x_t = 1$, $h_{t-1} = 0.5$, and $c_{t-1} = 0.8$:

- $f_t = \sigma(0.5 x_t + 0.5 h_{t-1} + 0.5) = \sigma(1.25) = 0.7773$
- $i_t = \sigma(1.0 x_t) = \sigma(1.00) = 0.7311$
- $\tilde{c}_t = \tanh(1.0 x_t + 0.5 h_{t-1}) = \tanh(1.25) = 0.8483$
- $c_t = 0.7773(0.8) + 0.7311(0.8483) = 1.2420$
- $o_t = \sigma(0.5 x_t + 0.5 h_{t-1}) = \sigma(0.75) = 0.6792$
- $h_t = 0.6792 \times \tanh(1.2420) = 0.6792(0.8460) = 0.5746$

### GRU equations and comparison with LSTM

A GRU merges the cell state and hidden state into one vector $h_t$ and replaces three gates with two:

$$z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z) \qquad \text{(update gate)}$$
$$r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r) \qquad \text{(reset gate)}$$
$$\tilde{h}_t = \tanh\!\bigl(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h\bigr) \qquad \text{(candidate state, also written } e_h \text{ or } \tanh(W[r_t \odot h_{t-1}, x_t])\text{)}$$
$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t \qquad \text{(interpolated update)}$$

In GRU diagrams, the **update gate** $z_t$ splits into two wires: one passes through $(1 - z_t)$ to multiply $h_{t-1}$ on the top highway, and the other multiplies $\tilde{h}_t$ from $\tanh$. The **reset gate** $r_t$ never touches the top highway; it only multiplies $h_{t-1}$ before entering $\tanh$.

| Feature | Vanilla RNN | GRU | LSTM |
| :--- | :--- | :--- | :--- |
| Recurrent state vectors | 1 ($h_t$) | 1 ($h_t$) | 2 ($h_t$ and $c_t$) |
| Sigmoid gates | 0 | 2 ($z_t, r_t$) | 3 ($f_t, i_t, o_t$) |
| Gate + candidate blocks | 1 | 3 | 4 |
| Forget vs write | Unconditional overwrite | Coupled via $1 - z_t$ and $z_t$ | Independent ($f_t$ and $i_t$) |
| Relative parameter count | $1\times$ | $3\times$ | $4\times$ |

With $x_t = 1$ and $h_{t-1} = 0.5$, a scalar GRU gives $z_t = \sigma(0.5 x_t + 0.5 h_{t-1}) = \sigma(0.75) = 0.6792$, $r_t = \sigma(1.0 x_t - 0.5 h_{t-1}) = \sigma(0.75) = 0.6792$, $\tilde{h}_t = \tanh(1.0 + 0.5(0.6792 \times 0.5)) = \tanh(1.1698) = 0.8242$, and $h_t = 0.3208(0.5) + 0.6792(0.8242) = 0.7202$.

{{pyq:6406531815744}}

## Counting parameters in RNN, LSTM and GRU

Because every timestep shares the exact same weight matrices and bias vectors, sequence length $T$ never enters the parameter count. Unrolling a cell across $4$ or $400$ steps makes the compute graph longer, not the parameter count larger.

For input dimension $d_{\text{in}}$ and hidden dimension $d_h$, one gate or candidate block holds:

$$P_{\text{block}} = \underbrace{d_h d_{\text{in}}}_{W_{xh}} + \underbrace{d_h^2}_{W_{hh}} + \underbrace{d_h}_{b_h} = d_h(d_{\text{in}} + d_h + 1)$$

Multiply by the number of blocks per cell (activations like $\sigma$ and $\tanh$ add $0$ parameters):

- **Vanilla RNN** (1 block): $P_{\text{RNN}} = d_h(d_{\text{in}} + d_h + 1)$
- **GRU** (3 blocks: $z_t, r_t, \tilde{h}_t$): $P_{\text{GRU}} = 3 d_h(d_{\text{in}} + d_h + 1)$
- **LSTM** (4 blocks: $f_t, i_t, \tilde{c}_t, o_t$): $P_{\text{LSTM}} = 4 d_h(d_{\text{in}} + d_h + 1)$

:::key Bias conventions
The formulas above include one bias vector per block, which matches the textbook and DA5006 end-term convention. If a question says "do not consider bias", drop the $+ 1$ so each block has $d_h(d_{\text{in}} + d_h)$. By contrast, PyTorch stores two separate biases per block (`bias_ih` and `bias_hh`), adding an extra $d_h$ for RNN, $3 d_h$ for GRU, or $4 d_h$ for LSTM.
:::

### Worked comparison for $d_{\text{in}} = 7$ and $d_h = 5$

One block has $W_{xh}$ of size $5 \times 7 = 35$, $W_{hh}$ of size $5 \times 5 = 25$, and $b_h$ of size $5$, totaling $65$ with bias ($60$ without bias).

| Cell | Blocks | Without bias | With 1 bias per block (exam) | PyTorch (2 biases per block) |
| :--- | :--- | :--- | :--- | :--- |
| Vanilla RNN | 1 | $60$ | $65$ | $70$ |
| GRU | 3 | $180$ | $195$ | $210$ |
| LSTM | 4 | $240$ | $260$ | $280$ |

### Stacked (multi-layer) RNNs

An RNN can have multiple hidden layers stacked vertically. Layer 2 does not read the raw input $x_t$; it reads Layer 1's hidden state $h_t^{(1)}$. For a 2-layer RNN with input $d_{\text{in}} = 7$, Layer 1 size $d_1 = 5$, Layer 2 size $d_2 = 3$, and $C = 4$ output classes (no bias):

- Layer 1 input weights $U_1 \in \mathbb{R}^{5 \times 7}$: $35$
- Layer 1 recurrent weights $V_1 \in \mathbb{R}^{5 \times 5}$: $25$
- Layer 2 input weights $U_2 \in \mathbb{R}^{3 \times 5}$: $15$ (uses $d_1 = 5$, not $d_{\text{in}} = 7$)
- Layer 2 recurrent weights $V_2 \in \mathbb{R}^{3 \times 3}$: $9$
- Output layer $W \in \mathbb{R}^{4 \times 3}$: $12$

Total without bias: $35 + 25 + 15 + 9 + 12 = 96$ parameters. With bias, add $d_1 + d_2 + C = 12$ (totaling $108$).

{{pyq:6406531815758}}

{{widget:recurrent}}

## Video understanding with CNN plus RNN and 3D convolutions

A single image frame cannot tell whether a person is opening a door or closing it. Video models combine spatial features inside each frame with temporal order across frames.

| Approach | How it combines space and time | Order sensitive? | Trade-off |
| :--- | :--- | :--- | :--- |
| Bag-of-frames | 2D CNN per frame, mean pool | No | Fast, ignores motion direction |
| CNN + RNN | 2D CNN gives $x_t$; RNN reads sequence | Yes | Flexible length, sequential step cost |
| 3D CNN | $K_t \times K_h \times K_w$ kernel over space and time | Yes | Parallel, more kernel weights |

In both CNN + RNN and 3D CNN models, randomly permuting all frames destroys temporal cues and changes the output. For sequence-generation vision tasks such as image captioning (one image to a sequence of words), a CNN encodes the image and a one-to-many RNN decoder writes the caption. Generated text is evaluated with **BLEU score** (n-gram overlap against reference sentences), and **StyleNet** is a CNN-RNN model for stylized image captioning. (In cross-topic matching questions, spatial parameter sharing defines CNNs and KL divergence regularizes VAEs.)

{{pyq:640653821616}}

## Do not lose marks here

:::trap Common exam traps
- **Parameter count grows with $T$.** Wrong; shared weights keep count independent of sequence length $T$.
- **Vanishing gradients need stacked layers.** Wrong; a 1-layer RNN vanishes across timesteps via repeated Jacobians.
- **Clipping fixes vanishing gradients.** Wrong; clipping only caps large norms (exploding). Use LSTM/GRU or orthogonal init for vanishing.
- **Sigmoid stops exploding gradients.** Wrong; max slope $0.25$ causes vanishing, and $\lvert w \rvert > 4$ still explodes. ReLU can worsen exploding.
- **Dropping $W_{hh}$ or $b_h$.** Wrong; include $d_h d_{\text{in}} + d_h^2 + d_h$ per block ($\times 3$ GRU, $\times 4$ LSTM).
- **Using $d_{\text{in}}$ for Layer 2.** Wrong; Layer 2 reads Layer 1's hidden state, so $U_2$ has shape $d_2 \times d_1$.
- **Skipping $\sigma$ when $x_t = 0$.** Wrong; $W_{hh} h_{t-1}$ and bias still pass through $\sigma$.
- **Permuting video frames leaves outputs unchanged.** Wrong; RNNs and 3D CNNs depend on order.
:::

## Two-minute recap

- Unrolled RNNs apply $h_t = \phi(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$ with shared weights, independent of $T$.
- Count tokens for layout: sentiment is many-to-one, captioning is one-to-many, NER is equal many-to-many, translation is encoder-decoder.
- BPTT multiplies $J_k = \operatorname{diag}(1 - h_k^2)\, W_{hh}$ across steps: below $1$ vanishes, above $1$ can explode.
- Clipping fixes exploding only; LSTM/GRU gates and orthogonal init combat vanishing.
- LSTM uses $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ (3 gates + candidate); GRU uses $z_t$ and $r_t$ on one state $h_t$.
- With one bias per block: $d_h(d_{\text{in}} + d_h + 1)$ for RNN, $3\times$ GRU, $4\times$ LSTM.
- CNN + RNN reads ordered frame vectors; 3D CNNs convolve over time and space together.

## Key terms

- **Recurrent neural network**: A network that processes sequences step by step using shared weights and a hidden state.
- **Hidden state**: The running vector $h_t$ summarizing inputs up to timestep $t$.
- **Weight sharing**: Reusing identical matrices across every timestep so parameter count ignores sequence length.
- **Backpropagation through time**: Applying the chain rule backward across an unrolled RNN's timesteps.
- **Jacobian**: The derivative matrix $\frac{\partial h_k}{\partial h_{k-1}}$ linking consecutive hidden states.
- **Vanishing gradient**: Exponential decay of gradients toward zero when Jacobian norms stay below $1$.
- **Exploding gradient**: Exponential growth of gradients when Jacobian norms exceed $1$.
- **Gradient clipping**: Rescaling a gradient down to norm $\tau$ when its length exceeds $\tau$.
- **LSTM**: A gated cell with three sigmoid gates ($f_t, i_t, o_t$) and an additive cell state $c_t$.
- **GRU**: A gated cell with update gate $z_t$ and reset gate $r_t$ merging cell and hidden state into $h_t$.
- **Encoder-decoder**: A two-stage model for unequal many-to-many tasks like translation.
- **3D convolution**: A kernel spanning time, height, and width to capture local motion in video.
- **BLEU score**: An n-gram overlap metric evaluating generated text from RNN or captioning models.
