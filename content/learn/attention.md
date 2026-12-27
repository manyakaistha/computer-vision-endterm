Attention lets a network focus on the most relevant parts of an input and blend them with learned weights. A Transformer stacks attention layers with no recurrence, and a Vision Transformer applies the same stack to image patches. DA5006 papers test hand calculations of scores, softmax, and weighted sums, true-or-false claims on attention and Transformers, naming encoder and decoder blocks, and Vision Transformer patch counts and cost.

:::pre You need
- Vectors, dot products, and matrix multiplication. See [the maths page](learn-foundations.html).
- Exponentials ($e^x$, with $e^0 = 1$), softmax, and weighted averages.
- Image shapes as height $\times$ width $\times$ channels ($H \times W \times C$).
- Basic RNN hidden states. See [the RNN page](learn-rnn.html).
:::

## What gets asked

Counts cover the **5 end-term papers from May 2025 to May 2026**.

| Pattern | Papers (of 5) | Marks | Per part | What you do |
| :--- | :---: | :---: | :---: | :--- |
| Seq2seq and attention concepts | 3 | 11 | 1 to 2 | Judge claims on global/soft/hard attention, captioning, and order |
| Transformer architecture | 2 | 8 | 2 to 3 | Judge claims on self-attention, multi-head, position, and recurrence |
| ViT patching and cost | 3 | 5 | 1 to 2 | Order ViT steps, explain patching, and compare patch sizes |
| Attention by hand | 1 | 4 | 4 | Compute dot-product scores, scaling, softmax, and weighted sums |

Older 2024 end terms add three classic drills covered here: naming the nine Transformer diagram blocks (May 2024), computing $Q, K, V$ and $z_1$ by hand (January 2024), and identifying constant resolution and channel width across ViT blocks (January 2024).

## Attention from zero: scores, scaling, softmax, and weighted sum

Compressing a long sequence into one fixed vector loses detail. Attention keeps every input vector available. Think of searching a shelf of books: your **query** is the topic note in your hand, each book's **key** is its spine label, and its **value** is the content inside. You score the query against every key, turn those scores into softmax weights summing to $1$, and compute a weighted sum of the values.

### Quick refresher: dot products, row vectors, and softmax

The **dot product** $a \cdot b = \sum_i a_i b_i$ measures alignment: positive means similar direction, zero means perpendicular, negative means opposite.

**Softmax** turns raw scores $s_1, \dots, s_N$ into positive weights summing to $1$:

$$\alpha_j = \frac{e^{s_j}}{\sum_{m=1}^{N} e^{s_m}}$$

For $s_1 = 0.5$ and $s_2 = 2.0$:
1. Exponentiate: $e^{0.5} \approx 1.6487$, $e^{2.0} \approx 7.3891$.
2. Sum: $1.6487 + 7.3891 = 9.0378$.
3. Divide: $\alpha_1 \approx 0.1824$, $\alpha_2 \approx 0.8176$ (sum $1.0000$).

Do not divide raw scores directly ($2.0 / 2.5 = 0.8000$ is wrong and fails for negative scores). Remember $e^0 = 1$.

DA5006 papers write input embeddings as **row vectors** $x_i$ multiplied on the right by $W_Q, W_K, W_V$:

$$q_i = x_i W_Q, \qquad k_i = x_i W_K, \qquad v_i = x_i W_V$$

With $x_1 = [2, 1]$ and $W_Q = \begin{bmatrix} 1 & 2 \\ 0 & 3 \end{bmatrix}$, $q_1 = [2(1)+1(0),\; 2(2)+1(3)] = [2, 7]$. A one-hot row vector selects that row of $W_Q$; multiplying $W_Q x_i^\top$ gives $[4, 3]$, which wrongly picks a column.

{{pyq:640653821582}}

### Scaled dot-product attention

Stack $N$ token vectors as rows of $Q \in \mathbb{R}^{N \times d_k}$, $K \in \mathbb{R}^{N \times d_k}$, and $V \in \mathbb{R}^{N \times d_v}$:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

$QK^\top$ has shape $N \times N$, where entry $(i, j)$ is $q_i \cdot k_j$. Softmax runs **row-wise**. Output $Z$ has shape $N \times d_v$, with row $z_i = \sum_j \alpha_{ij} v_j$.

**Reason for dividing by $\sqrt{d_k}$.** If entries of $q$ and $k$ are independent with mean $0$ and variance $1$, then $\operatorname{Var}(q \cdot k) = d_k$. At $d_k = 100$, the standard deviation is $10$, pushing softmax into flat regions with tiny gradients. Dividing by $\sqrt{100} = 10$ restores variance to $1$.

### Full worked example

Take three tokens with $d_k = 4$ (so $\sqrt{d_k} = 2$) and $d_v = 2$. Compute $z_1$ from:

$$q_1 = [1, -1, 1, 1], \qquad k_1 = [0, 2, 0, 0], \quad k_2 = [1, 1, 0, 0], \quad k_3 = [2, 0, 1, 1]$$
$$v_1 = [1, 0], \quad v_2 = [0, 2], \quad v_3 = [2, 1]$$

1. **Raw scores** ($q_1 \cdot k_j$):
   - $s_1 = (1)(0) + (-1)(2) + (1)(0) + (1)(0) = -2$
   - $s_2 = (1)(1) + (-1)(1) + (1)(0) + (1)(0) = 0$
   - $s_3 = (1)(2) + (-1)(0) + (1)(1) + (1)(1) = 4$
2. **Scale by $\sqrt{4} = 2$:** $\tilde{s}_1 = -2 / 2 = -1$, $\tilde{s}_2 = 0 / 2 = 0$, $\tilde{s}_3 = 4 / 2 = 2$.
3. **Softmax:** $e^{-1} \approx 0.3679$, $e^0 = 1.0000$, $e^2 \approx 7.3891$; sum $= 0.3679 + 1.0000 + 7.3891 = 8.7570$.
   - $\alpha_{11} = 0.3679 / 8.7570 \approx 0.0420$
   - $\alpha_{12} = 1.0000 / 8.7570 \approx 0.1142$
   - $\alpha_{13} = 7.3891 / 8.7570 \approx 0.8438$ (sum $1.0000$).
4. **Weighted sum** ($z_1 = \sum_j \alpha_{1j} v_j$):
   - First entry: $0.0420(1) + 0.1142(0) + 0.8438(2) = 0.0420 + 0 + 1.6876 = 1.7296$.
   - Second entry: $0.0420(0) + 0.1142(2) + 0.8438(1) = 0 + 0.2284 + 0.8438 = 1.0722$.
   - Result: $z_1 \approx [1.7296,\; 1.0722]$.

Without scaling, raw scores $[-2, 0, 4]$ give weights $[0.0024, 0.0179, 0.9796]$, starving tokens $1$ and $2$.

Now replace $q_1$ with $q_1' = [1, 1, 0, 0]$ while keeping $K$ and $V$ fixed. Raw scores become $[2, 2, 2]$, scaled scores become $[1, 1, 1]$, weights become $[0.3333, 0.3333, 0.3333]$, and $z_1$ becomes $[1, 1]$. Changing a query vector directly changes its attention weights and output. Token count, vector dimensions, and layer count never change.

:::key Bounds check
Because $\alpha_j > 0$ and $\sum_j \alpha_j = 1$, every entry of $z_i$ lies between the minimum and maximum of that coordinate across all $v_j$. If every $v_j$ has the same entry $c$ in a coordinate, the output entry equals $c$.
:::

{{pyq:640653821584}}

{{widget:attention}}

## Soft, hard, and additive attention in captioning

In encoder-decoder RNNs, the encoder outputs states $h_1, \dots, h_T$. At decoder step $t$, alignment scores $e_{tj}$ are normalized with softmax into weights $\alpha_{tj}$ to form the **context vector**:

$$c_t = \sum_{j=1}^{T} \alpha_{tj} h_j$$

Bahdanau attention scores with the previous decoder state $s_{t-1}$; Luong attention uses the current state $s_t$. Match whichever symbol the question gives.

### Captioning and visual attention

For images, unroll the final CNN feature map of shape $m \times n \times c$ into $m \times n$ vectors of shape $1 \times 1 \times c$, one per spatial region. The decoder assigns one weight $\alpha_{tj}$ per region at each word step:

- CNN encoder + RNN/Transformer decoder is differentiable across both modalities, so it trains **end-to-end**.
- Attention works on top of a **bidirectional RNN** encoder (Bahdanau concatenates forward and backward states).
- Overlaid attention maps give **explainability** as a byproduct.
- Sampling, beam search, or style conditioning yields **multiple captions with similar meaning and different styles** for one image.

### Soft versus hard attention

| Property | Soft (global) attention | Hard attention |
| :--- | :--- | :--- |
| Context vector | Weighted sum over all positions | Picks one discrete position (sampled or max) |
| Differentiable | Yes | No |
| Training | Standard backpropagation | Sampling + REINFORCE (needs variance reduction) |
| Large-input test compute | Higher (scores and sums everything) | Lower (processes only selected region) |

On a $2 \times 2$ feature map $\begin{pmatrix} v_1 & v_2 \\ v_3 & v_4 \end{pmatrix}$ with $v_1 = [2, 0]$, $v_2 = [0, 2]$, $v_3 = [1, 3]$, $v_4 = [4, 4]$ and weights $\begin{pmatrix} 0.6 & 0.1 \\ 0.3 & 0.0 \end{pmatrix}$:
- **Soft:** $0.6 v_1 + 0.1 v_2 + 0.3 v_3 = [1.5, 1.1]$.
- **Hard** (max weight $0.6$): $v_1 = [2, 0]$.

**Global attention** assigns alignment weights to all encoder time steps, unlike local attention which scores only a window.

{{pyq:6406531422541}}

{{pyq:6406531862826}}

*(Option A there: a linear autoencoder with MSE spans the PCA subspace up to rotation. Its input and output dimensions are equal; compression happens in the smaller bottleneck. See [autoencoders and VAEs](learn-ganvae.html).)*

### Alignment score functions and additive attention

| Variant | Score formula | Trait |
| :--- | :--- | :--- |
| Dot-product (Luong) | $s_t^\top h_j$ | No extra parameters |
| General (Luong) | $s_t^\top W_a h_j$ | Learnable bilinear matrix $W_a$ |
| Additive (Bahdanau) | $v_a^\top \tanh(W_1 s_t + W_2 h_j)$ | Small MLP; equivalent to $v_a^\top \tanh(W_a [s_t; h_j])$ |
| Content-based (Graves) | $\cos(s_t, h_j)$ | Cosine similarity |
| Location-based (Luong) | $\alpha_{t,j} = \operatorname{softmax}(W_a s_t)$ | Uses decoder state alone |

Quick additive example with $s_t = [1, 0]^\top$, $h_1 = [0, 1]^\top$, $h_2 = [1, -1]^\top$, $W_1 = W_2 = I_2$, and $v_a = [1, -1]^\top$:
1. $h_1$: $W_1 s_t + W_2 h_1 = [1, 1]^\top \xrightarrow{\tanh} [0.7616, 0.7616]^\top \xrightarrow{v_a^\top} e_{t1} = 0$.
2. $h_2$: $W_1 s_t + W_2 h_2 = [2, -1]^\top \xrightarrow{\tanh} [0.9640, -0.7616]^\top \xrightarrow{v_a^\top} e_{t2} = 1.7256$.
3. Softmax: $e^0 = 1.0000$, $e^{1.7256} \approx 5.6159$ (sum $6.6159$), giving $\alpha_{t1} = 1.0000 / 6.6159 \approx 0.1511$ and $\alpha_{t2} = 5.6159 / 6.6159 \approx 0.8489$.
4. Context vector: $c_t = 0.1511[0, 1]^\top + 0.8489[1, -1]^\top = [0.8489,\; 0.1511 - 0.8489]^\top \approx [0.8489,\; -0.6978]^\top$.

Unlike dot-product attention, additive attention works even when $s_t$ and $h_j$ have different lengths (because $W_1$ and $W_2$ project both into the same hidden width). Large inputs saturate $\tanh$ near $\pm 1$, shrinking score differences close to zero.

## Self-attention, multi-head attention, and positional encoding

**Self-attention** pulls $Q, K, V$ from the same sequence, giving direct $O(1)$ path length between any token pair (RNNs need $O(N)$ steps) at $O(N^2)$ compute and memory for $QK^\top$. **Cross-attention** takes $Q$ from one sequence or modality (decoder words) and $K, V$ from another (encoder states or image regions).

Vanilla Transformers contain **no recurrent connections**. They process variable-length sequences in parallel using attention and masks. Residual skip arrows (`Add & Norm`) travel across depth, never across time.

### Multi-head attention

Instead of one attention map, **multi-head attention** runs $h$ parallel heads with learned projections $(W_i^Q, W_i^K, W_i^V)$ mapping width $d_{\text{model}}$ to $d_k = d_v = d_{\text{model}} / h$:

$$\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

With $d_{\text{model}} = 512$ and $h = 8$, each head uses $d_k = 64$. Different heads attend to distinct relations and subspaces. Concatenation restores length $8 \times 64 = 512$, and $W^O$ mixes heads.

### Positional encoding

Without position info, swapping two tokens only swaps their outputs. Unpooled self-attention is strictly **permutation-equivariant** (pooled outputs are **permutation-invariant**), though exams often say "permutation-invariant" to mean order-blind. Transformers add a **positional encoding** vector of length $d_{\text{model}}$ to every token embedding:

$$PE_{(\text{pos}, 2i)} = \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(\text{pos}, 2i+1)} = \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$

Here $\text{pos}$ is the token position ($0, 1, \dots, N-1$) and $i$ indexes each sine-cosine dimension pair. At $\text{pos} = 1, d_{\text{model}} = 512$: $i = 0$ gives $[\sin(1), \cos(1)] \approx [0.8415, 0.5403]$; $i = 1$ divides by $10000^{2/512} \approx 1.0366$, giving $[0.8219, 0.5697]$. ViTs typically use learned positional embeddings instead.

{{pyq:6406532136833}}

## Transformer encoder and decoder blocks by name

A Transformer encoder takes a **1D sequence of fixed-length vectors** (token embeddings), not raw 2D grids. Past papers show the Vaswani et al. (2017) diagram and ask you to label components `1` to `9`.

<figure><svg viewBox="0 0 700 690" role="img" aria-label="Vanilla Transformer encoder and decoder architecture with numbered blocks 1 through 9" font-family="system-ui, -apple-system, sans-serif"><defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker><marker id="arr-hi" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker></defs><text x="175" y="28" text-anchor="middle" fill="#e9eef4" font-size="18" font-weight="600">Encoder (left stack)</text><text x="515" y="28" text-anchor="middle" fill="#e9eef4" font-size="18" font-weight="600">Decoder (right stack)</text><rect x="38" y="220" width="274" height="290" rx="10" fill="none" stroke="#425164" stroke-width="1.5" stroke-dasharray="6 5"/><text x="20" y="370" text-anchor="middle" fill="#b4c0cd" font-size="15" font-weight="600">N×</text><text x="175" y="674" text-anchor="middle" fill="#b4c0cd" font-size="15">Input tokens</text><line x1="175" y1="656" x2="175" y2="634" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="60" y="592" width="230" height="40" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.6"/><text x="175" y="617" text-anchor="middle" fill="#e9eef4" font-size="15">6. Input Embedding</text><line x1="175" y1="592" x2="175" y2="568" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><circle cx="175" cy="554" r="13" fill="#1e2732" stroke="#8b99a9" stroke-width="1.6"/><text x="175" y="559" text-anchor="middle" fill="#e9eef4" font-size="17" font-weight="600">+</text><text x="78" y="559" text-anchor="middle" fill="#b4c0cd" font-size="15">Pos. Enc.</text><line x1="118" y1="554" x2="160" y2="554" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><line x1="175" y1="541" x2="175" y2="492" stroke="#8b99a9" stroke-width="1.8"/><line x1="120" y1="492" x2="230" y2="492" stroke="#8b99a9" stroke-width="1.6"/><line x1="120" y1="492" x2="120" y2="466" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><line x1="175" y1="492" x2="175" y2="466" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><line x1="230" y1="492" x2="230" y2="466" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><text x="112" y="484" text-anchor="end" fill="#b4c0cd" font-size="15">Q</text><text x="167" y="484" text-anchor="end" fill="#b4c0cd" font-size="15">K</text><text x="238" y="484" text-anchor="start" fill="#b4c0cd" font-size="15">V</text><rect x="60" y="412" width="230" height="52" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="175" y="434" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">8. Multi-Head Attention</text><text x="175" y="454" text-anchor="middle" fill="#5cd6b8" font-size="15">(self-attention)</text><line x1="175" y1="412" x2="175" y2="395" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="60" y="359" width="230" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="175" y="381" text-anchor="middle" fill="#b4c0cd" font-size="15">Add &amp; Norm</text><path d="M 175 501 L 49 501 L 49 376 L 58 376" fill="none" stroke="#8b99a9" stroke-width="1.4" marker-end="url(#arr)"/><line x1="175" y1="359" x2="175" y2="335" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="60" y="291" width="230" height="42" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/><text x="175" y="317" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">2. Feed Forward</text><line x1="175" y1="291" x2="175" y2="275" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="60" y="239" width="230" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="175" y="261" text-anchor="middle" fill="#b4c0cd" font-size="15">Add &amp; Norm</text><path d="M 175 347 L 49 347 L 49 256 L 58 256" fill="none" stroke="#8b99a9" stroke-width="1.4" marker-end="url(#arr)"/><path d="M 175 239 L 175 198 L 348 198 L 348 415 L 424 415 L 424 391" fill="none" stroke="#5cd6b8" stroke-width="1.9" marker-end="url(#arr-hi)"/><path d="M 348 415 L 478 415 L 478 391" fill="none" stroke="#5cd6b8" stroke-width="1.9" marker-end="url(#arr-hi)"/><text x="262" y="187" text-anchor="middle" fill="#5cd6b8" font-size="15">Encoder K, V</text><rect x="378" y="168" width="276" height="370" rx="10" fill="none" stroke="#425164" stroke-width="1.5" stroke-dasharray="6 5"/><text x="676" y="358" text-anchor="middle" fill="#b4c0cd" font-size="15" font-weight="600">N×</text><text x="515" y="52" text-anchor="middle" fill="#b4c0cd" font-size="15">Next-token probs</text><line x1="515" y1="72" x2="515" y2="58" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="73" width="230" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.6"/><text x="515" y="96" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">4. Softmax</text><line x1="515" y1="123" x2="515" y2="110" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="124" width="230" height="36" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.6"/><text x="515" y="147" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">5. Linear</text><line x1="515" y1="183" x2="515" y2="162" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="184" width="230" height="32" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="515" y="205" text-anchor="middle" fill="#b4c0cd" font-size="15">Add &amp; Norm</text><path d="M 515 279 L 642 279 L 642 200 L 632 200" fill="none" stroke="#8b99a9" stroke-width="1.4" marker-end="url(#arr)"/><line x1="515" y1="229" x2="515" y2="218" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="230" width="230" height="40" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/><text x="515" y="255" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">7. Feed Forward</text><line x1="515" y1="292" x2="515" y2="272" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="293" width="230" height="32" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="515" y="314" text-anchor="middle" fill="#b4c0cd" font-size="15">Add &amp; Norm</text><path d="M 555 415 L 642 415 L 642 309 L 632 309" fill="none" stroke="#8b99a9" stroke-width="1.4" marker-end="url(#arr)"/><line x1="515" y1="339" x2="515" y2="327" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="340" width="230" height="49" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="515" y="361" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">9. Multi-Head Attention</text><text x="515" y="380" text-anchor="middle" fill="#5cd6b8" font-size="15">(cross-attention)</text><text x="415" y="407" text-anchor="end" fill="#5cd6b8" font-size="15">K</text><text x="469" y="407" text-anchor="end" fill="#5cd6b8" font-size="15">V</text><path d="M 515 430 L 515 415 L 555 415 L 555 391" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><text x="565" y="407" text-anchor="start" fill="#b4c0cd" font-size="15">Q</text><rect x="400" y="430" width="230" height="32" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="515" y="451" text-anchor="middle" fill="#b4c0cd" font-size="15">Add &amp; Norm</text><line x1="515" y1="477" x2="515" y2="464" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><path d="M 515 530 L 642 530 L 642 446 L 632 446" fill="none" stroke="#8b99a9" stroke-width="1.4" marker-end="url(#arr)"/><rect x="400" y="478" width="230" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="515" y="499" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">1. Masked</text><text x="515" y="518" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">Multi-Head Attention</text><line x1="515" y1="544" x2="515" y2="528" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><circle cx="515" cy="557" r="13" fill="#1e2732" stroke="#8b99a9" stroke-width="1.6"/><text x="515" y="562" text-anchor="middle" fill="#e9eef4" font-size="17" font-weight="600">+</text><text x="615" y="562" text-anchor="middle" fill="#b4c0cd" font-size="15">Pos. Enc.</text><line x1="575" y1="557" x2="530" y2="557" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><line x1="515" y1="592" x2="515" y2="572" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><rect x="400" y="592" width="230" height="40" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.6"/><text x="515" y="617" text-anchor="middle" fill="#e9eef4" font-size="15">3. Output Embedding</text><line x1="515" y1="656" x2="515" y2="634" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><text x="515" y="674" text-anchor="middle" fill="#b4c0cd" font-size="15">Outputs (shifted right)</text></svg><figcaption>Vanilla Transformer architecture (Vaswani et al., 2017) with components numbered 1 to 9 to match past DA5006 labelling questions. Green outlines mark attention and probability blocks; amber outlines mark feed-forward and linear projection blocks.</figcaption></figure>

| # | Stack | Exact label | Role |
| :-: | :--- | :--- | :--- |
| 1 | Decoder | Masked Multi-Head Attention | Self-attention masking future tokens to $-\infty$ |
| 2 | Encoder | Feed Forward | Per-token two-layer MLP with ReLU |
| 3 | Decoder | Output Embedding | Embeds shifted-right (previous-step) target tokens |
| 4 | Decoder | Softmax | Converts logits to probabilities |
| 5 | Decoder | Linear | Projects $d_{\text{model}}$ to vocabulary size |
| 6 | Encoder | Input Embedding | Embeds source tokens |
| 7 | Decoder | Feed Forward | Same structure as block 2 |
| 8 | Encoder | Multi-Head Attention | Unmasked bidirectional self-attention |
| 9 | Decoder | Multi-Head Attention | Cross-attention ($K, V$ from encoder; $Q$ from block 1) |

Three labelling clues prevent common mistakes. First, block 1 uses a **causal mask**: entries above the diagonal of the score matrix are set to $-\infty$ before softmax, giving $e^{-\infty} = 0$ so token $t$ cannot peek at future tokens $t+1, t+2, \dots$. Second, block 9 is often called `Cross-Attention` in lectures, yet Figure 1 of Vaswani et al. (2017) prints `Multi-Head Attention`; both describe the same middle decoder block. Third, `Linear` (5) sits outside the repeated $N\times$ stack with no residual arrow around it, separating it from the `Feed Forward` blocks (2 and 7).

{{pyq:640653904312}}

## Vision Transformer: patches, token count, class token, and cost

Pixel-level self-attention explodes because cost scales as $N^2$. A Vision Transformer (ViT) splits an $H \times W \times C$ image into non-overlapping $P \times P$ patches and treats each patch as one token:

- **Token count:** $N = (H/P)(W/P)$. Channels $C$ do not multiply $N$.
- **Flattened patch length:** $P^2 C$.
- **Linear projection:** matrix $E \in \mathbb{R}^{(P^2 C) \times D}$ maps each patch to width $D$ (same as a stride-$P$, kernel-$P$ convolution).
- **Class token `[CLS]`:** one learnable vector prepended to give length $N + 1$, used for classification.
- **Positional embeddings:** learnable $E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$ added to all $N + 1$ tokens.

Exact ViT order: **Image patching $\to$ Linear projection of flattened patches $\to$ Class token $\to$ Positional embedding $\to$ Transformer encoder $\to$ Classification head**. Classification ViTs have no decoder. *(The September 2025 morning key marked linear projection (B) immediately before positional embeddings; the usual ViT order prepends `[CLS]` (C) first so it also receives a positional vector.)*

### How cost grows with patch size

Self-attention builds an $N \times N$ score matrix ($N^2$ entries). Halving $P$ multiplies $N$ by $2^2 = 4$ and $N^2$ by $2^4 = 16$. Relative to raw pixels ($P = 1$), patches of size $P$ shrink $N^2$ by $P^4$.

For a $224 \times 224 \times 3$ image:

| $P$ | Grid | $N$ | $N+1$ | $P^2 C$ | $N^2$ scores |
| :-: | :-: | :-: | :-: | :-: | :-: |
| $32$ | $7 \times 7$ | $49$ | $50$ | $3{,}072$ | $2{,}401$ |
| $16$ | $14 \times 14$ | $196$ | $197$ | $768$ | $38{,}416$ |
| $8$ | $28 \times 28$ | $784$ | $785$ | $192$ | $614{,}656$ |
| $1$ | $224 \times 224$ | $50{,}176$ | $50{,}177$ | $3$ | $2{,}517{,}630{,}976$ |

Halving $P$ from $16$ to $8$ makes $N^2$ **$16\times$ larger**; pixel-level attention is **$65{,}536\times$ larger** than $P = 16$.

:::trap Do not mix up $N$, $N^2$, and weight parameters
Exam questions sometimes loosely say "parameters" when they mean pairwise attention entries $N^2$. Keep all three counts separate. On a $128 \times 128 \times 3$ image with $P = 16$ patches: the token count is $N = (128/16)^2 = 64$, the flattened patch length is $P^2 C = 16^2 \times 3 = 768$, the pairwise attention matrix has $N^2 = 64^2 = 4{,}096$ entries, and the three bias-free projection matrices $W_Q, W_K, W_V$ at width $D = 768$ hold $3 \times 768^2 = 1{,}769{,}472$ learned weights.
:::

Unlike pyramidal CNNs, vanilla ViT is **isotropic**: every block keeps the same **resolution** ($N$), **channels** ($D$), heads, and parameter count (weights are still learned separately per block; hierarchical ViTs such as Swin merge patches and change resolution across stages). And Transformers are not limited to one label per image: segmentation models (SETR, SegFormer, Mask2Former) decode dense per-pixel masks.

{{pyq:6406531431346}}

{{pyq:640653821628}}

## Do not lose marks here

- **Linear softmax:** Wrong: $s_2 / (s_1 + s_2)$. Right: $e^{s_2} / \sum_m e^{s_m}$, with $e^0 = 1$.
- **Sigmoid vs softmax:** Wrong: sigmoid weights for $c_t$. Right: softmax so weights sum to $1$.
- **Missing $\sqrt{d_k}$:** Wrong: omitting scaling in Transformer attention. Right: divide by $\sqrt{d_k}$ unless the question defines unscaled $s_i = q^\top k_i$.
- **Row vs column projection:** Wrong: reading columns of $W_Q$ for row vector $x_i$. Right: $x_i W_Q$ reads rows.
- **Hard vs soft cost:** Wrong: hard attention always costs more at test time. Right: hard attention is harder to train (REINFORCE) and often cheaper at inference.
- **Residual vs recurrent:** Wrong: calling `Add & Norm` skip arrows recurrent. Right: vanilla Transformers have no recurrence.
- **Block labels:** Wrong: dropping `Masked` on block 1, or swapping `Linear` (5) with `Softmax` (4), or `Input` (6) with `Output` (3).
- **ViT patch count:** Wrong: multiplying $N$ by channels $C$. Right: $N = (H/P)(W/P)$; $C$ enters $P^2 C$.
- **ViT order:** Wrong: adding positional embeddings before linear projection. Right: project patches first, prepend `[CLS]`, then add $E_{\text{pos}}$.

## Two-minute recap

- Scaled dot-product attention is $\operatorname{softmax}(QK^\top / \sqrt{d_k})V$; dividing by $\sqrt{d_k}$ keeps score variance near $1$.
- Changing query $q_i$ with fixed $K, V$ changes attention weights and output $z_i$, never token count, dimensions, or layers.
- Soft (global) attention averages all locations differentiably; hard attention picks one discrete location (REINFORCE to train, cheaper at test time).
- Additive score: $v_a^\top \tanh(W_1 s_t + W_2 h_j)$; dot-product: $s_t^\top h_j$; general: $s_t^\top W_a h_j$.
- Self-attention gives $O(1)$ path length at $O(N^2)$ cost; multi-head runs $h$ subspaces in parallel; positional encoding adds order.
- Encoder: `Multi-Head Attention`, `Feed Forward`. Decoder: `Masked Multi-Head Attention`, cross-attention, `Feed Forward`, `Linear`, `Softmax`.
- ViT: $N = (H/P)(W/P)$ patches of length $P^2 C$, projected to $D$, prepend `[CLS]`, add $E_{\text{pos}}$, constant block shape; halving $P$ multiplies $N^2$ by $16$.

## Key terms

- **Query vector**: Vector a token uses to ask what information it wants from the sequence.
- **Key vector**: Vector each token offers so queries can score similarity against it.
- **Value vector**: Content vector summed using attention weights to form the output.
- **Scaled dot-product attention**: Softmax of query-key dot products divided by $\sqrt{d_k}$, multiplied by values.
- **Softmax**: Function that exponentiates scores into positive weights summing to $1$.
- **Context vector**: Attention-weighted sum of encoder hidden states at one decoder step.
- **Soft attention**: Differentiable attention averaging all locations with continuous weights.
- **Hard attention**: Non-differentiable attention picking a discrete location, trained with REINFORCE.
- **Global attention**: Encoder-decoder attention weighting all encoder time steps.
- **Additive attention**: Bahdanau score applying $\tanh$ to projected decoder and encoder states before dotting with $v_a$.
- **Self-attention**: Attention whose queries, keys, and values come from one sequence.
- **Cross-attention**: Attention whose queries come from one sequence and keys/values from another.
- **Multi-head attention**: Parallel scaled dot-product heads operating in separate learned subspaces.
- **Positional encoding**: Sinusoidal or learned vectors injected so a Transformer knows token order.
- **Masked multi-head attention**: Decoder self-attention masking future positions to $-\infty$ before softmax.
- **Vision Transformer (ViT)**: Encoder-only Transformer operating on linearly projected image patches.
- **Class token**: Learnable vector prepended to ViT patches whose final state represents the whole image.
- **Isotropic architecture**: Design where every ViT block keeps identical token count and embedding width.
