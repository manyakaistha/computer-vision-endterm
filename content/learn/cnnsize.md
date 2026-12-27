A convolutional neural network transforms a pixel grid through layers that change its height, width, and channels using learnable weights and multiplications. On the end term, this topic asks for output sizes, parameter counts, multiplication counts (MACs), depthwise-separable savings, and receptive fields. It also tests short conceptual facts behind those formulas, such as why weight sharing keeps weights fixed when an image grows.

:::pre You need
- Images and feature maps as 3D grids of height, width, and channels; see [the maths page](learn-foundations.html).
- Sliding a kernel across an image and taking a dot product at each stop; see [the maths page](learn-foundations.html).
- Matrix multiplication, layers, weights, and biases; see [the maths page](learn-foundations.html).
- Floor rounding: $\lfloor x \rfloor$ rounds down to the nearest integer (for example $\lfloor 23.5 \rfloor = 23$).
:::

## What gets asked

Window: the 5 end-term papers from May 2025 to May 2026 (May 2025 morning and afternoon are counted as separate papers).

| Question pattern | Papers | Total marks | Marks per part |
| :--- | :--- | :--- | :--- |
| Output size (conv or pooling) | 5 of 5 | 16 | 1 to 4 |
| Depthwise-separable counts | 2 of 5 | 8 | 4 |
| Standard conv params and MACs | 2 of 5 | 8 | 2 to 4 |
| Fully connected / MLP counts | 1 of 5 | 4 | 4 |
| Receptive field | 1 of 5 | 2 | 2 |

## Output size after convolution and pooling

Each stop of a sliding filter produces one output value. Counting valid stops along height and width gives the output feature-map size.

### Prerequisite: padding and stride on one row

Take a row of $W = 7$ pixels and a filter of width $K = 3$. With no padding ($P = 0$) and step size $S = 1$, valid starts are positions 1 to 5 (position 6 hangs past the edge). That gives $(7 - 3)/1 + 1 = 5$ outputs.

Add $P = 1$ zero pixel to both ends. The row becomes length $7 + 2(1) = 9$, giving $7$ outputs. Now set step size (**stride**) to $S = 2$. Starts land at 1, 3, 5, and 7, giving $\lfloor (7 + 2 - 3)/2 \rfloor + 1 = 4$ outputs.

### Output-size formula

For one axis (1D sequence or one side of a 2D map) with input length $N$, kernel width $K$, zero-padding $P$ per side, stride $S$, and dilation $d = 1$ (spacing between kernel elements; $d = 1$ means adjacent pixels):

$$O = \left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1$$

- $N$: input length ($H_{\text{in}}$ or $W_{\text{in}}$).
- $2P$: total padding added on both opposite sides.
- $K$: kernel width along that axis ($K_h$ or $K_w$).
- $S$: stride between consecutive stops.
- $\lfloor \cdot \rfloor$: **floor** function, rounding down before adding $1$.
- $+1$: counts the initial stop before any shift.

Apply this separately to height and width for non-square inputs or kernels. For a 1D conv with $W_{\text{in}} = 80$, $K = 5$, $P = 2$, $S = 2$: $\lfloor (80 + 4 - 5)/2 \rfloor + 1 = \lfloor 39.5 \rfloor + 1 = 40$. If dilation $d > 1$ is specified, replace $K$ by $d(K - 1) + 1$.

**Floor, never ceiling.** PyTorch and standard CNN libraries drop partial windows at the edge. Floor inside each division before adding $1$. Rounding $31.5$ up to $32$ before adding $1$ gives $33$ instead of $32$.

### Valid against same padding

**Valid padding** uses $P = 0$: only stops fully inside the input remain, shrinking size by $K - 1$ at $S = 1$.

**Same padding** (at $S = 1$) keeps output size equal to input size. For odd $K$: $P = (K - 1)/2$. On a $28 \times 28$ input with $S = 1$:
- Valid ($K = 3, P = 0$): $(28 - 3)/1 + 1 = 26 \times 26$.
- Same ($K = 3, P = 1$): $(28 + 2 - 3)/1 + 1 = 28 \times 28$.
- Same ($K = 5, P = 2$): $(28 + 4 - 5)/1 + 1 = 28 \times 28$.

With $S = 2$, pairing $P = (K - 1)/2$ halves even inputs: for $28 \times 28$, $K = 3, P = 1, S = 2$, $\lfloor (28 + 2 - 3)/2 \rfloor + 1 = 13 + 1 = 14$.

Common CNN configurations worth recognizing at a glance:

| Configuration | Effect on even $N$ | Example ($N = 224$) |
| :--- | :--- | :--- |
| $K = 3, P = 1, S = 1$ | Preserves size ($N$) | $224 \to 224$ |
| $K = 5, P = 2, S = 1$ | Preserves size ($N$) | $224 \to 224$ |
| $K = 7, P = 3, S = 2$ | Halves size ($N / 2$) | $224 \to 112$ |
| Pool $K = 2, P = 0, S = 2$ | Halves size ($N / 2$) | $224 \to 112$ |

### Two layers in a row and pooling

Feed layer 1's integer output into layer 2 and floor each layer separately. A **pooling layer** (max or average, typically $P = 0, S = K$) uses the exact same formula, keeps channel count unchanged, and has **0 trainable parameters**.

### Worked examples

**Non-square input:** $30 \times 20$, $K = (3, 5)$, $P = (1, 0)$, $S = (1, 2)$.
- Height: $\lfloor (30 + 2 - 3)/1 \rfloor + 1 = 30$.
- Width: $\lfloor (20 + 0 - 5)/2 \rfloor + 1 = \lfloor 7.5 \rfloor + 1 = 8$. Result: $30 \times 8$.

**Conv then pool:** $50 \times 50$ into $5 \times 5$ conv ($P = 1, S = 2$), then $2 \times 2$ max pool ($P = 0, S = 2$).
- After conv: $\lfloor (50 + 2 - 5)/2 \rfloor + 1 = \lfloor 23.5 \rfloor + 1 = 24$.
- After pool: $\lfloor (24 + 0 - 2)/2 \rfloor + 1 = 11 + 1 = 12$. Result: $12 \times 12$.

**Two identical convs:** $45 \times 45$, two layers of $K = 4, P = 1, S = 2$.
- Layer 1: $\lfloor (45 + 2 - 4)/2 \rfloor + 1 = \lfloor 21.5 \rfloor + 1 = 22$.
- Layer 2: $\lfloor (22 + 2 - 4)/2 \rfloor + 1 = \lfloor 10.0 \rfloor + 1 = 11$. Result: $11 \times 11$.

:::note Disputed May 2025 key
The May 2025 morning key marked `100` for two successive $6 \times 6$ convs ($P = 1, S = 2$) on a $64 \times 64$ input; the floor formula applied twice gives `31`, then `14`.
:::

{{pyq:6406532136836}}

{{pyq:6406531431371}}

:::key Channels do not enter output size
Neither $C_{\text{in}}$ nor $C_{\text{out}}$ affects spatial height or width. The output tensor has shape $H_{\text{out}} \times W_{\text{out}} \times C_{\text{out}}$, where $C_{\text{out}}$ is the filter count.
:::

## Trainable parameters with and without bias

In a standard 2D conv layer, each output channel uses one 3D filter of shape $K_h \times K_w \times C_{\text{in}}$ that spans **all** input channels. The same weights slide across every spatial stop. This pair of **local receptive field** and **weight sharing** drives CNN parameter efficiency.

Because weights are shared across space, $H$, $W$, $S$, and $P$ never enter the parameter count. Doubling both $H$ and $W$ (with same padding, stride 1) leaves weights unchanged while quadrupling activations and MACs.

### Formulas

For kernel $K_h \times K_w$, $C_{\text{in}}$ input channels, and $C_{\text{out}}$ output channels:

$$\text{Params}_{\text{no bias}} = K_h \cdot K_w \cdot C_{\text{in}} \cdot C_{\text{out}}$$

$$\text{Params}_{\text{with bias}} = (K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$$

For a 1D conv, replace $K_h \cdot K_w$ with $K$: for $K = 3, C_{\text{in}} = 10, C_{\text{out}} = 20$, that gives $600$ weights ($620$ with bias). ReLU, pooling, global average pooling (averaging each spatial map to one value), and flattening have **0 trainable parameters**. CNNs still use nonlinearities such as ReLU, do not always require pooling (strided convolutions also shrink maps), and deep CNNs still face vanishing or exploding gradients without skip connections or normalization.

**Bias convention:** ignore bias when a prompt says "ignore bias" or asks for "weights". When it mentions "one bias per output channel", add $+C_{\text{out}}$ (never one bias per pixel).

### Worked example

A $5 \times 5$ conv maps $C_{\text{in}} = 8$ to $C_{\text{out}} = 24$.
1. Weights per filter: $5 \times 5 \times 8 = 200$.
2. Total without bias: $200 \times 24 = 4{,}800$.
3. Biases: $24$. Total with bias: $4{,}824$.

If the input grows from $40 \times 40$ to $80 \times 80$ (same padding, stride 1), weights stay $4{,}800$ ($4{,}824$ with bias), while MACs quadruple from $7{,}680{,}000$ to $30{,}720{,}000$.

{{pyq:6406532136826}}

## Multiplications, MACs, and FLOPs

Parameter count measures weight memory. Compute cost counts arithmetic operations per forward pass. One **MAC** (multiply-accumulate) is one fused $a \leftarrow a + w \cdot x$ step. Each output scalar takes one dot product of size $K_h \cdot K_w \cdot C_{\text{in}}$.

$$\text{MACs} = H_{\text{out}} \cdot W_{\text{out}} \cdot C_{\text{out}} \cdot (K_h \cdot K_w \cdot C_{\text{in}}) = H_{\text{out}} \cdot W_{\text{out}} \cdot \text{Params}_{\text{no bias}}$$

In the exam's square MobileNet notation (output side $D_f$, input channels $M$, output channels $N$, kernel $k$):

$$\text{MACs} = D_f^2 \cdot M \cdot N \cdot k^2$$

**Convention:** course papers count **MACs** (multiplications). Counting 1 multiply and 1 add separately as **2 FLOPs** doubles the number. For a single-channel $5 \times 5$ filter producing a $15 \times 15$ output, MACs equal $15 \times 15 \times 25 = 5{,}625$ (not $225 \times 49 = 11{,}025$). Notice that **output** size $H_{\text{out}} \times W_{\text{out}}$ enters the formula, so stride 2 cuts MACs by $4\times$ compared to stride 1.

### Worked example

Input $20 \times 20 \times 24$, $3 \times 3$ kernel, stride 1, same padding, output $20 \times 20 \times 48$, ignore bias.
1. Dot product per output value: $3 \times 3 \times 24 = 216$ MACs.
2. Output entries: $20 \times 20 \times 48 = 19{,}200$.
3. Total MACs: $19{,}200 \times 216 = 4{,}147{,}200$ (matches $20^2 \times 10{,}368$). Under 2 FLOPs per MAC, this doubles to $8{,}294{,}400$.

### How parameters and MACs scale when one setting changes

Conceptual questions often ask what happens to weights or compute when a single dimension changes while the rest stay fixed:

| Change made | Effect on conv weights | Effect on MACs (approx.) |
| :--- | :--- | :--- |
| Double input $H$ and $W$ (same pad) | Unchanged ($1\times$) | Quadruples ($4\times$) |
| Double input channels $C_{\text{in}}$ | Doubles ($2\times$) | Doubles ($2\times$) |
| Double output channels $C_{\text{out}}$ | Doubles ($2\times$) | Doubles ($2\times$) |
| Increase stride from $1$ to $2$ | Unchanged ($1\times$) | Drops by $4\times$ |
| Double kernel side $K_h$ and $K_w$ | Quadruples ($4\times$) | Quadruples ($4\times$) |

{{pyq:6406532194399}}

## Fully connected layers and MLP counts

A **fully connected** (dense) layer drops locality and weight sharing: every input connects to every output with its own weight. Flattening a $100 \times 100 \times 3$ image ($30{,}000$ values) into $100$ dense units needs $3{,}000{,}000$ weights, versus $3 \times 3 \times 3 \times 100 = 2{,}700$ for a $3 \times 3$ conv layer ($1{,}111\times$ fewer).

For one layer from $n_{\text{in}}$ to $n_{\text{out}}$:

$$\text{Weights}_{\text{no bias}} = n_{\text{in}} \cdot n_{\text{out}}, \qquad \text{Params}_{\text{with bias}} = (n_{\text{in}} + 1) \cdot n_{\text{out}}$$

For an MLP $n_0 \to n_1 \to \dots \to n_L$, compute each **adjacent pair** and add them:

$$\text{Total weights (no bias)} = \sum_{l=1}^{L} n_{l-1} \cdot n_l$$

Never multiply all layer widths together. With bias, add $\sum_{l=1}^L n_l$ (not $n_0$).

### Worked example

An MLP maps $256 \to 128 \to 64 \to 4$.
- $256 \times 128 = 32{,}768$ ($+128$ biases).
- $128 \times 64 = 8{,}192$ ($+64$ biases).
- $64 \times 4 = 256$ ($+4$ biases).
- Total without bias: $32{,}768 + 8{,}192 + 256 = 41{,}216$.
- Total with bias: $41{,}216 + 196 = 41{,}412$.

(Multiplying all four sizes gives $8{,}388{,}608$, which is wrong.)

{{pyq:6406532136837}}

## Depthwise-separable convolutions and the saving ratio

A standard convolution filters space ($k \times k$) and mixes channels ($M \to N$) in one step. A **depthwise-separable convolution** splits this into two cheaper layers:
1. **Depthwise:** one $k \times k$ filter per input channel, with no channel mixing. Output keeps $M$ channels (never $N$).
2. **Pointwise:** $N$ filters of shape $1 \times 1 \times M$ that mix all $M$ channels into $N$ output channels.

<figure><svg viewBox="0 0 700 356" role="img" aria-label="Comparison of standard 2D convolution and depthwise-separable convolution tensor shapes for a 28 by 28 by 20 input producing 28 by 28 by 40 output with kernel size 3">
<defs>
<marker id="arw" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M1 1 L9 5 L1 9 z" fill="#8b99a9"/></marker>
</defs>
<text x="20" y="30" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Standard convolution</text>
<text x="680" y="30" text-anchor="end" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">3×3×20×40 = 7,200 weights</text>
<rect x="34" y="54" width="70" height="70" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="27" y="61" width="70" height="70" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="20" y="68" width="70" height="70" rx="4" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/>
<text x="55" y="101" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15" font-weight="600">28×28</text>
<text x="55" y="121" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">M = 20</text>
<line x1="114" y1="96" x2="184" y2="96" stroke="#8b99a9" stroke-width="2" marker-end="url(#arw)"/>
<rect x="212" y="52" width="166" height="68" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/>
<rect x="204" y="60" width="166" height="68" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/>
<rect x="196" y="68" width="166" height="68" rx="6" fill="#112925" stroke="#5cd6b8" stroke-width="1.8"/>
<text x="279" y="96" text-anchor="middle" fill="#5cd6b8" font-family="system-ui,sans-serif" font-size="15" font-weight="700">N = 40 filters</text>
<text x="279" y="118" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15">each 3×3×20</text>
<line x1="392" y1="96" x2="462" y2="96" stroke="#8b99a9" stroke-width="2" marker-end="url(#arw)"/>
<rect x="494" y="50" width="84" height="72" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="486" y="58" width="84" height="72" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="478" y="66" width="84" height="72" rx="4" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/>
<text x="520" y="99" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15" font-weight="600">28×28</text>
<text x="520" y="119" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">N = 40</text>
<text x="632" y="96" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">Spatial +</text>
<text x="632" y="116" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">channel mix</text>
<line x1="20" y1="164" x2="680" y2="164" stroke="#2b3643" stroke-width="1.5"/>
<text x="20" y="196" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Depthwise-separable convolution</text>
<text x="680" y="196" text-anchor="end" fill="#5cd6b8" font-family="system-ui,sans-serif" font-size="15" font-weight="600">180 + 800 = 980 weights (7.35× fewer)</text>
<rect x="30" y="220" width="66" height="66" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="25" y="225" width="66" height="66" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="20" y="230" width="66" height="66" rx="4" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/>
<text x="53" y="261" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15" font-weight="600">28×28</text>
<text x="53" y="280" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">M = 20</text>
<line x1="102" y1="260" x2="128" y2="260" stroke="#8b99a9" stroke-width="2" marker-end="url(#arw)"/>
<rect x="134" y="218" width="122" height="84" rx="6" fill="#112925" stroke="#5cd6b8" stroke-width="1.8"/>
<text x="195" y="244" text-anchor="middle" fill="#5cd6b8" font-family="system-ui,sans-serif" font-size="15" font-weight="700">1. Depthwise</text>
<text x="195" y="266" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15">20 of 3×3×1</text>
<text x="195" y="288" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">180 weights</text>
<line x1="262" y1="260" x2="288" y2="260" stroke="#8b99a9" stroke-width="2" marker-end="url(#arw)"/>
<rect x="304" y="220" width="66" height="66" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="299" y="225" width="66" height="66" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="294" y="230" width="66" height="66" rx="4" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/>
<text x="327" y="261" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15" font-weight="600">28×28</text>
<text x="327" y="280" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">M = 20</text>
<line x1="376" y1="260" x2="402" y2="260" stroke="#8b99a9" stroke-width="2" marker-end="url(#arw)"/>
<rect x="408" y="218" width="128" height="84" rx="6" fill="#2b2416" stroke="#f2c57c" stroke-width="1.8"/>
<text x="472" y="244" text-anchor="middle" fill="#f2c57c" font-family="system-ui,sans-serif" font-size="15" font-weight="700">2. Pointwise</text>
<text x="472" y="266" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15">40 of 1×1×20</text>
<text x="472" y="288" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">800 weights</text>
<line x1="542" y1="260" x2="568" y2="260" stroke="#8b99a9" stroke-width="2" marker-end="url(#arw)"/>
<rect x="590" y="218" width="84" height="68" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="582" y="224" width="84" height="68" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="574" y="230" width="84" height="68" rx="4" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/>
<text x="616" y="261" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15" font-weight="600">28×28</text>
<text x="616" y="280" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">N = 40</text>
<text x="195" y="330" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">spatial only, no mix</text>
<text x="472" y="330" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">channel mix only</text>
</svg><figcaption>Standard convolution applies 40 full $3 \times 3 \times 20$ filters at once. Depthwise-separable convolution splits that into 20 single-channel $3 \times 3$ filters followed by 40 pointwise $1 \times 1 \times 20$ filters, cutting weights from $7{,}200$ to $980$ (and MACs by $7.35\times$, from $5{,}644{,}800$ to $768{,}320$, ignoring bias).</figcaption></figure>

### Formulas and saving ratio (no bias)

Assume spatial size $D_f \times D_f$, input channels $M$, output channels $N$, and square kernel $k$:

| Stage | Params (no bias) | MACs |
| :--- | :--- | :--- |
| Standard | $k^2 M N$ | $D_f^2 k^2 M N$ |
| Depthwise only | $k^2 M$ | $D_f^2 k^2 M$ |
| Pointwise only | $M N$ | $D_f^2 M N$ |
| Full block | $k^2 M + M N$ | $D_f^2 (k^2 M + M N)$ |

With biases, add $M$ to depthwise and $N$ to pointwise. Dividing the full block by standard convolution cancels $D_f^2$ and $M$:

$$\frac{\text{Cost}_{\text{DS}}}{\text{Cost}_{\text{Std}}} = \frac{D_f^2 (k^2 M + M N)}{D_f^2 k^2 M N} = \frac{k^2 + N}{k^2 N} = \frac{1}{N} + \frac{1}{k^2}$$

The same ratio holds for no-bias weights. Notice that larger kernels save far more compute than smaller ones because the $1/k^2$ term shrinks fast:

| Kernel $k \times k$ ($N = 100$) | $1/N + 1/k^2$ | Fraction of standard cost | Reduction factor |
| :--- | :--- | :--- | :--- |
| $3 \times 3$ | $0.0100 + 0.1111$ | $0.1211$ | $8.26\times$ |
| $5 \times 5$ | $0.0100 + 0.0400$ | $0.0500$ | $20.00\times$ |
| $7 \times 7$ | $0.0100 + 0.0204$ | $0.0304$ | $32.89\times$ |

Because the depthwise step is already tiny, the pointwise $1 \times 1$ stage dominates both weights and MACs in a real MobileNet block.

### Worked example

Input $28 \times 28 \times 20$ ($D_f^2 = 784$), output $28 \times 28 \times 40$, $k = 3$, ignore bias.
- Standard: $9 \times 20 \times 40 = 7{,}200$ weights; $784 \times 7{,}200 = 5{,}644{,}800$ MACs.
- Depthwise: $9 \times 20 = 180$ weights; $784 \times 180 = 141{,}120$ MACs.
- Pointwise: $20 \times 40 = 800$ weights; $784 \times 800 = 627{,}200$ MACs.
- Total DS: $980$ weights and $768{,}320$ MACs. Ratio: $980/7{,}200 = 0.1361$, matching $1/40 + 1/9$ ($7.35\times$ saving).

Multi-blank quiz items often split depthwise and pointwise into separate blanks, so read carefully and enter only the requested stage.

{{pyq:6406532136838}}

{{pyq:6406531815754}}

{{widget:conv}}

## One-by-one convolutions and bottleneck blocks

A **$1 \times 1$ convolution** sets $K_h = K_w = 1$. It spans one pixel across all $M$ input channels and ignores neighbouring pixels, acting like the exact same dense layer applied at every spatial location. With stride $1$ and padding $0$, spatial size stays unchanged, no-bias weights equal $M N$ ($(M + 1)N$ with bias), and MACs equal $H_{\text{out}} W_{\text{out}} M N$.

You can use a $1 \times 1$ convolution in three ways:
- **Reduce channels ($N < M$):** compress a thick feature map before an expensive $3 \times 3$ or $5 \times 5$ convolution.
- **Expand channels ($N > M$):** project features back up to match a later layer or residual skip connection.
- **Remix at the same depth ($N = M$):** combine information across channels and apply another activation (such as ReLU) for extra nonlinearity without shrinking height or width.

**Worked example (bottleneck):** Map $28 \times 28 \times 128 \to 28 \times 28 \times 128$ (same padding, stride $1$, ignore bias).
- Direct $3 \times 3$: $9 \times 128 \times 128 = 147{,}456$ weights; $784 \times 147{,}456 = 115{,}605{,}504$ MACs.
- Bottleneck $128 \xrightarrow{1 \times 1} 32 \xrightarrow{3 \times 3} 32 \xrightarrow{1 \times 1} 128$: $(128 \times 32) + (9 \times 32 \times 32) + (32 \times 128) = 4{,}096 + 9{,}216 + 4{,}096 = 17{,}408$ weights; $784 \times 17{,}408 = 13{,}647{,}872$ MACs.

The bottleneck cuts both weights and MACs by $8.47\times$. In ResNet questions, read whether a $1 \times 1$ projection shortcut (used when input and output channel counts differ) should be excluded from the total. Also note that BatchNorm (batch normalization) parameters and biases are excluded whenever the prompt asks only for convolution weights.

## Receptive field layer by layer

The **receptive field** $r_l$ is the side length of the original input patch that can influence one neuron in layer $l$. Stacking stride-1 convs still expands $r_l$ because each layer combines neighbouring units whose own windows already reach outward.

Start at the input ($r_0 = 1$, **jump** $j_0 = 1$, where $j_l$ is cumulative stride in input pixels). For layer $l$ with kernel $k_l$ and stride $s_l$ (dilation $d = 1$):

$$r_l = r_{l-1} + (k_l - 1) \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot s_l$$

Notice: $s_l$ scales $j_l$ for the **next** layer, never $r_l$ at the current layer. Padding, $C_{\text{in}}$, and $C_{\text{out}}$ never affect $r_l$ or $j_l$. For dilation $d > 1$, replace $(k_l - 1)$ with $d(k_l - 1)$.

Three stacked $3 \times 3$ stride-1 layers grow $r$ from $1 \to 3 \to 5 \to 7$, matching one $7 \times 7$ layer using $3 \times 9 = 27$ weights per channel pair instead of $49$.

### Worked example

Track $r$ and $j$ through Conv($3 \times 3, s = 1$), MaxPool($2 \times 2, s = 2$), Conv($3 \times 3, s = 1$), and Conv($3 \times 3, s = 2$):

| Layer | Operation | Entering $j_{l-1}$ | Update $r_l$ | New $j_l$ |
| :--- | :--- | :--- | :--- | :--- |
| 0 | Input | n/a | $1$ | $1$ |
| 1 | Conv $3 \times 3, s=1$ | $1$ | $1 + 2 \cdot 1 = 3$ | $1$ |
| 2 | Pool $2 \times 2, s=2$ | $1$ | $3 + 1 \cdot 1 = 4$ | $2$ |
| 3 | Conv $3 \times 3, s=1$ | $2$ | $4 + 2 \cdot 2 = 8$ | $2$ |
| 4 | Conv $3 \times 3, s=2$ | $2$ | $8 + 2 \cdot 2 = 12$ | $4$ |

A unit after layer 4 sees a $12 \times 12$ patch of the original input image. Notice the jump effect: Layer 3 has the same $3 \times 3$ kernel as Layer 1, yet it widens the receptive field by $4$ pixels instead of $2$ because the pooling layer before it doubled $j$ from $1$ to $2$.

The same rule explains why increasing stride does not require removing nonlinearities or forcing global averaging. Each local layer composes earlier local neighbourhoods into a wider effective view of the image.

{{pyq:6406532136827}}

{{pyq:6406531130641}}

{{widget:receptive}}

## Do not lose marks here

:::trap Common exam traps
- **Using $P$ instead of $2P$:** on $44 \times 44, K = 4, P = 1, S = 2$, $2P$ gives $22$; $P$ wrongly gives $21$.
- **Forgetting $+1$:** on $28 \times 28, K = 3, P = 0, S = 1$, output is $26$, not $25$.
- **Ceiling instead of floor:** $\lfloor 21.5 \rfloor + 1 = 22$, never $23$. Floor inside each stacked layer.
- **Spatial size inside conv weights:** doubling $40 \times 40$ to $80 \times 80$ quadruples MACs; weights stay fixed.
- **Bias errors:** add $C_{\text{out}}$ when bias is included (never one per pixel); add $0$ when told to ignore bias.
- **MACs vs FLOPs:** exam uses MACs ($D_f^2 M N k^2$). Do not double to FLOPs unless asked.
- **Depthwise multiplied by $N$:** depthwise has $k^2 M$ weights, not $k^2 M N$.
- **Multiplying all MLP layers:** $256 \to 128 \to 64 \to 4$ sums adjacent pairs ($41{,}216$), never $8{,}388{,}608$.
- **Current stride in $r_l$:** use previous jump $j_{l-1}$, not $j_l$. Channels and padding never change $r_l$.
:::

## Two-minute recap

- Output size (1D, 2D conv, or pool): $O = \lfloor (N + 2P - K)/S \rfloor + 1$, floored per layer.
- Valid padding is $P = 0$; same padding at $S = 1$ is $(K - 1)/2$ for odd $K$.
- Conv params: $K_h K_w C_{\text{in}} C_{\text{out}}$ (no bias); $+C_{\text{out}}$ (with bias). Independent of $H, W$.
- MACs: $H_{\text{out}} W_{\text{out}} \times \text{Params}_{\text{no bias}}$; uses output spatial size.
- MLP weights: $\sum n_{l-1} n_l$ (add $\sum_{l=1}^L n_l$ with bias).
- Depthwise-separable: depthwise $k^2 M$ plus pointwise $M N$; MACs multiply both by $D_f^2$.
- Saving ratio over standard conv: $1/N + 1/k^2$.
- A $1 \times 1$ conv mixes channels per pixel ($M N$ weights) and builds bottleneck blocks.
- Receptive field from $r_0 = 1, j_0 = 1$: $r_l = r_{l-1} + (k_l - 1) j_{l-1}$, then $j_l = j_{l-1} s_l$.

## Key terms

- **Convolution output size**: Height or width of the feature map produced by sliding a kernel with given padding and stride.
- **Padding**: Zero-valued border pixels added on each side of an input before convolution or pooling.
- **Valid padding**: Convolution with $P = 0$, keeping only placements fully inside the input.
- **Same padding**: Padding that keeps stride-1 output size equal to input size, $(K - 1)/2$ for odd $K$.
- **Stride**: Step size in pixels between consecutive kernel or pooling placements.
- **Floor function**: The rounding operation $\lfloor x \rfloor$ that maps a number down to the nearest integer.
- **Pooling layer**: A parameter-free layer such as max or average pooling that summarizes local windows.
- **Weight sharing**: Reusing identical kernel weights across all spatial positions so weight count ignores image size.
- **Local receptive field**: Connecting each neuron only to a small spatial patch of the layer below.
- **Bias term**: One learnable offset per output channel or dense neuron added to the weighted sum.
- **Multiply-accumulate (MAC)**: One fused multiply-and-add operation used as the MobileNet compute unit.
- **Depthwise convolution**: A spatial-only convolution applying one $k \times k$ filter per input channel independently.
- **Pointwise convolution**: A $1 \times 1$ convolution that mixes all input channels into each output channel per pixel.
- **Depthwise-separable convolution**: A depthwise layer followed by a $1 \times 1$ pointwise layer, cutting cost by $1/N + 1/k^2$.
- **Bottleneck block**: A $1 \times 1$ compress, narrow $3 \times 3$ conv, and $1 \times 1$ expand sequence that lowers compute.
- **Receptive field**: Side length of the original input patch that can influence one neuron at a given layer.
- **Jump**: Cumulative stride $j_l$ measuring input-pixel spacing between adjacent neurons in layer $l$.
