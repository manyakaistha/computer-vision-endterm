This page teaches the maths and computing basics that every Deep Learning for Computer Vision (DA5006) end-term paper assumes. The exam mixes concept checks with one-step hand calculations across images, networks, attention, and generative models. Read sections in order, or jump to one linked from another lesson.

:::pre You need
- **School arithmetic**: addition, multiplication, fractions, powers, square roots, and order of operations.
- **Python indexing**: lists start at `0`, so `a[1][2]` reads row `1`, column `2`.
- **Scientific calculator**: $e^x$, $\ln$ (natural log), square root, and rounding.
:::

## An image as a grid of numbers

An image is a grid of numbers where each dot, called a **pixel**, stores brightness. Height $H$ counts rows top to bottom. Width $W$ counts columns left to right. **Channels** $C$ count values per pixel: grayscale has $C = 1$, and RGB colour has $C = 3$ (red, green, blue).

Standard images store each channel as an **8-bit unsigned integer** (`uint8`), holding whole numbers from $0$ (black) to $255$ (full brightness).

Two array orders appear:
- **$H \times W \times C$ (channel-last)**: NumPy, OpenCV, and Matplotlib.
- **$C \times H \times W$ (channel-first)**: PyTorch. A batch of $B$ images is $B \times C \times H \times W$.

Matrix indexing $(r, c)$ or $(i, j)$ puts **row first** (down) and **column second** (right). Cartesian $(x, y)$ puts $x$ **across** (column) and $y$ **down** (row) from top-left $(0, 0)$.

**Worked example.** Take this $3 \times 4$ grayscale image ($H = 3, W = 4, C = 1$):

$$I = \begin{bmatrix} 10 & 40 & 80 & 120 \\ 30 & 60 & 90 & 150 \\ 50 & 70 & 110 & 200 \end{bmatrix}$$

With 0-based indexing, row $r = 1$, column $c = 2$ gives $I[1, 2] = 90$, which is Cartesian $(x, y) = (2, 1)$. As an RGB image, its shape is `(3, 4, 3)` in NumPy and `(3, 3, 4)` in PyTorch; both hold $3 \times 4 \times 3 = 36$ numbers.

:::trap Indexing convention
Check if a question starts at `(0, 0)` (Python) or `(1, 1)` (maths). Under 1-based indexing above, `(2, 2)` is $60$, not $110$ (which is 0-based `I[2, 2]`).
:::

**Used on:** [image filtering](learn-filtering.html), [CNN sizes](learn-cnnsize.html).

## Vectors, dot product, length, and cosine similarity

A **vector** is an ordered list of numbers, such as patch pixels or an embedding. The **dot product** of two equal-length vectors multiplies matching entries and sums them:

$$a \cdot b = \sum_{i=1}^{d} a_i b_i$$

The **length** ($L_2$ norm) is $\lVert a \rVert = \sqrt{\sum_{i=1}^{d} a_i^2}$. A **unit vector** has length $1$; divide each entry by $\lVert a \rVert$ to normalize.

**Cosine similarity** compares direction while ignoring length:

$$\cos(\theta) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

It ranges from $-1$ (opposite) through $0$ (perpendicular) to $+1$ (same direction). The raw dot product equals cosine similarity **only** when both vectors are unit length.

**Worked example.** Let $a = [3, 4]$ and $b = [5, 12]$.

1. Dot product: $a \cdot b = (3)(5) + (4)(12) = 15 + 48 = 63$.
2. Lengths: $\lVert a \rVert = \sqrt{9 + 16} = 5$ and $\lVert b \rVert = \sqrt{25 + 144} = 13$.
3. Cosine similarity: $\cos(\theta) = 63 / (5 \times 13) = 63 / 65 \approx 0.9692$ (about $14.25^\circ$ apart).
4. Unit check: $\hat{a} = [0.6, 0.8]$ and $\hat{b} \approx [0.3846, 0.9231]$ have dot product $0.9692$.

**Used on:** [attention](learn-attention.html), [self-supervised learning](learn-ssl.html).

## Matrix multiplication, shapes, transpose, and outer product

A **matrix** has shape $(\text{rows}, \text{columns})$. Multiply $C = AB$ only when inner dimensions match: $(m, k)$ times $(k, n)$ yields $(m, n)$. Generally $AB \neq BA$. Entry $C_{ij}$ is the dot product of **row $i$ of $A$** with **column $j$ of $B$**:

$$C_{ij} = \sum_{t=1}^{k} A_{it} B_{tj}$$

The **transpose** $A^\top$ swaps rows and columns, turning $(m, k)$ into $(k, m)$.

Two special products matter often:
- **Row vector times matrix ($xW$)**: $(1, k)$ times $(k, n)$ weights the **rows** of $W$. A one-hot row like $[1, 0, 0]$ picks the first row (row `0` in Python, row `1` in maths). (By contrast, $Wx$ weights columns.)
- **Outer product ($uv^\top$)**: column $(m, 1)$ times row $(1, n)$ gives an $(m, n)$ matrix with entries $u_i v_j$.

**Worked example.** Let $A = \begin{bmatrix} 1 & 2 & 0 \\ 3 & -1 & 4 \end{bmatrix}$ and $B = \begin{bmatrix} 2 & 1 \\ 0 & 3 \\ -1 & 2 \end{bmatrix}$.

Shapes $(2, 3)$ and $(3, 2)$ give $C$ of shape $(2, 2)$:
- $C_{11} = 1(2) + 2(0) + 0(-1) = 2$, $C_{12} = 1(1) + 2(3) + 0(2) = 7$
- $C_{21} = 3(2) + (-1)(0) + 4(-1) = 2$, $C_{22} = 3(1) + (-1)(3) + 4(2) = 8$

So $C = \begin{bmatrix} 2 & 7 \\ 2 & 8 \end{bmatrix}$ and $A^\top = \begin{bmatrix} 1 & 3 \\ 2 & -1 \\ 0 & 4 \end{bmatrix}$. For row $x = [1, 0, 2]$, $xB = 1[2, 1] + 2[-1, 2] = [0, 5]$.

For $u = [1, 2, 1]^\top$ and $v^\top = [1, 0, -1]$, the outer product is:

$$u v^\top = \begin{bmatrix} 1 & 0 & -1 \\ 2 & 0 & -2 \\ 1 & 0 & -1 \end{bmatrix}$$

**Used on:** [attention](learn-attention.html), [image filtering](learn-filtering.html) (separable filters).

## Sliding a kernel over a grid

A **kernel** (filter) is a small weight grid that slides over an image. At each stop, multiply overlapping entries element by element and sum into one output pixel. With padding $P$ (border pixels on **each** side, $2P$ total) and stride $S$ (step size), a $K \times K$ kernel on an $N \times N$ image outputs size $\left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1$.

**Worked example.** Slide $K = \begin{bmatrix} 1 & -1 \\ 2 & 0 \end{bmatrix}$ over the $4 \times 4$ grid in Figure 1 with $P = 0, S = 1$. Output size is $4 - 2 + 1 = 3$. At top-left `(0, 0)`, the patch is $\begin{bmatrix} 1 & 2 \\ 4 & 1 \end{bmatrix}$, giving $(1)(1) + (2)(-1) + (4)(2) + (1)(0) = 7$. One step right, `(0, 1)` gives $(2)(1) + (0)(-1) + (1)(2) + (2)(0) = 4$.

<figure>
<svg viewBox="0 0 700 250" role="img" aria-label="A 2 by 2 kernel sliding over the top-left patch of a 4 by 4 input grid to produce the first entry 7 of a 3 by 3 output grid">
<text x="146" y="34" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Input grid (4 × 4)</text>
<rect x="50" y="48" width="192" height="176" fill="#1e2732" stroke="#425164" stroke-width="2" rx="4"/>
<rect x="50" y="48" width="96" height="88" fill="#5cd6b8" fill-opacity="0.16" stroke="#5cd6b8" stroke-width="3" rx="3"/>
<g stroke="#425164" stroke-width="1"><line x1="98" y1="48" x2="98" y2="224"/><line x1="146" y1="48" x2="146" y2="224"/><line x1="194" y1="48" x2="194" y2="224"/><line x1="50" y1="92" x2="242" y2="92"/><line x1="50" y1="136" x2="242" y2="136"/><line x1="50" y1="180" x2="242" y2="180"/></g>
<g font-family="ui-monospace, monospace" font-size="16" text-anchor="middle" dominant-baseline="central">
<text x="74" y="70" fill="#e9eef4" font-weight="700">1</text><text x="122" y="70" fill="#e9eef4" font-weight="700">2</text><text x="170" y="70" fill="#b4c0cd">0</text><text x="218" y="70" fill="#b4c0cd">3</text>
<text x="74" y="114" fill="#e9eef4" font-weight="700">4</text><text x="122" y="114" fill="#e9eef4" font-weight="700">1</text><text x="170" y="114" fill="#b4c0cd">2</text><text x="218" y="114" fill="#b4c0cd">1</text>
<text x="74" y="158" fill="#b4c0cd">0</text><text x="122" y="158" fill="#b4c0cd">3</text><text x="170" y="158" fill="#b4c0cd">1</text><text x="218" y="158" fill="#b4c0cd">2</text>
<text x="74" y="202" fill="#b4c0cd">2</text><text x="122" y="202" fill="#b4c0cd">0</text><text x="170" y="202" fill="#b4c0cd">4</text><text x="218" y="202" fill="#b4c0cd">1</text>
</g>
<text x="274" y="138" text-anchor="middle" dominant-baseline="central" fill="#8b99a9" font-family="system-ui, sans-serif" font-size="24">×</text>
<text x="354" y="76" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Kernel (2 × 2)</text>
<rect x="306" y="92" width="96" height="88" fill="#1e2732" stroke="#f2c57c" stroke-width="2.5" rx="4"/>
<g stroke="#425164" stroke-width="1"><line x1="354" y1="92" x2="354" y2="180"/><line x1="306" y1="136" x2="402" y2="136"/></g>
<g font-family="ui-monospace, monospace" font-size="16" text-anchor="middle" dominant-baseline="central" fill="#f2c57c" font-weight="700"><text x="330" y="114">1</text><text x="378" y="114">-1</text><text x="330" y="158">2</text><text x="378" y="158">0</text></g>
<text x="354" y="206" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">sum = 7</text>
<line x1="420" y1="136" x2="470" y2="136" stroke="#8b99a9" stroke-width="2.5"/>
<polygon points="470,130 482,136 470,142" fill="#8b99a9"/>
<text x="568" y="54" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Output (3 × 3)</text>
<rect x="496" y="70" width="144" height="132" fill="#1e2732" stroke="#425164" stroke-width="2" rx="4"/>
<rect x="496" y="70" width="48" height="44" fill="#5cd6b8" fill-opacity="0.2" stroke="#5cd6b8" stroke-width="2.5" rx="3"/>
<g stroke="#425164" stroke-width="1"><line x1="544" y1="70" x2="544" y2="202"/><line x1="592" y1="70" x2="592" y2="202"/><line x1="496" y1="114" x2="640" y2="114"/><line x1="496" y1="158" x2="640" y2="158"/></g>
<g font-family="ui-monospace, monospace" font-size="16" text-anchor="middle" dominant-baseline="central">
<text x="520" y="92" fill="#5cd6b8" font-weight="700">7</text><text x="568" y="92" fill="#b4c0cd">4</text><text x="616" y="92" fill="#b4c0cd">1</text>
<text x="520" y="136" fill="#b4c0cd">3</text><text x="568" y="136" fill="#b4c0cd">5</text><text x="616" y="136" fill="#b4c0cd">3</text>
<text x="520" y="180" fill="#b4c0cd">1</text><text x="568" y="180" fill="#b4c0cd">2</text><text x="616" y="180" fill="#b4c0cd">7</text>
</g>
</svg>
<figcaption>Figure 1. Sliding a 2 by 2 kernel over a 4 by 4 input grid using unflipped cross-correlation with stride 1 and no padding. The highlighted top-left patch yields 7, and the full output has size 3 by 3.</figcaption>
</figure>

**Correlation against convolution.** **Cross-correlation** slides the kernel over the image without flipping it, which is what the calculation above did and what PyTorch's `Conv2d` actually implements. Mathematical **convolution** first flips the kernel by $180^\circ$ (reversing both row order and column order, without negating signs) and then performs the same sliding sum, so $K_{\text{flip}} = \begin{bmatrix} 0 & 2 \\ -1 & 1 \end{bmatrix}$ gives $(1)(0) + (2)(2) + (4)(-1) + (1)(1) = 1$ at position `(0, 0)`. They give the same answer only when the kernel is symmetric under a $180^\circ$ flip.

A symmetric kernel (identical after a $180^\circ$ flip, such as an averaging box filter) produces the same output under both operations, and neither operation always preserves image energy (an all-zero kernel maps every image to zero).

**Used on:** [image filtering](learn-filtering.html) and [CNN sizes](learn-cnnsize.html).

## Slope, derivative, partial derivative, gradient, and the chain rule

For a line, **slope** is rise over run. For a curve $y = f(x)$, the **derivative** $\frac{dy}{dx}$ is the slope at one point: power rule $\frac{d}{dx}(x^n) = nx^{n-1}$, constants give $0$.

For several inputs $f(x, y)$, a **partial derivative** $\frac{\partial f}{\partial x}$ treats $y$ as constant. The **gradient** $\nabla f = [\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}]$ points uphill; training steps move along $-\nabla f$.

For chained steps $x \to u \to y$, the **chain rule** multiplies local derivatives:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

When one variable feeds two branches (fan-out), add both branch derivatives; do not average them. For example, if $L = h + h = 2h$, each branch sends $1$, so $\frac{dL}{dh} = 1 + 1 = 2$ (never $1$). At a multiplication gate $e = c \times d$, the local derivative for each input equals the **other** input: $\frac{\partial e}{\partial c} = d$ and $\frac{\partial e}{\partial d} = c$ (so for $c = 4, d = -2$, $\frac{\partial e}{\partial c} = -2$ and $\frac{\partial e}{\partial d} = 4$).

**Worked example.** Let $u = 2x + 1$ and $y = u^2$ at $x = 3$. Forward: $u = 7$, $y = 49$. Local derivatives: $\frac{dy}{du} = 2u = 14$ and $\frac{du}{dx} = 2$. Chain rule: $\frac{dy}{dx} = 14 \times 2 = 28$. For $f(x, y) = 3x + xy$ at $(2, 4)$, $\nabla f = [3 + y, x] = [7, 2]$.

**Used on:** [backpropagation](learn-backprop.html), [optimization](learn-optim.html).

## What a neural network layer is

A **neuron** computes a weighted sum plus **bias**, $s = w \cdot x + b$, and passes that pre-activation through a nonlinear **activation** $a(s)$. Without nonlinearity, stacked layers collapse into one linear layer.

| Activation | Formula | $s = -1$ | $s = 0$ | $s = 1$ | Range |
| :--- | :--- | ---: | ---: | ---: | :--- |
| ReLU | $\max(0, s)$ | $0$ | $0$ | $1$ | $[0, \infty)$ |
| Sigmoid | $\frac{1}{1 + e^{-s}}$ | $0.2689$ | $0.5000$ | $0.7311$ | $(0, 1)$ |
| Tanh | $\frac{e^s - e^{-s}}{e^s + e^{-s}}$ | $-0.7616$ | $0$ | $0.7616$ | $(-1, 1)$ |

A **layer** groups neurons sharing the same input. Every weight and bias is a learnable **parameter**: a dense layer from $d_{\text{in}}$ to $d_{\text{out}}$ has $d_{\text{in}} d_{\text{out}} + d_{\text{out}}$ parameters.

The **loss** $L$ scores prediction error (for example, $L = (\hat{y} - y)^2$). One **training step** runs forward (get $L$), backward (compute gradients), and updates parameters using learning rate $\eta$:

$$w_{\text{new}} = w - \eta \frac{\partial L}{\partial w}, \qquad b_{\text{new}} = b - \eta \frac{\partial L}{\partial b}$$

<figure>
<svg viewBox="0 0 700 280" role="img" aria-label="Single neuron forward pass from inputs x1 and x2 through weighted sum with bias, ReLU activation, and squared error loss, with a backward pass arrow for gradients">
<text x="350" y="28" text-anchor="middle" fill="#5cd6b8" font-family="system-ui, sans-serif" font-size="15" font-weight="600">Forward pass: compute prediction and loss →</text>
<rect x="24" y="54" width="84" height="44" rx="6" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<text x="66" y="81" text-anchor="middle" fill="#e9eef4" font-family="ui-monospace, monospace" font-size="15">x1 = 2</text>
<rect x="24" y="138" width="84" height="44" rx="6" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<text x="66" y="165" text-anchor="middle" fill="#e9eef4" font-family="ui-monospace, monospace" font-size="15">x2 = -1</text>
<line x1="108" y1="76" x2="188" y2="104" stroke="#8b99a9" stroke-width="2"/>
<polygon points="186,98 197,107 183,109" fill="#8b99a9"/>
<line x1="108" y1="160" x2="188" y2="132" stroke="#8b99a9" stroke-width="2"/>
<polygon points="183,127 197,129 186,138" fill="#8b99a9"/>
<text x="150" y="72" text-anchor="middle" fill="#f2c57c" font-family="ui-monospace, monospace" font-size="15">w1 = 0.5</text>
<text x="150" y="176" text-anchor="middle" fill="#f2c57c" font-family="ui-monospace, monospace" font-size="15">w2 = -1</text>
<rect x="198" y="80" width="126" height="76" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/>
<text x="261" y="110" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">s = w·x + b</text>
<text x="261" y="138" text-anchor="middle" fill="#5cd6b8" font-family="ui-monospace, monospace" font-size="16" font-weight="700">s = 1.0</text>
<rect x="220" y="186" width="82" height="36" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="261" y="209" text-anchor="middle" fill="#f2c57c" font-family="ui-monospace, monospace" font-size="15">b = -1</text>
<line x1="261" y1="186" x2="261" y2="165" stroke="#8b99a9" stroke-width="2"/>
<polygon points="255,167 261,156 267,167" fill="#8b99a9"/>
<line x1="324" y1="118" x2="354" y2="118" stroke="#8b99a9" stroke-width="2"/>
<polygon points="352,112 363,118 352,124" fill="#8b99a9"/>
<rect x="364" y="80" width="112" height="76" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/>
<text x="420" y="110" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">ReLU(s)</text>
<text x="420" y="138" text-anchor="middle" fill="#5cd6b8" font-family="ui-monospace, monospace" font-size="16" font-weight="700">ŷ = 1.0</text>
<line x1="476" y1="118" x2="506" y2="118" stroke="#8b99a9" stroke-width="2"/>
<polygon points="504,112 515,118 504,124" fill="#8b99a9"/>
<rect x="516" y="80" width="160" height="76" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/>
<text x="596" y="110" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">L = (ŷ − y)²</text>
<text x="596" y="138" text-anchor="middle" fill="#f2c57c" font-family="ui-monospace, monospace" font-size="15" font-weight="700">L = 1.0 (y = 2)</text>
<line x1="596" y1="240" x2="156" y2="240" stroke="#f2c57c" stroke-width="2.5" stroke-dasharray="7,5"/>
<polygon points="158,234 146,240 158,246" fill="#f2c57c"/>
<text x="374" y="264" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" font-weight="600">← Backward pass: send gradients to update w1, w2, b</text>
</svg>
<figcaption>Figure 2. Forward pass through a single ReLU neuron with 3 learnable parameters ($w_1, w_2, b$) and squared error loss against target $y = 2$. The dashed arrow shows gradients flowing backward to update the parameters.</figcaption>
</figure>

**Worked example.** Using the neuron in Figure 2, $x = [2, -1]$, $w = [0.5, -1]$, $b = -1$, target $y = 2$, and learning rate $\eta = 0.1$. This neuron has $2 + 1 = 3$ parameters.

1. Forward pass: $s = (0.5)(2) + (-1)(-1) + (-1) = 1 + 1 - 1 = 1.0$. Then $\hat{y} = \mathrm{ReLU}(1.0) = 1.0$, and $L = (1.0 - 2.0)^2 = 1.0$.
2. Backward pass: $\frac{\partial L}{\partial \hat{y}} = 2(\hat{y} - y) = -2$. Since $s > 0$, $\frac{\partial \hat{y}}{\partial s} = 1$, so $\frac{\partial L}{\partial s} = -2$. Multiply by each input to get $\frac{\partial L}{\partial w_1} = (-2)(2) = -4$, $\frac{\partial L}{\partial w_2} = (-2)(-1) = 2$, and $\frac{\partial L}{\partial b} = -2$.
3. Update: $w_1 = 0.5 - 0.1(-4) = 0.9$, $w_2 = -1 - 0.1(2) = -1.2$, and $b = -1 - 0.1(-2) = -0.8$.
4. Check the new loss: $s_{\text{new}} = (0.9)(2) + (-1.2)(-1) - 0.8 = 2.2$, $\hat{y}_{\text{new}} = 2.2$, and $L_{\text{new}} = (2.2 - 2.0)^2 = 0.04$, down from $1.0$.

**Used on:** [backpropagation](learn-backprop.html), [CNN architectures](learn-cnnarch.html), and [optimization](learn-optim.html).

## Exponentials, natural log, softmax, and cross-entropy

The **exponential** $e^x$ ($e \approx 2.7183$) is always positive: $e^0 = 1$, $e^1 \approx 2.7183$, $e^2 \approx 7.3891$, $e^3 \approx 20.0855$, $e^{-1} \approx 0.3679$. The **natural log** $\ln(x)$ reverses it: $\ln(1) = 0$, $\ln(2) \approx 0.6931$, $\ln(0.5) \approx -0.6931$, $\ln(e) = 1$.

**Softmax** turns raw scores (**logits**) $z$ into positive probabilities summing to $1$:

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Always exponentiate before normalizing; subtracting $\max(z)$ from every logit leaves outputs unchanged and avoids overflow. In PyTorch, for a 2D `(batch, classes)` tensor, `dim=1` normalizes across each row.

**Cross-entropy** for one example whose true class $c$ has probability $p_c$ is $L = -\ln(p_c)$. High $p_c$ yields low loss; low $p_c$ yields high loss.

**Worked example.** For logits $z = [0, 1, 3]$:
1. Exponentiate: $e^0 = 1.0000$, $e^1 \approx 2.7183$, $e^3 \approx 20.0855$.
2. Sum: $Z = 23.8038$.
3. Divide: $p_1 \approx 0.0420$, $p_2 \approx 0.1142$, $p_3 \approx 0.8438$ (sum $= 1.0000$).
4. Shift check: subtracting $\max(z) = 3$ gives $[-3, -2, 0]$, with exponentials $[0.0498, 0.1353, 1.0000]$ summing to $1.1851$, yielding the exact same probabilities $[0.0420, 0.1142, 0.8438]$.
5. Cross-entropy: if true class is 3, $L = -\ln(0.8438) \approx 0.170$; if class 1, $L = -\ln(0.0420) \approx 3.170$.

**Used on:** [backpropagation](learn-backprop.html), [attention](learn-attention.html).

## Mean, variance, standard deviation, and sampling a normal distribution

For $n$ numbers, **mean** $\mu$ is the average, **variance** $\sigma^2$ divides squared deviations by $n$ (used in BatchNorm and LayerNorm), and **standard deviation** is $\sigma = \sqrt{\sigma^2}$.

$$\mu = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad \sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)^2, \qquad \sigma = \sqrt{\sigma^2}$$

The **normal distribution** $\mathcal{N}(\mu, \sigma^2)$ is a bell curve centred at $\mu$ with spread $\sigma$ (about $68\%$ within $\mu \pm \sigma$, about $95\%$ within $\mu \pm 2\sigma$). Standard normal is $\mathcal{N}(0, 1)$, or $\mathcal{N}(0, I)$ in higher dimensions.

VAEs **sample** via the **reparameterisation trick**: draw $\epsilon \sim \mathcal{N}(0, 1)$ and compute $z = \mu + \sigma \odot \epsilon$ elementwise, using standard deviation $\sigma$ (not $\sigma^2$). Successive Gaussian blurs add **variances**: $\sigma_{\text{eq}}^2 = \sigma_1^2 + \sigma_2^2$.

**Worked example.** For $[2, 4, 4, 6]$ ($n = 4$): $\mu = 16 / 4 = 4.0$, $\sigma^2 = (4 + 0 + 0 + 4) / 4 = 2.0$, and $\sigma = \sqrt{2} \approx 1.4142$. To sample from $\mathcal{N}(2.0, 0.5^2)$ with $\epsilon = -0.8$: $z = 2.0 + (0.5)(-0.8) = 1.6$.

**Used on:** [GANs and VAEs](learn-ganvae.html), [diffusion models](learn-diffusion.html), [image filtering](learn-filtering.html).

## KL divergence on a discrete example

**KL divergence** $D_{\mathrm{KL}}(q \parallel p)$ measures the extra surprise (in **nats**) when data follows $q$ but your model expects $p$:

$$D_{\mathrm{KL}}(q \parallel p) = \sum_{i} q_i \ln\!\left(\frac{q_i}{p_i}\right)$$

It is always **non-negative**, equals $0$ only when $q = p$, and is **asymmetric** ($D_{\mathrm{KL}}(q \parallel p) \neq D_{\mathrm{KL}}(p \parallel q)$). Unsubscripted `log` in this course means $\ln$.

**Worked example.** Let $q = [0.8, 0.2]$ and $p = [0.5, 0.5]$.
- $D_{\mathrm{KL}}(q \parallel p) = 0.8\ln(1.6) + 0.2\ln(0.4) \approx 0.3760 - 0.1833 = 0.1927$.
- $D_{\mathrm{KL}}(p \parallel q) = 0.5\ln(0.625) + 0.5\ln(2.5) \approx -0.2350 + 0.4581 = 0.2231$.

Both are positive and unequal, confirming asymmetry.

**Used on:** [GANs and VAEs](learn-ganvae.html) (Gaussian closed form is taught there).

## Bits, bytes, KB, MB, and image memory

A **bit** is one binary digit (`0` or `1`). A **byte** is $8$ bits, so divide bit depth $b$ by $8$: `uint8` is $1$ byte, `float16` is $2$ bytes, and `float32` is $4$ bytes.

Decimal SI units use $1\text{ KB} = 1{,}000\text{ B}$ and $1\text{ MB} = 1{,}000^2\text{ B}$. Binary units use $1\text{ KiB} = 1{,}024\text{ B}$ and $1\text{ MiB} = 1{,}024^2\text{ B}$; older questions sometimes write KB/MB for powers of $1{,}024$.

Uncompressed image memory (ignoring metadata) is $\text{bytes} = H \times W \times C \times (b / 8)$.

**Worked example.** An image of size $100 \times 80$ has $8{,}000$ pixels.
- Grayscale ($C = 1$), `uint8` ($1$ byte each): $8{,}000 \times 1 = 8{,}000\text{ B} = 8.00\text{ KB}$.
- RGB ($C = 3$), `uint8` ($1$ byte each): $24{,}000\text{ B} = 24.00\text{ KB}$ ($23.44\text{ KiB}$), or $192{,}000$ bits.
- RGB ($C = 3$), `float32` ($4$ bytes each): $96{,}000\text{ B} = 96.00\text{ KB}$ ($93.75\text{ KiB}$), or $768{,}000$ bits.

Notice that forgetting $C = 3$ undercounts RGB memory by a factor of $3$, and multiplying by bit depth ($8$ or $32$) returns bits instead of bytes.

**Used on:** [image filtering](learn-filtering.html), [CNN sizes](learn-cnnsize.html).

## A calculator routine for number questions

1. **Write the formula and inputs first.** Check $\sigma$ vs $\sigma^2$, bits vs bytes, and $P$ vs $2P$.
2. **Keep 4 to 6 decimals** until the final line; round only once.
3. **Floor down** toward $-\infty$ when required ($\lfloor 3.9 \rfloor = 3$, $\lfloor 31.5 \rfloor = 31$, $\lfloor -1.2 \rfloor = -2$).
4. **Use $\ln$** unless a different log base is stated.
5. **Check unit and format:** bytes vs bits, $N$ vs $N \times N$, decimal vs percent, and decimal places.

**Worked example.** For $p_3$ of softmax on $z = [0, 1, 3]$ to 3 decimals, rounding early ($e^1 \approx 2.7$, $e^3 \approx 20.1$) gives $20.1 / 23.8 \approx 0.8445 \to 0.845$. Keeping full precision gives $20.0855 / 23.8038 \approx 0.8438 \to 0.844$.

:::note Two quick sanity checks
First, softmax probabilities must always stay in $(0, 1)$ and sum to $1$; if they do not, recheck your exponentials or denominator. Second, cosine similarity must always stay in $[-1, 1]$; if your answer falls outside $[-1, 1]$, you forgot to divide by $\lVert a \rVert \lVert b \rVert$.
:::

**Used on:** [CNN sizes](learn-cnnsize.html), [backpropagation](learn-backprop.html), [GANs and VAEs](learn-ganvae.html).

## Do not lose marks here

- **Bits against bytes**: multiplying $H \times W \times C$ by $8$ or $32$ gives bits, not bytes. Always divide bits per value by $8$ first (wrong: $24{,}000 \times 32 = 768{,}000$ bytes; right: $24{,}000 \times 4 = 96{,}000$ bytes).
- **Padding and the plus-one**: padding applies to both sides of an axis ($2P$, not $P$), and you must add $1$ after flooring ($N = 4, K = 2, P = 0, S = 1$ gives $4 - 2 + 1 = 3$, not $2$).
- **Flipping a kernel**: mathematical convolution reverses row and column order; it does not negate signs (wrong: $\begin{bmatrix}-1 & 1\\ -2 & 0\end{bmatrix}$; right: $\begin{bmatrix}0 & 2\\ -1 & 1\end{bmatrix}$).
- **Dot product against cosine similarity**: the raw dot product equals cosine similarity only for unit vectors (wrong: treating $a \cdot b = 63$ as similarity in $[-1, 1]$; right: divide by norms to get $63 / 65 \approx 0.969$).
- **Log base and rounding**: using $\log_{10}(2) = 0.3010$ instead of $\ln(2) = 0.6931$ ruins KL and cross-entropy questions, and rounding exponentials early shifts softmax answers.
- **Standard deviation against variance**: VAE reparameterisation multiplies $\epsilon$ by $\sigma$, while Gaussian blur addition and the KL formula use $\sigma^2$.

## Two-minute recap

- Images store pixels in `(H, W, C)` (NumPy) or `(C, H, W)` (PyTorch); $x$ is the column and $y$ is the row pointing down.
- Cosine similarity is $\frac{a \cdot b}{\lVert a \rVert \lVert b \rVert}$; raw dot product equals cosine similarity only for unit vectors.
- Matrix multiply $(m, k)(k, n) \to (m, n)$; left row vector $xW$ selects rows of $W$, right column vector $Wx$ selects columns.
- Cross-correlation slides a kernel without flipping (PyTorch `Conv2d`); mathematical convolution flips the kernel by $180^\circ$ first.
- Chain rule multiplies local derivatives along a path and sums them across fan-out branches; a layer computes $a(w \cdot x + b)$ with $d_{\text{in}} d_{\text{out}} + d_{\text{out}}$ parameters.
- Softmax exponentiates logits before normalizing; cross-entropy for true class $c$ is $-\ln(p_c)$.
- Variance divides by $n$, VAE sampling computes $z = \mu + \sigma \odot \epsilon$, and KL divergence $D_{\mathrm{KL}}(q \parallel p)$ is non-negative and asymmetric.
- Memory in bytes is $H \times W \times C \times (b / 8)$; keep full precision until the final line, floor shapes down, and use $\ln$ unless told otherwise.

## Key terms

- **Pixel**: One discrete sample point in a digital image grid storing intensity or colour values.
- **Channel**: One parallel 2D plane of numbers in an image or feature map, such as red, green, or blue in RGB.
- **Dot product**: The sum of elementwise products of two equal-length vectors.
- **Cosine similarity**: The dot product of two vectors divided by the product of their lengths, measuring directional alignment between $-1$ and $1$.
- **Transpose**: A matrix operation that swaps rows and columns so entry $(i, j)$ moves to $(j, i)$.
- **Outer product**: The matrix formed by multiplying a column vector by a row vector, producing every pairwise product.
- **Kernel**: A small grid of weights slid over an image or feature map to extract local features or blur noise.
- **Cross-correlation**: A sliding weighted sum over an image performed without flipping the kernel.
- **Gradient**: The vector of all partial derivatives of a scalar function with respect to its inputs.
- **Chain rule**: The calculus rule that computes the derivative of composed functions by multiplying local derivatives along each path.
- **Activation function**: A nonlinear function such as ReLU, sigmoid, or tanh applied after a neuron's weighted sum and bias.
- **Parameter**: A single learnable number in a neural network, either a weight or a bias.
- **Softmax**: A function that exponentiates raw scores and divides by their sum so all outputs are positive and sum to $1$.
- **Cross-entropy**: The negative natural log of the predicted probability assigned to the true class.
- **Variance**: The average squared distance of values from their mean, dividing by $n$ in neural-network conventions.
- **KL divergence**: An asymmetric, non-negative measure of how much one probability distribution differs from a reference distribution, expressed in nats when using natural log.
