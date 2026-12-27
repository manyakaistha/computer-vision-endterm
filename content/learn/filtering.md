An image is a grid of numbers, and filtering changes each pixel using its own value or its neighbours. The DA5006 end term asks for short exact calculations (memory, flipped kernel sum, median, contrast stretch, integral-image sum, separable split) plus concept checks on filter properties and the convolution theorem.

:::pre You need
- **Image grids and sliding kernels**: multiply overlapping weights by pixels and sum. See [the maths page](learn-foundations.html).
- **Bits and bytes**: 1 byte is 8 bits (8-bit = 1 byte, 16-bit = 2 bytes, 32-bit float = 4 bytes). See [the maths page](learn-foundations.html).
- **Outer product and rank 1**: $v h^\top$ has every row proportional to $h^\top$. See [the maths page](learn-foundations.html).
- **Standard deviation**: $\sigma$ measures spread; variance is $\sigma^2$. See [the maths page](learn-foundations.html).
:::

## What gets asked

Window: the 5 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Total marks | Marks per part | Task |
| :--- | :--- | :--- | :--- | :--- |
| Gaussian and median filters | 3 of 5 | 13 | 2 to 4 | Add variances, scale-space, 1-indexed median |
| Contrast and histogram | 3 of 5 | 5 | 1 to 2 | Min-max stretch or CDF mapping |
| Integral images | 2 of 5 | 3 | 1 to 2 | Build table, box sum, invert pixels |
| Image memory size | 2 of 5 | 4 | 2 | Compute raw bytes |
| Convolution vs correlation | 2 of 5 | 4 | 2 | Flip rule, pre-reverse 1-D filter |
| Separable filters | 2 of 5 | 4 | 2 | Rank-1 test and $v h^\top$ split |
| High-pass kernels | 2 of 5 | 4 | 2 | Classify kernels by weight sum |
| Ops and convolution theorem | 1 of 5 | 4 | 2 | Point/local/global, $\mathcal{F}(f * g)$ |

## Image memory and basic representation

A grayscale image stores one value per pixel. An RGB image stores three values per pixel (red, green, blue). Raw uncompressed size in bytes is:

$$\text{Memory (bytes)} = H \times W \times C \times \frac{b}{8}$$

Here $H$ is height, $W$ is width, $C$ is channels ($1$ grayscale, $3$ RGB), and $b$ is bit depth (bits per channel value). Divide $b$ by $8$ to convert bits to bytes: `uint8` is $1$ byte, 16-bit is $2$ bytes, and `float32` is $4$ bytes.

- **$100 \times 80$ RGB, 8-bit:** $100 \times 80 \times 3 \times (8/8) = 24{,}000$ bytes ($192{,}000$ bits).
- **$80 \times 50$ RGB, 32-bit float:** $80 \times 50 \times 3 \times (32/8) = 48{,}000$ bytes.
- **$200 \times 150$ grayscale, 16-bit:** $200 \times 150 \times 1 \times (16/8) = 60{,}000$ bytes.

As a function, an RGB image maps (channel, height, width) to one intensity ($f : \mathbb{R}^3 \to \mathbb{R}$, or equivalently $(x, y)$ to three channel values, $f : \mathbb{R}^2 \to \mathbb{R}^3$), stored discretely. Replacing $y$ with $-y$, $\hat{I}(x, y) = I(x, -y)$, flips it upside down.

{{pyq:6406532136817}}

## Cross-correlation versus convolution

A **kernel** (filter) slides across an image and computes a weighted sum at each position. The only difference between **cross-correlation** and **convolution** is whether the kernel flips first.

- **Cross-correlation** ($\star$) keeps $K$ unflipped: $(I \star K)(i, j) = \sum_{u, v} I(i + u, j + v)\,K(u, v)$.
- **Convolution** ($*$) flips $K$ by $180^\circ$ (both rows and columns reversed): $(I * K)(i, j) = \sum_{u, v} I(i - u, j - v)\,K(u, v)$.

Here $I$ is the image, $K$ the kernel, $(i, j)$ the output position, and $(u, v)$ offsets from centre. Flipping reverses element order ($h[-m]$), never element signs. The two operations match for every image only when $K(u, v) = K(-u, -v)$. Neither preserves energy in general (a zero kernel outputs all zeros).

**Worked 2D position.** Apply $K$ to patch $P$:

$$P = \begin{bmatrix} 1 & 2 & 0 \\ 4 & 5 & 3 \\ 2 & 1 & 6 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 & -1 \\ 2 & 1 & 0 \\ 0 & -1 & 1 \end{bmatrix}$$

- **Cross-correlation (no flip):** multiply overlapping positions directly:
  - Row 1: $1(1) + 2(0) + 0(-1) = 1$
  - Row 2: $4(2) + 5(1) + 3(0) = 13$
  - Row 3: $2(0) + 1(-1) + 6(1) = 5$
  - Total: $1 + 13 + 5 = 19$.
- **Convolution ($180^\circ$ flip):** top row $[1, 0, -1]$ reverses and moves to the bottom as $[-1, 0, 1]$; middle row $[2, 1, 0]$ reverses to $[0, 1, 2]$; bottom row $[0, -1, 1]$ reverses and moves to the top as $[1, -1, 0]$, giving $K_{\text{flip}} = \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & 2 \\ -1 & 0 & 1 \end{bmatrix}$. Multiply and sum:
  - Row 1: $1(1) + 2(-1) + 0(0) = -1$
  - Row 2: $4(0) + 5(1) + 3(2) = 11$
  - Row 3: $2(-1) + 1(0) + 6(1) = 4$
  - Total: $-1 + 11 + 4 = 14$.

<figure><svg viewBox="0 0 700 245" role="img" aria-label="Comparison of cross-correlation without flipping and convolution after a 180 degree flip on a 3 by 3 patch">
<rect x="0" y="0" width="700" height="245" fill="#141a22" rx="8"/>
<text x="102" y="38" fill="#e9eef4" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Image patch P</text>
<g transform="translate(24,58)" font-family="monospace" font-size="17" text-anchor="middle">
<rect x="0" y="0" width="156" height="138" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<line x1="52" y1="0" x2="52" y2="138" stroke="#425164"/><line x1="104" y1="0" x2="104" y2="138" stroke="#425164"/>
<line x1="0" y1="46" x2="156" y2="46" stroke="#425164"/><line x1="0" y1="92" x2="156" y2="92" stroke="#425164"/>
<text x="26" y="29" fill="#e9eef4">1</text><text x="78" y="29" fill="#e9eef4">2</text><text x="130" y="29" fill="#e9eef4">0</text>
<text x="26" y="75" fill="#e9eef4">4</text><text x="78" y="75" fill="#e9eef4">5</text><text x="130" y="75" fill="#e9eef4">3</text>
<text x="26" y="121" fill="#e9eef4">2</text><text x="78" y="121" fill="#e9eef4">1</text><text x="130" y="121" fill="#e9eef4">6</text>
</g>
<text x="102" y="224" fill="#b4c0cd" font-size="15" text-anchor="middle" font-family="system-ui, sans-serif">3 x 3 window</text>
<text x="205" y="133" fill="#8b99a9" font-size="22" text-anchor="middle" font-family="system-ui, sans-serif">&#215;</text>
<text x="308" y="38" fill="#5cd6b8" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Kernel K (no flip)</text>
<g transform="translate(230,58)" font-family="monospace" font-size="17" text-anchor="middle">
<rect x="0" y="0" width="156" height="138" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/>
<line x1="52" y1="0" x2="52" y2="138" stroke="#425164"/><line x1="104" y1="0" x2="104" y2="138" stroke="#425164"/>
<line x1="0" y1="46" x2="156" y2="46" stroke="#425164"/><line x1="0" y1="92" x2="156" y2="92" stroke="#425164"/>
<text x="26" y="29" fill="#e9eef4">1</text><text x="78" y="29" fill="#e9eef4">0</text><text x="130" y="29" fill="#e9eef4">-1</text>
<text x="26" y="75" fill="#e9eef4">2</text><text x="78" y="75" fill="#e9eef4">1</text><text x="130" y="75" fill="#e9eef4">0</text>
<text x="26" y="121" fill="#e9eef4">0</text><text x="78" y="121" fill="#e9eef4">-1</text><text x="130" y="121" fill="#e9eef4">1</text>
</g>
<text x="308" y="224" fill="#5cd6b8" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">correlation = 19</text>
<line x1="400" y1="127" x2="488" y2="127" stroke="#8b99a9" stroke-width="2"/>
<polygon points="488,121 500,127 488,133" fill="#8b99a9"/>
<text x="448" y="114" fill="#b4c0cd" font-size="15" text-anchor="middle" font-family="system-ui, sans-serif">180&#176; flip</text>
<text x="586" y="38" fill="#f2c57c" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Flipped K (rows &amp; cols)</text>
<g transform="translate(508,58)" font-family="monospace" font-size="17" text-anchor="middle">
<rect x="0" y="0" width="156" height="138" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/>
<line x1="52" y1="0" x2="52" y2="138" stroke="#425164"/><line x1="104" y1="0" x2="104" y2="138" stroke="#425164"/>
<line x1="0" y1="46" x2="156" y2="46" stroke="#425164"/><line x1="0" y1="92" x2="156" y2="92" stroke="#425164"/>
<text x="26" y="29" fill="#e9eef4">1</text><text x="78" y="29" fill="#e9eef4">-1</text><text x="130" y="29" fill="#e9eef4">0</text>
<text x="26" y="75" fill="#e9eef4">0</text><text x="78" y="75" fill="#e9eef4">1</text><text x="130" y="75" fill="#e9eef4">2</text>
<text x="26" y="121" fill="#e9eef4">-1</text><text x="78" y="121" fill="#e9eef4">0</text><text x="130" y="121" fill="#e9eef4">1</text>
</g>
<text x="586" y="224" fill="#f2c57c" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">convolution = 14</text>
</svg><figcaption>Cross-correlation multiplies patch $P$ with kernel $K$ as written ($19$), while convolution rotates $K$ by $180^\circ$ before multiplying ($14$).</figcaption></figure>

**Pre-flipping for libraries.** Deep learning frameworks such as PyTorch name their layer `Conv2d`, yet they compute cross-correlation without flipping. To reproduce mathematical convolution with a 1-D filter $h = [4, 0, -2]$ using a cross-correlation routine, pass the reversed filter $g = [-2, 0, 4]$. On signal patch $f = [10, 20, 30]$, mathematical convolution gives $10(-2) + 20(0) + 30(4) = 100$. Passing $g = [-2, 0, 4]$ to cross-correlation gives the same $100$. Passing the unflipped $[4, 0, -2]$ gives $10(4) + 20(0) + 30(-2) = -20$.

**Quiz convention.** When a quiz asks which linear filter preserves a patch's centre pixel, official keys use unflipped cross-correlation (element-wise multiply and sum). On $\begin{bmatrix} 8 & 4 & 12 \\ 4 & 6 & 4 \\ 2 & 6 & 2 \end{bmatrix}$ (centre $6$), $\frac{1}{5}\begin{bmatrix} 1 & 1 & 1 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{bmatrix}$ gives $\frac{1}{5}(8+4+12+6) = 6$, even though its weights sum to $0.8$. A $3 \times 3$ box mean sums to $1$ yet returns $48/9 \approx 5.33$. Flipping the $\frac{1}{5}$ kernel gives $\frac{1}{5}(2+6+2+6) = 3.2$, not $6$.

{{pyq:6406532136818}}

## Mean, Gaussian, and median filters

| Filter | Type | Separable? | Noise removed | Edge effect |
| :--- | :--- | :--- | :--- | :--- |
| Mean (box) | Linear, low-pass | Yes | Mild random noise | Blurs edges |
| Gaussian | Linear, low-pass | Yes | Gaussian noise | Gentler blur |
| Median | Nonlinear | No | Salt-and-pepper | Keeps edges sharp |

### Mean and Gaussian filters

Smoothing replaces each pixel with a weighted average of its neighbourhood, pulling noisy extremes closer to surrounding values.

A normalized $k \times k$ mean filter gives every pixel inside the window equal weight $1/k^2$. Because the weights sum to $1$, any constant region where every pixel equals $c$ stays equal to $c$ (away from image borders): $\sum w_m c = c \sum w_m = c \cdot 1 = c$. Equal weights treat distant corners the same as immediate neighbours, so sharp edges blur noticeably.

A 2D **Gaussian** kernel weights closer neighbours more heavily using a bell curve controlled by standard deviation $\sigma$:

$$G(x, y; \sigma) = \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$

Here $(x, y)$ is offset from the kernel centre and $\sigma$ sets the blur width. A standard rule of thumb chooses kernel width near $6\sigma + 1$ so the bell tails drop close to zero ($\sigma = 1 \to 7 \times 7$, $\sigma = 2 \to 13 \times 13$). In frequency space, the Fourier transform of a Gaussian is another Gaussian of width $\sigma_f = 1/(2\pi\sigma)$. Increasing $\sigma$ shrinks $\sigma_f$, so finer textures, noise, and sharp edge transitions are progressively suppressed while coarse structures survive. **Image pyramids** (Gaussian and Laplacian) build on this by storing an image across multiple spatial scales from fine to coarse.

**Successive Gaussian blurs.** Convolving with $\sigma_1$ then $\sigma_2$ equals one Gaussian whose **variances add** (ignoring discretization):

$$\sigma_{\text{eq}}^2 = \sigma_1^2 + \sigma_2^2 \implies \sigma_{\text{eq}} = \sqrt{\sigma_1^2 + \sigma_2^2}$$

- $\sigma_1 = 3, \sigma_2 = 4 \implies \sigma_{\text{eq}} = \sqrt{9 + 16} = 5$ (not $7$).
- $\sigma_1 = 0.6, \sigma_2 = 0.8 \implies \sigma_{\text{eq}} = \sqrt{0.36 + 0.64} = 1$.

A **bilateral filter** multiplies spatial distance weight $G_{\sigma_s}(\lVert p - q \rVert)$ by intensity-difference weight $G_{\sigma_r}(\lvert I_p - I_q \rvert)$, rejecting dissimilar pixels across edges so sharp boundaries survive.

### Median filter

Instead of averaging, a **median filter** sorts all pixel values inside its window and picks the middle entry. One extreme outlier (a pure white "salt" pixel or pure black "pepper" pixel) sits at an end of the sorted list and cannot drag the middle value with it. Because sorting is nonlinear, taking the median of row medians generally differs from the true 2D median, so the median filter is **non-separable**.

**Worked 1-indexed example.** Apply a $3 \times 3$ median filter (stride $1$, no padding) to this $5 \times 5$ matrix, where the top-left output coordinate is addressed as $(1, 1)$:

$$I = \begin{bmatrix} 12 & 18 & 15 & 22 & 30 \\ 40 & 5 & 28 & 32 & 19 \\ 14 & 24 & 99 & 16 & 27 \\ 35 & 11 & 20 & 26 & 17 \\ 10 & 29 & 21 & 13 & 31 \end{bmatrix}$$

1. Output size is $(5 - 3)/1 + 1 = 3$, giving a $3 \times 3$ output grid.
2. Under 1-based output indexing, $(2, 2)$ is the **centre** output pixel. It reads rows $2$ to $4$ and columns $2$ to $4$: $[5, 28, 32, 24, 99, 16, 11, 20, 26]$.
3. Sorted ascending: $[5, 11, 16, 20, \mathbf{24}, 26, 28, 32, 99]$. The 5th value is **$24$**. The bright impulse spike $99$ does not change the median in this window, whereas a mean filter over the same patch jumps to $261/9 = 29.0$.
4. Under the same indexing, output $(3, 3)$ is the bottom-right corner window (rows $3$ to $5$, columns $3$ to $5$), whose sorted list is $[13, 16, 17, 20, \mathbf{21}, 26, 27, 31, 99]$, giving median **$21$**.

{{pyq:6406532136822}}

{{widget:filter}}

## Separable kernels

A $k \times k$ kernel $K$ is **separable** if it equals an outer product of column $v$ ($k \times 1$) and row $h^\top$ ($1 \times k$), not an inner (dot) product, which returns a scalar:

$$K = v h^\top, \qquad K_{i, j} = v_i h_j$$

Direct 2D filtering costs $k^2$ multiplies per pixel. Applying $v$ vertically then $h^\top$ horizontally gives the same output in $2k$ multiplies:

| Size $k$ | Direct ($k^2$) | Separated ($2k$) | Speedup |
| :--- | :--- | :--- | :--- |
| $3 \times 3$ | 9 | 6 | $1.5\times$ |
| $5 \times 5$ | 25 | 10 | $2.5\times$ |
| $7 \times 7$ | 49 | 14 | $3.5\times$ |
| $11 \times 11$ | 121 | 22 | $5.5\times$ |

**How to test.** A non-zero $K$ is separable iff its **rank is $1$**: every row is a scalar multiple of one row, or every $2 \times 2$ minor $ad - bc$ equals $0$.

$$A = \begin{bmatrix} 3 & 0 & -3 \\ 6 & 0 & -6 \\ -3 & 0 & 3 \end{bmatrix}, \qquad B = \begin{bmatrix} 3 & 0 & -3 \\ 6 & 0 & -6 \\ -3 & 0 & -3 \end{bmatrix}$$

$A = [1, 2, -1]^\top [3, 0, -3]$ is separable (rank $1$). In $B$, one sign changed in the bottom-right corner; the minor from rows $1, 3$ and cols $1, 3$ is $3(-3) - (-3)(-3) = -18 \neq 0$, so $B$ is not separable.

**How to split.** Factor the scalar prefix into two scalars whose product equals the original prefix, then check every row of the outer product:

$$\frac{1}{16}\begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1 \end{bmatrix} = \frac{1}{4}\begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix} \cdot \frac{1}{4}\begin{bmatrix} 1 & 2 & 1 \end{bmatrix}$$

Here $\frac{1}{4} \cdot \frac{1}{4} = \frac{1}{16}$, and each 1-D vector sums to $1$, preserving image brightness. Separability does not require the weights to sum to $1$: $\frac{1}{10}\begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1 \end{bmatrix} = \frac{1}{2}\begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix} \cdot \frac{1}{5}\begin{bmatrix} 1 & 2 & 1 \end{bmatrix}$ still separates cleanly because $\frac{1}{2} \cdot \frac{1}{5} = \frac{1}{10}$. Always multiply the two scalar prefixes when checking multiple-choice options, and check every entry in row 1 ($1 \cdot [1, 2, 1]$), row 2 ($2 \cdot [1, 2, 1]$), and row 3 ($1 \cdot [1, 2, 1]$).

{{pyq:6406531431352}}

## Low-pass and high-pass kernels

The sum of a kernel's weights determines its response on a flat (constant, **DC**) patch of value $c$: output is $c \sum w_m$.

- **Low-pass kernels** use non-negative weights summing to **$1$**, preserving flat regions and smoothing fine detail.
- **High-pass kernels** (edge/derivative filters in course convention) mix signs and sum to **$0$**, cancelling flat regions and highlighting edges.

| Kernel | Matrix | Sum | Detects |
| :--- | :--- | :--- | :--- |
| Box mean | $\frac{1}{9}\begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}$ | $1$ | Smoothing |
| Gaussian | $\frac{1}{16}\begin{bmatrix} 1 & 2 & 1 \\ 2 & 4 & 2 \\ 1 & 2 & 1 \end{bmatrix}$ | $1$ | Smoothing |
| Sobel $G_x$ | $\begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$ | $0$ | Vertical edges |
| Sobel $G_y$ | $\begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$ | $0$ | Horizontal edges |
| Prewitt $G_x$ | $\begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}$ | $0$ | Vertical edges |
| Laplacian (4) | $\begin{bmatrix} 0 & -1 & 0 \\ -1 & 4 & -1 \\ 0 & -1 & 0 \end{bmatrix}$ | $0$ | All directions |
| Laplacian (8) | $\begin{bmatrix} -1 & -1 & -1 \\ -1 & 8 & -1 \\ -1 & -1 & -1 \end{bmatrix}$ | $0$ | All incl. diagonals |

:::note Sign and frequency caveats
The discrete Laplacian appears with either $+4$ ($+8$) at centre and $-1$ neighbours, or negated with $-4$ ($-8$) and $+1$ neighbours; always read the printed formula. In strict signal processing, Sobel and Prewitt are directional **band-pass** filters, while only the Laplacian peaks at $(\pi, \pi)$. DA5006 keys treat all zero-sum edge kernels as high-pass.
:::

{{pyq:6406531431362}}

## Contrast stretching and histogram equalisation

**Linear contrast stretching** (min-max normalization) rescales intensities linearly so the darkest pixel maps to $0$ and the brightest maps to $L - 1$ ($255$ for 8-bit):

$$I' = \frac{I - I_{\min}}{I_{\max} - I_{\min}} \times (L - 1)$$

Scan the **entire** image for $I_{\min}$ and $I_{\max}$. For $I = \begin{bmatrix} 40 & 80 & 120 \\ 60 & 100 & 160 \\ 20 & 140 & 220 \end{bmatrix}$, we get $I_{\min} = 20$, $I_{\max} = 220$, span $200$. The centre pixel $100$ maps to:

$$I' = \frac{100 - 20}{220 - 20} \times 255 = \frac{80}{200} \times 255 = 102$$

Exact mean of all 9 stretched pixels is $107.67$ (or $107.44$ if floored first).

**Histogram equalisation** spreads crowded values using the **cumulative distribution function (CDF)**, the count of pixels $\le v$, where $N$ is the total pixel count and $L$ is the number of intensity levels. Check the intensity range stated in the prompt:

- **$1$ to $L$ inclusive:** $s(v) = \operatorname{round}\!\left(\frac{\mathrm{CDF}(v)}{N} \times L\right)$
- **$0$ to $L - 1$:** $s(v) = \operatorname{round}\!\left(\frac{\mathrm{CDF}(v)}{N} \times (L - 1)\right)$

Worked example on $1$ to $9$ inclusive ($N = 9, L = 9$) for $I = \begin{bmatrix} 2 & 2 & 5 \\ 7 & 2 & 3 \\ 3 & 8 & 2 \end{bmatrix}$:

| $v$ | Count | $\mathrm{CDF}(v)$ | $s(v) = \operatorname{round}(\mathrm{CDF}/9 \times 9)$ |
| :--- | :--- | :--- | :--- |
| $2$ | $4$ | $4$ | $4$ |
| $3$ | $2$ | $6$ | $6$ |
| $5$ | $1$ | $7$ | $7$ |
| $7$ | $1$ | $8$ | $8$ |
| $8$ | $1$ | $9$ | $9$ |

All four pixels with original value $2$ map to $4$. Notice the scaling factor matters: if you used $L - 1 = 8$ on this $1$-to-$9$ problem, value $3$ would map to $\operatorname{round}(6/9 \times 8) = 5$ instead of $6$, and every level above $2$ would shift down by $1$.

{{pyq:6406531862817}}

## Integral images and the convolution theorem

An **integral image** (summed-area table) $\text{II}(r, c)$ stores the sum of all original pixels above and left of $(r, c)$, inclusive. It gives any box sum in four lookups ($O(1)$ time).

**Build** by taking cumulative sums across rows, then down columns (or using $\text{II}(r, c) = I(r, c) + \text{II}(r-1, c) + \text{II}(r, c-1) - \text{II}(r-1, c-1)$ with out-of-bounds $= 0$):

$$I = \begin{bmatrix} 2 & 5 & 1 & 3 \\ 4 & 1 & 6 & 2 \\ 3 & 2 & 4 & 5 \\ 1 & 3 & 2 & 1 \end{bmatrix} \xrightarrow{\text{rows}} \begin{bmatrix} 2 & 7 & 8 & 11 \\ 4 & 5 & 11 & 13 \\ 3 & 5 & 9 & 14 \\ 1 & 4 & 6 & 7 \end{bmatrix} \xrightarrow{\text{cols}} \text{II} = \begin{bmatrix} 2 & 7 & 8 & 11 \\ 6 & 12 & 19 & 24 \\ 9 & 17 & 28 & 38 \\ 10 & 21 & 34 & 45 \end{bmatrix}$$

The bottom-right entry $\text{II}(4, 4) = 45$ is the sum of every pixel in $I$.

**Box sum (1-indexed)** for rows $r_1 : r_2$, cols $c_1 : c_2$:

$$S = \text{II}[r_2, c_2] - \text{II}[r_1 - 1, c_2] - \text{II}[r_2, c_1 - 1] + \text{II}[r_1 - 1, c_1 - 1]$$

<figure><svg viewBox="0 0 700 245" role="img" aria-label="Integral image four-corner inclusion-exclusion diagram for rows 2 to 3 and columns 3 to 4">
<rect x="0" y="0" width="700" height="245" fill="#141a22" rx="8"/>
<text x="92" y="34" fill="#e9eef4" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Whole II[3,4]</text>
<g transform="translate(30,48)">
<rect x="0" y="0" width="124" height="124" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<rect x="0" y="0" width="124" height="93" fill="#5cd6b8" fill-opacity="0.28"/>
<line x1="31" y1="0" x2="31" y2="124" stroke="#425164"/><line x1="62" y1="0" x2="62" y2="124" stroke="#425164"/><line x1="93" y1="0" x2="93" y2="124" stroke="#425164"/>
<line x1="0" y1="31" x2="124" y2="31" stroke="#425164"/><line x1="0" y1="62" x2="124" y2="62" stroke="#425164"/><line x1="0" y1="93" x2="124" y2="93" stroke="#425164"/>
<rect x="62" y="31" width="62" height="62" fill="none" stroke="#e9eef4" stroke-width="2" stroke-dasharray="4 3"/>
<circle cx="108" cy="77" r="5" fill="#5cd6b8"/>
</g>
<text x="92" y="198" fill="#5cd6b8" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">+ 38</text>
<text x="178" y="116" fill="#e9eef4" font-size="24" text-anchor="middle" font-family="system-ui, sans-serif">&#8722;</text>
<text x="264" y="34" fill="#e9eef4" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Top II[1,4]</text>
<g transform="translate(202,48)">
<rect x="0" y="0" width="124" height="124" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<rect x="0" y="0" width="124" height="31" fill="#8b99a9" fill-opacity="0.38"/>
<line x1="31" y1="0" x2="31" y2="124" stroke="#425164"/><line x1="62" y1="0" x2="62" y2="124" stroke="#425164"/><line x1="93" y1="0" x2="93" y2="124" stroke="#425164"/>
<line x1="0" y1="31" x2="124" y2="31" stroke="#425164"/><line x1="0" y1="62" x2="124" y2="62" stroke="#425164"/><line x1="0" y1="93" x2="124" y2="93" stroke="#425164"/>
<rect x="62" y="31" width="62" height="62" fill="none" stroke="#e9eef4" stroke-width="2" stroke-dasharray="4 3"/>
<circle cx="108" cy="15" r="5" fill="#b4c0cd"/>
</g>
<text x="264" y="198" fill="#b4c0cd" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">&#8722; 11</text>
<text x="350" y="116" fill="#e9eef4" font-size="24" text-anchor="middle" font-family="system-ui, sans-serif">&#8722;</text>
<text x="436" y="34" fill="#e9eef4" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Left II[3,2]</text>
<g transform="translate(374,48)">
<rect x="0" y="0" width="124" height="124" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<rect x="0" y="0" width="62" height="93" fill="#8b99a9" fill-opacity="0.38"/>
<line x1="31" y1="0" x2="31" y2="124" stroke="#425164"/><line x1="62" y1="0" x2="62" y2="124" stroke="#425164"/><line x1="93" y1="0" x2="93" y2="124" stroke="#425164"/>
<line x1="0" y1="31" x2="124" y2="31" stroke="#425164"/><line x1="0" y1="62" x2="124" y2="62" stroke="#425164"/><line x1="0" y1="93" x2="124" y2="93" stroke="#425164"/>
<rect x="62" y="31" width="62" height="62" fill="none" stroke="#e9eef4" stroke-width="2" stroke-dasharray="4 3"/>
<circle cx="46" cy="77" r="5" fill="#b4c0cd"/>
</g>
<text x="436" y="198" fill="#b4c0cd" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">&#8722; 17</text>
<text x="522" y="116" fill="#e9eef4" font-size="24" text-anchor="middle" font-family="system-ui, sans-serif">+</text>
<text x="608" y="34" fill="#f2c57c" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Overlap II[1,2]</text>
<g transform="translate(546,48)">
<rect x="0" y="0" width="124" height="124" fill="#1e2732" stroke="#425164" stroke-width="2"/>
<rect x="0" y="0" width="62" height="31" fill="#f2c57c" fill-opacity="0.45"/>
<line x1="31" y1="0" x2="31" y2="124" stroke="#425164"/><line x1="62" y1="0" x2="62" y2="124" stroke="#425164"/><line x1="93" y1="0" x2="93" y2="124" stroke="#425164"/>
<line x1="0" y1="31" x2="124" y2="31" stroke="#425164"/><line x1="0" y1="62" x2="124" y2="62" stroke="#425164"/><line x1="0" y1="93" x2="124" y2="93" stroke="#425164"/>
<rect x="62" y="31" width="62" height="62" fill="none" stroke="#e9eef4" stroke-width="2" stroke-dasharray="4 3"/>
<circle cx="46" cy="15" r="5" fill="#f2c57c"/>
</g>
<text x="608" y="198" fill="#f2c57c" font-size="16" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">+ 7</text>
<text x="350" y="230" fill="#e9eef4" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Dashed target box (rows 2:3, cols 3:4) = 38 &#8722; 11 &#8722; 17 + 7 = 17</text>
</svg><figcaption>Computing the sum of rows 2:3, cols 3:4 from four corners of the integral image. Subtracting the top and left strips removes the overlap corner twice, so $\text{II}[1,2]$ is added back once.</figcaption></figure>

For rows $2:3$, cols $3:4$: $S = \text{II}[3,4] - \text{II}[1,4] - \text{II}[3,2] + \text{II}[1,2] = 38 - 11 - 17 + 7 = 17$ (check: $6+2+4+5 = 17$).

**Invert (0-indexed)** to recover one pixel (treating out-of-bounds entries as $0$): $I(r, c) = \text{II}(r, c) - \text{II}(r-1, c) - \text{II}(r, c-1) + \text{II}(r-1, c-1)$. Given $\text{II} = \begin{bmatrix} 3 & 5 & 6 \\ 4 & 8 & 13 \\ 6 & 12 & 19 \end{bmatrix}$:
- Row 0: $I(0,0) = 3$, $I(0,1) = 5 - 3 = 2$, $I(0,2) = 6 - 5 = 1$.
- Row 1: $I(1,0) = 4 - 3 = 1$, $I(1,1) = 8 - 5 - 4 + 3 = 2$, $I(1,2) = 13 - 6 - 8 + 5 = 4$.
- Row 2: $I(2,0) = 6 - 4 = 2$, $I(2,1) = 12 - 8 - 6 + 4 = 2$, $I(2,2) = 19 - 13 - 12 + 8 = 2$.

Counts across the nine recovered pixels are five $2$s, two $1$s, one $3$, and one $4$ (total sum $19 = \text{II}(2, 2)$). The mode is $2$, and the rarest occurring intensity is $3$ or $4$ (never answer with an absent intensity such as $0$).

{{pyq:6406531862827}}

### Operations and the convolution theorem

- **Point operation:** transforms each pixel individually using only its intensity and global constants (linear contrast stretching, not a local neighbourhood operation).
- **Local operation:** small window (moving average, Gaussian, median, edge kernel).
- **Global operation:** entire image (Fourier transform, histogram equalisation).

Mathematical **convolution** is commutative ($a * b = b * a$) and associative ($(a * b) * c = a * (b * c)$), whereas cross-correlation is not commutative. By the **convolution theorem**, spatial convolution equals element-wise **multiplication** in the frequency domain, never addition:

$$\mathcal{F}(f * g) = \mathcal{F}(f) \cdot \mathcal{F}(g)$$

**PyTorch note:** `torch.mean(x, dim=0, keepdim=True)` averages down rows (one mean per column) and keeps shape `(1, W)` (`[[...]]`). For example, `[[1., 3.], [5., 7.]]` gives `tensor([[3., 5.]])`.

{{pyq:6406531431345}}

## Do not lose marks here

:::trap Common exam traps
- **Bits vs bytes:** divide bit depth by $8$. Do not multiply $H \times W \times C$ by $8$ or $32$.
- **Flip means reverse, not negate:** reversing $[4, 0, -2]$ gives $[-2, 0, 4]$.
- **Gaussian variance addition:** $\sigma_1 = 3, \sigma_2 = 4$ gives $\sqrt{9+16} = 5$, not $7$.
- **1-based median indexing:** on a $5 \times 5$ image, output $(2, 2)$ is the centre patch, $(3, 3)$ is bottom-right.
- **Contrast stretch denominator:** divide by $I_{\max} - I_{\min}$, never by $255$.
- **Histogram range:** multiply by $L$ for $1$ to $L$ inclusive, or $L - 1$ for $0$ to $L - 1$.
- **Integral image corners:** subtract $r_1 - 1$ and $c_1 - 1$, add back $+\text{II}[r_1 - 1, c_1 - 1]$, and never sum entries of $\text{II}$ itself.
- **Separability checks:** factor scalar prefixes and check every sign in every row.
- **Convolution theorem:** frequency multiplication, never addition; watch double negations.
:::

## Two-minute recap

- Memory in bytes is $H \times W \times C \times (b/8)$; RGB uses $C = 3$, `float32` uses $4$ bytes.
- Convolution flips the kernel $180^\circ$; cross-correlation (and PyTorch `Conv2d`) does not.
- Mean and Gaussian filters are linear, separable, low-pass (sum $1$). Successive Gaussians add variances: $\sqrt{\sigma_1^2 + \sigma_2^2}$.
- Median filtering is nonlinear, non-separable, removes salt-and-pepper noise, keeps edges.
- Separable kernels have rank $1$ ($K = v h^\top$), cutting multiplies from $k^2$ to $2k$.
- Zero-sum edge kernels (Sobel, Prewitt, Laplacian) cancel flat regions and count as high-pass in DA5006.
- Contrast stretch scales by $(I_{\max} - I_{\min})$; histogram equalisation scales by CDF onto $[1, L]$ or $[0, L-1]$.
- Box sum: $\text{II}[r_2, c_2] - \text{II}[r_1-1, c_2] - \text{II}[r_2, c_1-1] + \text{II}[r_1-1, c_1-1]$.
- Convolution theorem: $\mathcal{F}(f * g) = \mathcal{F}(f) \cdot \mathcal{F}(g)$.

## Key terms

- **Bit depth**: Bits used to store one intensity value in a channel; divide by 8 for bytes.
- **Cross-correlation**: Sliding dot product with an unflipped kernel, used by PyTorch `Conv2d`.
- **Convolution**: Sliding dot product after flipping the kernel 180 degrees in rows and columns.
- **Gaussian filter**: Bell-shaped linear low-pass smoother with blur width controlled by $\sigma$.
- **Median filter**: Nonlinear, non-separable filter returning the sorted middle value to remove impulse noise.
- **Bilateral filter**: Edge-preserving filter weighting pixels by both spatial distance and intensity difference.
- **Image pyramid**: Multi-scale stack of progressively blurred and downsampled images.
- **Separable kernel**: Rank-1 kernel factoring as $v h^\top$, cutting multiplies from $k^2$ to $2k$.
- **Low-pass filter**: Positive smoothing kernel summing to 1 that keeps flat regions unchanged.
- **High-pass filter**: Zero-sum edge kernel (course convention) that cancels flat regions.
- **Laplacian kernel**: Isotropic zero-sum second-derivative mask with centre $+4$ (or $-4$) for 4-neighbour, or $+8$ (or $-8$) for 8-neighbour.
- **Linear contrast stretching**: Min-max rescaling mapping image extrema linearly to 0 and $L - 1$.
- **Histogram equalisation**: Global remap spreading intensities using the cumulative distribution function.
- **Integral image**: Summed-area table storing top-left prefix sums for four-lookup box sums.
- **Convolution theorem**: Spatial convolution equals element-wise multiplication in the frequency domain.
