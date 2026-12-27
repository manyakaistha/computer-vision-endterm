Images are grids of brightness numbers, and classic feature methods turn them into edges, corners, blobs, and matchable vectors without learning weights. Exams ask you to compute gradients and corner scores, order Canny and SIFT steps, match filters to jobs, and judge invariance claims.

:::pre You need
- **Grids, kernels, blur**: see [the maths page](learn-foundations.html) and [filtering](learn-filtering.html).
- **Derivatives and vector length**: $\partial I/\partial x$ measures rightward change; vector length is $\sqrt{a^2+b^2}$ ([maths page](learn-foundations.html)).
- **$2 \times 2$ matrix basics**: for $\begin{bmatrix}a&b\\c&d\end{bmatrix}$, $\operatorname{tr}=a+d$ and $\det=ad-bc$.
- **Independent trials**: if one trial succeeds with probability $p$, $k$ trials all fail with probability $(1-p)^k$.
:::

## What gets asked

Counts cover the 5 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Total marks | Per part |
| :--- | :--- | :--- | :--- |
| SIFT stages, DoG counts, invariance | 3 of 5 | 6 | 2 |
| Gradients, Sobel, edge orientation | 3 of 5 | 6 | 2 |
| Matching filters to roles | 2 of 5 | 8 | 2 |
| Harris detector, structure tensor | 1 of 5 | 3 | 3 |
| Canny pipeline | 1 of 5 | 2 | 2 |

Older 2024 end terms (2 papers, 10 marks) and quizzes also test classic descriptors and matching tools (`SURF`, `MSER`, `RANSAC`, `BoW`, `VLAD`, pyramid matching, optical flow), summarized in the final table.

## Image gradients, Sobel, and edge direction

The image gradient points where brightness increases fastest, like walking uphill on a height map. With $x$ pointing right and $y$ pointing down (the paper convention):

$$\nabla I(x,y) = \begin{bmatrix} I_x \\ I_y \end{bmatrix} = \begin{bmatrix} \partial I/\partial x \\ \partial I/\partial y \end{bmatrix}, \quad |\nabla I|=\sqrt{I_x^2+I_y^2}, \quad \theta=\operatorname{atan2}(I_y,I_x)$$

The papers also write $\theta = \tan^{-1}(I_y/I_x)$.

**Edge direction differs from gradient direction.** Along an ideal straight edge, brightness stays constant. A curve of constant brightness is an **isophote**, so the derivative along the edge tangent is $0$. Therefore $\nabla I$ points **normal (perpendicular)** to the edge:

- Vertical edge (changes along $x$): $\nabla I=(I_x,0)$.
- Horizontal edge (changes along $y$): $\nabla I=(0,I_y)$.
- Diagonal edge (changes along both): $\nabla I=(I_x,I_y)$.

<figure><svg viewBox="0 0 700 230" font-family="system-ui, -apple-system, sans-serif" role="img" aria-label="Edge boundary versus gradient vector for vertical edge, horizontal edge, and corner"><defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker></defs><text x="125" y="28" fill="#e9eef4" font-size="16" font-weight="600" text-anchor="middle">Vertical edge</text><rect x="25" y="42" width="100" height="140" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="125" y="42" width="100" height="140" fill="#3a4c60" stroke="#425164" stroke-width="1.5"/><line x1="125" y1="42" x2="125" y2="182" stroke="#f2c57c" stroke-width="4"/><line x1="65" y1="112" x2="180" y2="112" stroke="#5cd6b8" stroke-width="3.5" marker-end="url(#arr)"/><text x="125" y="210" fill="#b4c0cd" font-size="15" text-anchor="middle">Ix &#8800; 0,  Iy = 0</text><text x="350" y="28" fill="#e9eef4" font-size="16" font-weight="600" text-anchor="middle">Horizontal edge</text><rect x="250" y="42" width="200" height="70" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="250" y="112" width="200" height="70" fill="#3a4c60" stroke="#425164" stroke-width="1.5"/><line x1="250" y1="112" x2="450" y2="112" stroke="#f2c57c" stroke-width="4"/><line x1="350" y1="62" x2="350" y2="162" stroke="#5cd6b8" stroke-width="3.5" marker-end="url(#arr)"/><text x="350" y="210" fill="#b4c0cd" font-size="15" text-anchor="middle">Ix = 0,  Iy &#8800; 0</text><text x="575" y="28" fill="#e9eef4" font-size="16" font-weight="600" text-anchor="middle">Corner</text><rect x="475" y="42" width="200" height="140" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="575" y="112" width="100" height="70" fill="#3a4c60" stroke="none"/><polyline points="575,182 575,112 675,112" fill="none" stroke="#f2c57c" stroke-width="4"/><line x1="530" y1="152" x2="615" y2="152" stroke="#5cd6b8" stroke-width="3.5" marker-end="url(#arr)"/><line x1="632" y1="70" x2="632" y2="142" stroke="#5cd6b8" stroke-width="3.5" marker-end="url(#arr)"/><text x="575" y="210" fill="#b4c0cd" font-size="15" text-anchor="middle">Ix &#8800; 0,  Iy &#8800; 0</text></svg><figcaption>Figure 1. Edge boundaries (gold) versus gradient vectors (teal). Moving along the edge sees zero intensity change, so the gradient crosses it at 90 degrees.</figcaption></figure>

### Gradient by hand

Given neighbors $I(x-1,y)=40$, $I(x+1,y)=100$, $I(x,y-1)=50$, $I(x,y+1)=130$ and central difference $[-1,0,1]$:

$$I_x = 100 - 40 = 60, \quad I_y = 130 - 50 = 80, \quad |\nabla I| = \sqrt{60^2 + 80^2} = 100$$

The gradient angle is $\theta = \operatorname{atan2}(80, 60) = 53.13^\circ$. The edge tangent runs perpendicular at $53.13^\circ + 90^\circ = 143.13^\circ$. Halving the difference gives $(30, 40)$, magnitude $50$, and the same angle.

Differentiation multiplies each Fourier component's magnitude by its frequency magnitude (for example, $|2\pi u|$ along $x$), amplifying **high** frequencies. Random noise also has the largest noise-to-signal ratio at **high** frequencies, so the fix is **smoothing** with a Gaussian before differentiating.

### Sobel operator

Sobel combines a central difference $[-1,0,1]$ along one axis with smoothing $[1,2,1]^\top$ along the other:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \qquad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

Correlating with patch $P = \begin{bmatrix} 10 & 20 & 60 \\ 10 & 30 & 70 \\ 10 & 30 & 80 \end{bmatrix}$:

- $G_x = (60-10) + 2(70-10) + (80-10) = 50 + 120 + 70 = 240$.
- $G_y = (10+60+80) - (10+40+60) = 150 - 110 = 40$.
- $|G| = \sqrt{240^2+40^2} = 243.31$ and $\theta = \operatorname{atan2}(40,240) = 9.46^\circ$.

Sobel estimates first-order derivatives, not second derivatives or corner scores.

{{pyq:6406532136820}}

## Laplacian, LoG, DoG, and matching filters to their role

On a smooth edge, the **first derivative** reaches a **peak** where slope is steepest, while the **second derivative** flips sign through that point (**zero crossing**).

For the 1D ramp $[0, 0, 15, 50, 85, 100, 100]$:

- First differences: $[0, 15, 35, 35, 15, 0]$ (peak at the edge).
- Second differences: $[15, 20, 0, -20, -15]$ (zero crossing from $+20$ to $-20$).

The **Laplacian** is the isotropic second-order derivative:

$$\nabla^2 I = I_{xx} + I_{yy}, \qquad L = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$

On a flat patch of $20$s, $L$ gives $0$. On a bright center $\begin{bmatrix}10&10&10\\10&90&10\\10&10&10\end{bmatrix}$, it gives $4(10)-4(90)=-320$. Because second derivatives strongly amplify noise, smooth with Gaussian $G_\sigma$ first:

- **Laplacian of Gaussian (LoG)**: convolve with $\nabla^2 G_\sigma$. Zero crossings mark edges; scale extrema detect **blobs** matching $\sigma$.
- **Difference of Gaussians (DoG)**: subtract two nearby Gaussian blurs. From the heat equation $\partial G/\partial\sigma = \sigma\nabla^2 G$:

$$D(x,y,\sigma) = G(x,y,k\sigma) - G(x,y,\sigma) \approx (k-1)\sigma^2\nabla^2 G$$

Since $\nabla^2 G_\sigma(0,0) = -1/(\pi\sigma^4)$, at $(0,0)$ with $\sigma=1$ and $k=1.05$, DoG equals $\frac{1}{2\pi}(1/1.05^2 - 1) = -0.01480$, close to $(0.05)(1)^2(-1/\pi) = -0.01592$ (about $7\%$ off).

| Filter / structure | Form | Edge rule / output | Main job |
| :--- | :--- | :--- | :--- |
| Gaussian | Bell-curve low-pass | Weighted average | Edge smoothing |
| Sobel | $3\times 3$ 1st deriv | $(G_x, G_y)$ gradients | Basic edge detection |
| 1st deriv of Gaussian | Smooth + 1st deriv | High gradient peaks | Noise-robust edges |
| 2nd deriv / LoG | Smooth + 2nd deriv | Zero crossings | Edges and blobs |
| DoG | $G_{k\sigma}-G_\sigma$ | Approximates LoG | Fast blob / SIFT detection |
| Gabor filter | Gaussian $\times$ sinusoid (sometimes written "Gaussian + Sinusoid") | Oriented frequency | Texture patterns |
| Filter banks | Set of oriented filters | Multi-band responses | Texture representation |
| Image pyramid | Resized blurred inputs | Multi-resolution stack | Classic scale keypoints (not CNN feature pyramid) |

{{pyq:6406531422536}}

## Canny edge detection step by step

**Canny** is a fixed, hand-crafted five-step pipeline (not data-driven or learned):

1. **Gaussian smoothing**: blur with $G_\sigma$ to suppress pixel noise.
2. **Gradient magnitude and direction**: compute $|G|$ and $\theta$ (typically with Sobel).
3. **Non-maximum suppression (NMS)**: keep a pixel only if it exceeds both neighbors along $\theta$, thinning ridges to 1 pixel.
4. **Double thresholding**: classify survivors with low $T_L$ and high $T_H$: $|G|\ge T_H$ is **strong**; $T_L\le |G|<T_H$ is **weak**; $|G|<T_L$ is **no edge**.
5. **Hysteresis (connect components)**: keep weak pixels only if linked to a strong pixel.

**Tuning $\sigma$, $T_L$, and $T_H$:**

- Larger $\sigma$: stronger blur, fewer noise edges, **coarse** (wide) edges, weaker localization.
- Smaller $\sigma$: light blur, **fine** edges, sharper localization, more noise.
- Higher $T_H$: breaks true weaker contours. Lower $T_L$: lets noise attach near strong edges.

**Worked 1D strip.** Row $[10,35,72,48,18,42,30]$ with horizontal gradient, $T_L=25$, $T_H=60$:

- NMS keeps local peaks only: $[0,0,72,0,0,42,0]$.
- Thresholding marks index 2 ($72$) **strong**, index 5 ($42$) **weak**, and zeros **no edge**.
- Hysteresis keeps index 5 only if it touches a strong pixel in a neighboring row.

{{pyq:6406531422537}}

## Harris corner detector and the structure tensor

Sliding a small window along a straight edge looks unchanged (**aperture ambiguity**). Sliding over a **corner** changes brightness in two orthogonal directions, pinning down the location uniquely. Harris measures this using the $2\times 2$ **structure tensor** (second-moment matrix) over a weighted window $W$:

$$M = \sum_{(x,y)\in W} w(x,y) \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$$

Its eigenvalues $\lambda_1, \lambda_2 \ge 0$ measure intensity variation along two orthogonal axes.

### Eigenvalues of a $2 \times 2$ symmetric matrix

Use $\lambda_1+\lambda_2=\operatorname{tr}(M)$ and $\lambda_1\lambda_2=\det(M)$, solving $\lambda^2-\operatorname{tr}(M)\lambda+\det(M)=0$. For $M=\begin{bmatrix}6&2\\2&3\end{bmatrix}$, $\operatorname{tr}=9$ and $\det=14$, so $(\lambda-7)(\lambda-2)=0$ gives $\lambda_{\max}=7$, $\lambda_{\min}=2$.

:::note Course straightness convention
The 2024 to 2025 quizzes define straightness as $\lambda_{\min}/\lambda_{\max}$ ($2/7\approx 0.286$ above; keep the sign if $\lambda_{\min}<0$ in a synthetic matrix). The May 2026 quiz prints $(\lambda_{\min}-\lambda_{\max})/(\lambda_{\max}+\lambda_{\min})$ ($-5/9\approx -0.556$ above). Follow the printed formula.
:::

### Eigenvalue cases and response $R$

Harris avoids explicit eigenvalues with $k\in[0.04,0.06]$:

$$R = \det(M) - k\,\operatorname{tr}(M)^2 = \lambda_1\lambda_2 - k(\lambda_1+\lambda_2)^2$$

With $\lambda_1$ measuring change along $x$ and $\lambda_2$ along $y$ for axis-aligned regions:

| Region | Eigenvalues | Score $R$ |
| :--- | :--- | :--- |
| Flat | $\lambda_1, \lambda_2$ both small | $\lvert R \rvert$ small |
| Vertical edge | $\lambda_1 \gg \lambda_2$ | Large negative ($R<0$) |
| Horizontal edge | $\lambda_2 \gg \lambda_1$ | Large negative ($R<0$) |
| Corner | $\lambda_1, \lambda_2$ both large | Large positive ($R\gg 0$) |

With $k=0.04$:

| Case | $M$ | $\lambda_1,\lambda_2$ | $\det$ | $\operatorname{tr}$ | $R$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Flat | $\begin{bmatrix}2&0\\0&2\end{bmatrix}$ | $2,2$ | $4$ | $4$ | $3.36$ |
| Edge | $\begin{bmatrix}100&0\\0&4\end{bmatrix}$ | $100,4$ | $400$ | $104$ | $-32.64$ |
| Corner (diag) | $\begin{bmatrix}50&0\\0&50\end{bmatrix}$ | $50,50$ | $2500$ | $100$ | $2100.00$ |
| Corner (coupled) | $\begin{bmatrix}50&10\\10&50\end{bmatrix}$ | $60,40$ | $2400$ | $100$ | $2000.00$ |

From pixels: take a $5\times 5$ image of $0$s with a $3\times 3$ block of $10$s at bottom-right. Central differences $[-1,0,1]$ on the centered $3\times 3$ window with uniform weights $w=1$ give:

$$I_x = \begin{bmatrix}0&0&0\\10&10&0\\10&10&0\end{bmatrix}, \quad I_y = \begin{bmatrix}0&10&10\\0&10&10\\0&0&0\end{bmatrix}, \quad M = \begin{bmatrix}400&100\\100&400\end{bmatrix}$$

Here $\sum I_x^2 = \sum I_y^2 = 4(10^2) = 400$, and only the center entry has both $I_x=10$ and $I_y=10$, so $\sum I_x I_y = 100$. With $\lambda_1=500$, $\lambda_2=300$, $\det=150{,}000$, and $\operatorname{tr}=800$: $R = 150{,}000 - 0.04(800^2) = 124{,}400$.

{{pyq:6406532136831}}

## SIFT stages, invariance, and the 128-number descriptor

Harris breaks when scale changes. **SIFT** (Scale-Invariant Feature Transform) handles **scale** and **rotation** changes in five ordered steps (quizzes often merge steps 2 and 3 into a single "localization" stage):

| Step | Action | What it gives |
| :--- | :--- | :--- |
| 1. Scale-space extrema | Build DoG pyramid (approx. LoG); compare pixel to $26$ neighbors in $(x,y,\sigma)$. | **Scale** and **shift** invariance. |
| 2. Localization | Fit 3D quadratic Taylor expansion; drop low-contrast points. | Sub-pixel accuracy, noise rejection. |
| 3. Edge rejection | Check $2\times 2$ Hessian (second-derivative matrix) eigenvalue ratio; drop edge points. | Removes unstable boundary points. |
| 4. Orientation | Histogram of nearby gradient angles; assign dominant peak $\theta_0$. | **Rotation** invariance (runs after filtering). |
| 5. Descriptor | Align patch to $\theta_0$ (subtract $\theta_0$ from local angles); pool $4\times 4$ cells $\times 8$ bins; normalize and clamp. | Linear **illumination** and moderate **viewpoint** robustness. |

**DoG octave counts.** An octave with $n$ Gaussian scales ($k^0\sigma$ to $k^{n-1}\sigma$) gives **$n-1$ DoG images** and **$n-3$ interior DoG layers** for 3D extrema. For $n=6$: $6$ blurred images $\to$ $5$ DoG outputs $\to$ $3$ checked layers. Image size $N\times N$ and multiplier $k$ do not change these counts.

**Rotation cancellation.** Subtracting $\theta_0$ from every local gradient angle $\phi$ stores $\phi-\theta_0$. If $\phi=115^\circ$, $\theta_0=40^\circ$, and the image rotates by $+35^\circ$:

$$(115^\circ+35^\circ)-(40^\circ+35^\circ) = 150^\circ-75^\circ = 75^\circ$$

Neither scale-space detection nor descriptor normalization gives rotation invariance; relative orientation does.

**The 128 numbers.** SIFT divides the rotated patch into $4\times 4=16$ cells, each holding an $8$-bin Gaussian-weighted gradient histogram ($45^\circ$ per bin): $4\times 4\times 8 = 128$ values. Using gradients cancels additive brightness ($I+c$). Dividing by $L_2$ norm cancels multiplicative contrast ($aI$); clamping (typically at $0.2$) limits glare, followed by renormalization. On $v=[0.8,0.2,0.1]$:

- Unit norm: $[0.9631, 0.2408, 0.1204]$ (identical for $2v$).
- Clamp at $0.2$: $[0.2, 0.2, 0.1204]$.
- Renormalize: $[0.6506, 0.6506, 0.3916]$.

<figure><svg viewBox="0 0 700 250" font-family="system-ui, -apple-system, sans-serif" role="img" aria-label="SIFT DoG octave with 6 Gaussian images yielding 5 DoG layers and 3 extrema layers, alongside the 4 by 4 by 8 descriptor grid"><defs><marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker><marker id="arr2t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker></defs><text x="188" y="28" fill="#e9eef4" font-size="16" font-weight="600" text-anchor="middle">One DoG octave (n = 6)</text><rect x="26" y="48" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="26" y="75" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="26" y="102" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="26" y="129" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="26" y="156" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="26" y="183" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="68" y="64" fill="#e9eef4" font-size="15" text-anchor="middle">G0</text><text x="68" y="91" fill="#e9eef4" font-size="15" text-anchor="middle">G1</text><text x="68" y="118" fill="#e9eef4" font-size="15" text-anchor="middle">G2</text><text x="68" y="145" fill="#e9eef4" font-size="15" text-anchor="middle">G3</text><text x="68" y="172" fill="#e9eef4" font-size="15" text-anchor="middle">G4</text><text x="68" y="199" fill="#e9eef4" font-size="15" text-anchor="middle">G5</text><line x1="118" y1="126" x2="152" y2="126" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr2)"/><text x="135" y="116" fill="#b4c0cd" font-size="15" text-anchor="middle">diff</text><rect x="160" y="61" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="160" y="88" width="84" height="22" rx="4" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><rect x="160" y="115" width="84" height="22" rx="4" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><rect x="160" y="142" width="84" height="22" rx="4" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><rect x="160" y="169" width="84" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="202" y="77" fill="#b4c0cd" font-size="15" text-anchor="middle">DoG 0</text><text x="202" y="104" fill="#5cd6b8" font-size="15" text-anchor="middle">DoG 1</text><text x="202" y="131" fill="#5cd6b8" font-size="15" text-anchor="middle">DoG 2</text><text x="202" y="158" fill="#5cd6b8" font-size="15" text-anchor="middle">DoG 3</text><text x="202" y="185" fill="#b4c0cd" font-size="15" text-anchor="middle">DoG 4</text><path d="M 252 90 L 262 90 L 262 162 L 252 162" fill="none" stroke="#5cd6b8" stroke-width="2"/><text x="272" y="114" fill="#5cd6b8" font-size="15">3 interior</text><text x="272" y="133" fill="#5cd6b8" font-size="15">extrema</text><text x="272" y="152" fill="#5cd6b8" font-size="15">layers</text><text x="188" y="232" fill="#b4c0cd" font-size="15" text-anchor="middle">6 Gaussian &#8594; 5 DoG &#8594; 3 checked</text><line x1="372" y1="22" x2="372" y2="236" stroke="#425164" stroke-width="1.5" stroke-dasharray="5,5"/><text x="536" y="28" fill="#e9eef4" font-size="16" font-weight="600" text-anchor="middle">Descriptor: 4 &#215; 4 &#215; 8 = 128</text><rect x="404" y="54" width="144" height="144" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/><line x1="440" y1="54" x2="440" y2="198" stroke="#425164" stroke-width="1.5"/><line x1="476" y1="54" x2="476" y2="198" stroke="#425164" stroke-width="1.5"/><line x1="512" y1="54" x2="512" y2="198" stroke="#425164" stroke-width="1.5"/><line x1="404" y1="90" x2="548" y2="90" stroke="#425164" stroke-width="1.5"/><line x1="404" y1="126" x2="548" y2="126" stroke="#425164" stroke-width="1.5"/><line x1="404" y1="162" x2="548" y2="162" stroke="#425164" stroke-width="1.5"/><rect x="476" y="90" width="36" height="36" fill="#274046" stroke="#5cd6b8" stroke-width="2.5"/><line x1="514" y1="108" x2="584" y2="108" stroke="#5cd6b8" stroke-width="2" marker-end="url(#arr2t)"/><rect x="592" y="80" width="84" height="84" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><g transform="translate(634,122)" stroke="#f2c57c" stroke-width="2.2"><line x1="0" y1="0" x2="26" y2="0"/><line x1="0" y1="0" x2="18" y2="-18"/><line x1="0" y1="0" x2="0" y2="-28"/><line x1="0" y1="0" x2="-15" y2="-15"/><line x1="0" y1="0" x2="-22" y2="0"/><line x1="0" y1="0" x2="-12" y2="12"/><line x1="0" y1="0" x2="0" y2="20"/><line x1="0" y1="0" x2="16" y2="16"/></g><circle cx="634" cy="122" r="3.5" fill="#e9eef4"/><text x="634" y="188" fill="#f2c57c" font-size="15" text-anchor="middle">8 bins</text><text x="536" y="232" fill="#b4c0cd" font-size="15" text-anchor="middle">16 cells &#215; 8 bins = 128 values</text></svg><figcaption>Figure 2. Left: $n = 6$ Gaussian scales yield $5$ DoG layers and $3$ interior extrema layers. Right: rotated $4 \times 4$ grid with $8$ orientation bins per cell ($128$ values).</figcaption></figure>

SIFT is not fully affine-invariant without error; severe camera tilt needs ASIFT, which can still show matching error under extreme distortion.

{{pyq:6406532136821}}

## Other descriptors and matching tools in one table

| Method | What it is for | Invariant / robust to |
| :--- | :--- | :--- |
| SURF | Fast local detector/descriptor (~3$\times$ faster; box filters, 64-D Haar) | Scale, rotation, shift, lighting (weaker than SIFT on large warps) |
| PCA-SIFT | Compressed SIFT below 128 dimensions | Same core transforms as SIFT |
| ASIFT | Matching under severe camera tilt | Full affine viewpoint changes |
| Gabor filter | Oriented texture filter (Gaussian $\times$ sinusoid) | Specific scale and angle (not rotation-invariant alone) |
| MSER | Stable blobs via component tree of nested thresholds | Affine brightness, moderate viewpoint |
| BoW | Histogram of visual-word counts (length $K$) | Feature order and $(x,y)$ layout |
| VLAD | Summed residuals $x-c_k$ per visual word (length $K\times d$) | Feature order and $(x,y)$ layout |
| Pyramid matching | Multi-resolution histogram intersection matching | Resolution shifts, coarse layout |
| Optical flow | Dense frame motion (weighted squared difference, smoothness) | Small shifts under constant brightness |
| RANSAC | Model fitting with minimal samples ($n$ points) | High outlier rates (unlike least squares) |

Two quick checks:

- **BoW vs VLAD**: for $K=512$ visual words and $M=800$ descriptors of size $d=128$, BoW has length $K=512$ and VLAD has length $512\times 128=65{,}536$. Neither standard version stores $(x,y)$ coordinates (Spatial Pyramid Matching adds layout). Large-scale image retrieval looks up visual words with an **inverted file index**.
- **RANSAC**: with $12$ inliers in $30$ points ($w=0.4$), $n=2$, $k=5$ trials: failure probability is $(1-0.4^2)^5 = 0.84^5 \approx 0.4182$.

{{pyq:640653904310}}

## Do not lose marks here

- **Gradient direction**: not along the edge or isophote. It is **perpendicular**: horizontal edge gives $(0,I_y)$, vertical gives $(I_x,0)$.
- **Edge rules**: not low gradient. Edges occur at **first-derivative peaks** and **second-derivative zero crossings** (LoG).
- **Canny order and type**: not NMS first, not data-driven. Order is smooth $\to$ gradients $\to$ NMS $\to$ double threshold $\to$ hysteresis (hand-crafted).
- **Gaussian $\sigma$**: larger $\sigma$ does not sharpen edges or raise noise. It yields **coarse** edges and fewer noise false alarms.
- **SIFT order**: do not assign orientation before filtering. Order is DoG extrema $\to$ Taylor localization $\to$ Hessian edge rejection $\to$ orientation $\to$ descriptor.
- **DoG count**: $n$ Gaussian scales give **$n-1$ DoG images**, not $n$ and not $n-3$ (extrema layers).
- **SIFT rotation**: not scale space or normalization. Subtracting dominant orientation $\theta_0$ gives rotation invariance.
- **Pyramids**: classical keypoints use an **image pyramid**, not a CNN feature pyramid.

## Two-minute recap

- $\nabla I=(I_x,I_y)$ has length $\sqrt{I_x^2+I_y^2}$, angle $\operatorname{atan2}(I_y,I_x)$, and is normal to edges.
- Derivatives boost **high** frequencies where noise dominates, so smooth with a Gaussian first.
- Sobel gives $3\times 3$ first derivatives; LoG uses zero crossings and is approximated by DoG.
- Canny runs smooth $\to$ gradients $\to$ NMS $\to$ double threshold ($T_L,T_H$) $\to$ hysteresis; large $\sigma$ = coarse, small $\sigma$ = fine.
- Harris uses $R=\det(M)-k\operatorname{tr}(M)^2$: corner $R\gg 0$, edge $R<0$, flat $|R|$ small.
- SIFT runs DoG $\to$ Taylor $\to$ Hessian $\to$ orientation $\to$ 128-D descriptor ($4\times 4\times 8$); $n$ scales give $n-1$ DoG layers.
- SIFT resists scale, rotation (via $\theta_0$), shift, and linear brightness, not exact affine warps.
- BoW length is $K$, VLAD is $K\times d$, RANSAC failure is $(1-w^n)^k$, optical flow uses weighted SSD.

## Key terms

- **Image gradient**: Vector $(I_x, I_y)$ pointing toward fastest brightness increase, perpendicular to any local edge.
- **Isophote**: Curve of constant image intensity where the directional derivative equals zero.
- **Sobel operator**: Pair of $3\times 3$ kernels estimating horizontal and vertical first derivatives with smoothing.
- **Laplacian of Gaussian (LoG)**: Laplacian of a Gaussian kernel, detecting edges at zero crossings and blobs across scales.
- **Difference of Gaussians (DoG)**: Difference of two nearby Gaussian blurs that cheaply approximates scale-normalized LoG.
- **Gabor filter**: Gaussian envelope multiplied by a complex sinusoid for oriented texture analysis.
- **Non-maximum suppression (NMS)**: Thinning step keeping only local gradient maxima along the gradient direction.
- **Hysteresis thresholding**: Keeping weak edge candidates only when connected to strong edges above the high threshold.
- **Structure tensor**: Symmetric $2\times 2$ matrix of summed gradient products inside a local window.
- **Harris response**: Cornerness score $R=\det(M)-k\,\operatorname{tr}(M)^2$, positive at corners and negative on edges.
- **SIFT**: Scale-Invariant Feature Transform, a 128-D gradient descriptor robust to scale, rotation, and linear lighting.
- **SURF**: Faster SIFT alternative built with integral images, box filters, and Haar wavelets.
- **MSER**: Maximally Stable Extremal Regions, blobs stable across intensity thresholds via a component tree.
- **Bag of Words (BoW)**: Fixed-length histogram of length $K$ counting descriptors assigned to each visual word.
- **VLAD**: Fixed-length $K\times d$ vector summing residuals $x-c_k$ inside each visual-word cluster.
- **RANSAC**: Iterative model fitter using minimal random subsets to ignore high outlier fractions.
