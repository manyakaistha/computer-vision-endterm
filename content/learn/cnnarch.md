CNNs grew from five-layer digit readers into deep, mobile, multi-branch models, and you also adapt them to small datasets and inspect what they see. The exam tests each architecture's core idea, cost-saving arithmetic, fine-tuning choices, and visualisation methods.

:::pre You need
- Image tensors `[C, H, W]`, sliding kernels, and parameter counts: [the maths page](learn-foundations.html) and [CNN sizing](learn-cnnsize.html).
- Derivatives, the chain rule, and backpropagation: [the maths page](learn-foundations.html).
- ReLU outputs $\max(0, z)$, with derivative $1$ for $z > 0$ and $0$ otherwise.
- Global average pooling (GAP) averages each channel spatially: `[C, H, W]` to `[C, 1, 1]`.
- Vector dot products and matrix multiplication.
:::

## What gets asked

Counts below cover the 5 end-term papers from May 2025 to May 2026.

| Pattern | Frequency | Marks |
| :--- | :--- | :--- |
| Architecture designs and cost trade-offs | 2 of 5 papers (7 marks) | 2 to 3 |
| Transfer learning and fine-tuning | 1 of 5 papers (2 marks) | 2 |
| ResNet and skip connections | 1 of 5 papers (2 marks) | 2 |

Older 2024 end terms and 2024 to 2026 quizzes also test CNN visualisation (`gradcam-and-saliency`, 4 end-term questions in 2024) and neural style transfer (1 end-term question in 2024).

## Landmark CNN architectures

Exams often match architectures to their defining idea or test true/false details. Memorise this table.

| Architecture | One idea to remember | Tested detail |
| :--- | :--- | :--- |
| LeNet | Conv + pooling + FC stack for digits | Weight sharing reuses each kernel across space |
| AlexNet | ReLU, Dropout, and Local Response Normalization (LRN) | 5 conv + 3 FC layers; LRN is fixed, not trainable |
| VGG | Uniform stacks of $3 \times 3$ convolutions | Two $3 \times 3$ match $5 \times 5$ with fewer weights |
| Inception (GoogLeNet) | Parallel branches with $1 \times 1$ bottlenecks | Concatenates $1 \times 1$, $3 \times 3$, $5 \times 5$, and pool |
| ResNet | Additive skip connections $y = F(x) + x$ | ResNet-50 uses $1 \times 1, 3 \times 3, 1 \times 1$ bottlenecks |
| DenseNet | Dense concatenation `[x0, x1, ...]` | Every layer reads all earlier feature maps |
| MobileNet (V1) | Depthwise separable convolutions | Splits spatial filtering and $1 \times 1$ channel mixing |
| EfficientNet | Compound scaling of depth, width, resolution | Uses MBConv (depthwise separable) blocks |

Key facts to keep straight:

- **Weight sharing.** Every CNN layer reuses the exact same kernel weights at every spatial location, which reduces parameters and enforces translation equivariance.
- **AlexNet params vs compute.** It has ~60M to 62M parameters (5 conv, 3 FC). Weight sharing leaves conv layers with ~5% to 6% of parameters, yet sliding kernels over large feature maps makes conv layers perform over 90% of FLOPs (floating-point operations).
- **AlexNet LRN.** Divides activations using squared neighbouring channel outputs (lateral inhibition) with fixed constants ($k = 2, n = 5, \alpha = 10^{-4}, \beta = 0.75$) and zero learned weights.
- **VGG $3 \times 3$ stacks.** With $C$ input and output channels at stride 1, two $3 \times 3$ convs match a $5 \times 5$ receptive field using $18C^2$ weights instead of $25C^2$ (28.0% fewer), and three match $7 \times 7$ using $27C^2$ instead of $49C^2$ (44.9% fewer), with extra ReLUs.

{{pyq:6406531422538}}

## Inception bottlenecks and cheaper convolutions

Large $3 \times 3$ or $5 \times 5$ filters over many channels are expensive. Inception shrinks channels first; MobileNet splits space from channels.

### Inception's $1 \times 1$ convolutions

An Inception module runs $1 \times 1$, $3 \times 3$, $5 \times 5$, and pooling branches in parallel and concatenates their outputs along channels. A $1 \times 1$ conv at stride 1 never changes $H$ or $W$; it mixes channels at each pixel and adds a ReLU nonlinearity. Placed before a $3 \times 3$ or $5 \times 5$ filter, it acts as a channel bottleneck ($C_{\text{in}} \to C_{\text{mid}}$).

**Worked example.** Input $28 \times 28 \times 192$, $5 \times 5$ output $28 \times 28 \times 32$ (no bias):

- Without bottleneck: $25 \times 192 \times 32 = 153{,}600$ weights ($120{,}422{,}400$ multiply-adds).
- With $1 \times 1$ bottleneck to $C_{\text{mid}} = 16$: $(1 \times 192 \times 16) + (25 \times 16 \times 32) = 3{,}072 + 12{,}800 = 15{,}872$ weights ($12{,}443{,}648$ multiply-adds).
- Savings: $153{,}600 / 15{,}872 \approx 9.68\times$ cheaper.

### Depthwise separable convolutions

A standard $K \times K$ conv costs $K^2 C_{\text{in}} C_{\text{out}}$ weights (no bias). MobileNet splits it into:

1. **Depthwise conv:** one $K \times K$ filter per input channel, costing $K^2 C_{\text{in}}$ (no channel mixing).
2. **Pointwise conv:** a $1 \times 1$ filter mixing channels to any desired $C_{\text{out}}$, costing $C_{\text{in}} C_{\text{out}}$.

It does not eliminate channel mixing or force $C_{\text{out}} = C_{\text{in}}$. The ratio is:

$$\frac{K^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}}{K^2 C_{\text{in}} C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{K^2}$$

**Worked example.** For $K = 3, C_{\text{in}} = 64, C_{\text{out}} = 128$: standard costs $9 \times 64 \times 128 = 73{,}728$ weights; depthwise ($576$) plus pointwise ($8{,}192$) costs $8{,}768$ weights. Ratio $8{,}768 / 73{,}728 \approx 0.1189$ ($8.41\times$ cheaper). For $K = 3$ and large $C_{\text{out}}$, savings approach $8\times$ to $9\times$.

### EfficientNet compound scaling

EfficientNet scales depth, width, and resolution together via one coefficient $\phi$:

$$d = \alpha^\phi, \quad w = \beta^\phi, \quad r = \gamma^\phi, \qquad \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$$

Doubling width or resolution quadruples FLOPs (hence the squares), while doubling depth doubles FLOPs. With $\alpha = 1.2, \beta = 1.1, \gamma = 1.15$, $\alpha \beta^2 \gamma^2 \approx 1.92$. At $\phi = 2$: $d = 1.44, w = 1.21, r = 1.3225$, roughly quadrupling compute ($3.69 \approx 2^2$).

{{pyq:640653821594}}

## Why skip connections help

Very deep plain CNNs often have **higher training error** than shallower ones. This is the **degradation problem**, not overfitting (overfitting lowers training error and raises validation error).

<figure><svg viewBox="0 0 700 236" role="img" aria-label="Comparison of ResNet, DenseNet, and Inception blocks" font-family="sans-serif"><defs><marker id="arw" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8b99a9"/></marker><marker id="arwh" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#5cd6b8"/></marker><marker id="arwy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#f2c57c"/></marker></defs><text x="115" y="24" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="bold">ResNet (add)</text><rect x="65" y="42" width="100" height="32" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="115" y="63" text-anchor="middle" fill="#e9eef4" font-size="15">x</text><line x1="115" y1="74" x2="115" y2="96" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arw)"/><rect x="45" y="98" width="140" height="38" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="115" y="122" text-anchor="middle" fill="#e9eef4" font-size="15">F(x) convs</text><line x1="115" y1="136" x2="115" y2="156" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arw)"/><circle cx="115" cy="176" r="18" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="115" y="182" text-anchor="middle" fill="#5cd6b8" font-size="20" font-weight="bold">+</text><path d="M 165 58 L 204 58 L 204 176 L 136 176" fill="none" stroke="#5cd6b8" stroke-width="2" marker-end="url(#arwh)"/><text x="197" y="116" text-anchor="end" fill="#5cd6b8" font-size="15">x</text><text x="115" y="220" text-anchor="middle" fill="#b4c0cd" font-size="15">F(x) + x</text><line x1="230" y1="12" x2="230" y2="226" stroke="#425164" stroke-width="1" stroke-dasharray="4,4"/><text x="348" y="24" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="bold">DenseNet (concat)</text><rect x="298" y="42" width="100" height="32" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="348" y="63" text-anchor="middle" fill="#e9eef4" font-size="15">x0</text><line x1="348" y1="74" x2="348" y2="96" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arw)"/><rect x="288" y="98" width="120" height="36" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="348" y="121" text-anchor="middle" fill="#e9eef4" font-size="15">Layer 1 to x1</text><line x1="348" y1="134" x2="348" y2="156" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arw)"/><rect x="278" y="158" width="140" height="36" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/><text x="348" y="181" text-anchor="middle" fill="#f2c57c" font-size="15">Concat [x0, x1]</text><path d="M 298 58 L 254 58 L 254 176 L 275 176" fill="none" stroke="#f2c57c" stroke-width="2" marker-end="url(#arwy)"/><text x="271" y="116" text-anchor="middle" fill="#f2c57c" font-size="15">x0</text><text x="348" y="220" text-anchor="middle" fill="#b4c0cd" font-size="15">more channels</text><line x1="466" y1="12" x2="466" y2="226" stroke="#425164" stroke-width="1" stroke-dasharray="4,4"/><text x="583" y="24" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="bold">Inception (branches)</text><rect x="533" y="42" width="100" height="28" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="583" y="61" text-anchor="middle" fill="#e9eef4" font-size="15">Input</text><line x1="553" y1="70" x2="508" y2="90" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><line x1="573" y1="70" x2="564" y2="90" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><line x1="595" y1="70" x2="618" y2="90" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><line x1="615" y1="70" x2="664" y2="90" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><rect x="480" y="92" width="46" height="28" rx="5" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="503" y="111" text-anchor="middle" fill="#5cd6b8" font-size="15">1x1</text><rect x="532" y="92" width="52" height="28" rx="5" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="558" y="111" text-anchor="middle" fill="#5cd6b8" font-size="15">1x1</text><rect x="590" y="92" width="52" height="28" rx="5" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="616" y="111" text-anchor="middle" fill="#5cd6b8" font-size="15">1x1</text><rect x="648" y="92" width="44" height="28" rx="5" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="670" y="111" text-anchor="middle" fill="#e9eef4" font-size="15">Pool</text><line x1="558" y1="120" x2="558" y2="128" stroke="#8b99a9" stroke-width="1.5"/><line x1="616" y1="120" x2="616" y2="128" stroke="#8b99a9" stroke-width="1.5"/><rect x="532" y="128" width="52" height="28" rx="5" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="558" y="147" text-anchor="middle" fill="#e9eef4" font-size="15">3x3</text><rect x="590" y="128" width="52" height="28" rx="5" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="616" y="147" text-anchor="middle" fill="#e9eef4" font-size="15">5x5</text><line x1="503" y1="120" x2="532" y2="168" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><line x1="558" y1="156" x2="568" y2="166" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><line x1="616" y1="156" x2="602" y2="166" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><line x1="670" y1="120" x2="634" y2="168" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw)"/><rect x="508" y="168" width="150" height="32" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/><text x="583" y="189" text-anchor="middle" fill="#f2c57c" font-size="15">Concatenate</text><text x="583" y="220" text-anchor="middle" fill="#b4c0cd" font-size="15">multi-scale output</text></svg><figcaption>Figure 1. ResNet adds $x$ to $F(x)$ with fixed channels. DenseNet concatenates earlier maps. Inception runs parallel branches with $1 \times 1$ bottlenecks.</figcaption></figure>

A **residual block** adds input $x$ around learned layers $F(x)$:

$$y = F(x) + x, \qquad \frac{\partial y}{\partial x} = \frac{\partial F(x)}{\partial x} + I$$

Here $I$ is the identity matrix. Two benefits follow:

1. **Easier identity mapping.** Shrinking $F(x) \to 0$ recovers $y = x$, which is easier than fitting an identity mapping through stacked nonlinear layers.
2. **Direct gradient flow.** Addition splits upstream gradients equally across both paths. The $+I$ shortcut carries gradients backward without blocking flow through $F(x)$.

**Worked check.** Over 10 blocks with branch derivative $0.2$, a plain chain shrinks gradients to $0.2^{10} = 1.024 \times 10^{-7}$. With skips, $(1 + 0.2)^{10} \approx 6.19$; even with $-0.2$, $(1 - 0.2)^{10} \approx 0.107$.

**ResNet-50 bottleneck.** ResNet-18/34 use two $3 \times 3$ convs. ResNet-50/101/152 use $1 \times 1 \to 3 \times 3 \to 1 \times 1$. At 256 channels with bottleneck 64: two $3 \times 3$ convs take $2 \times 9 \times 256^2 = 1{,}179{,}648$ weights; the bottleneck takes $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ ($16.94\times$ fewer).

{{pyq:6406532194382}}

{{pyq:6406532194383}}

## Transfer learning and fine-tuning

Transfer learning initializes from a pretrained CNN (for example on ImageNet) and replaces only the final classifier with a new task head. Never discard pretrained weights when fine-tuning, and never freeze a brand-new random head.

| Dataset size | What to freeze | Learning rate (LR) |
| :--- | :--- | :--- |
| Very small (hundreds) | Freeze backbone; train new head first | Normal LR on head; optionally unfreeze later with smaller LR |
| Medium, related | Warm up head, then unfreeze top or all blocks | Differential LR: small $\eta_{\text{backbone}}$ (say $10\times$ lower), larger $\eta_{\text{head}}$ |
| Large or shifted domain | Unfreeze all (often after short head warm-up) | Moderate LR, still smaller on early layers |

Warming up the head and using **differential learning rates** prevents **catastrophic forgetting**, where large noisy gradients from a random head overwrite pretrained features. High weight decay also erases pretrained weights by shrinking them toward zero. On small datasets, **dropout** directly curbs overfitting by randomly zeroing activations to stop co-adaptation (brittle combinations of specific neurons).

:::note BatchNorm with small batches
BatchNorm normalizes each channel using mini-batch mean and variance during training, and running averages at evaluation. Tiny batches make mini-batch statistics noisy. Calling `bn.eval()` freezes running mean and variance buffers for stability, without disabling learned $\gamma, \beta$ (use `requires_grad = False` separately). Under domain shift, re-estimating BN stats can help. Batch size 1 hurts BatchNorm.
:::

{{pyq:640653821595}}

{{pyq:6406532194395}}

## Looking inside a CNN

Early CNN layers have small receptive fields and detect edges and colours; final layers have large receptive fields and capture abstract objects. Quick terms:

- **Maximally activating patches** crop real validation patches that trigger a neuron most, showing what it detects (not uncertainty or runtime).
- **Filter visualisation** renders learned kernel weights as images; **PCA** projects feature maps to 2D, 3D, or RGB.
- **Activation maximization (backprop-to-image)** uses gradient **ascent** on a regularized class score: $\arg\max_I (S_c(I) - \lambda \lVert I \rVert_2^2)$. Without regularization, outputs look like noise.

### Saliency maps

A saliency map freezes model weights and differentiates the pre-softmax class score $S_c(I)$ with respect to input pixels $I$:

$$M_{i,j} = \max_{k \in \{R,G,B\}} \left| \frac{\partial S_c}{\partial I_{ij,k}} \right|$$

If pixel $(i,j)$ has RGB gradients `[0.2, -0.8, 0.5]`, then $M_{i,j} = 0.8$.

### CAM, Grad-CAM, and Grad-CAM++

All three build a coarse, class-discriminative (target-class-specific) heatmap over a convolutional layer, where 2D spatial layout still exists (FC layers discard space).

| Property | CAM | Grad-CAM | Grad-CAM++ |
| :--- | :--- | :--- | :--- |
| Architecture | Needs GAP + single FC | Any CNN, no retraining | Any CNN, no retraining |
| Backward pass | No (FC weights only) | Yes ($\partial y^c / \partial A^k$) | Yes (positive gradients) |
| Layer | Final conv only | Any conv (usually last) | Any conv (usually last) |
| Map weights | FC weight $w_k^c$ | Spatial mean of $\partial y^c / \partial A_{ij}^k$ | Pixel-wise weighted mean of $\operatorname{ReLU}(\partial y^c / \partial A_{ij}^k)$ (handles object footprints) |
| Multiple instances | Weak | Weak | Strong |

:::trap Grad-CAM++ wording
Grad-CAM++ computes $w_k^c = \sum_{i,j} \alpha_{ij}^{kc}\,\operatorname{ReLU}(\partial y^c / \partial A_{ij}^k)$, so it gives each spatial position in the feature map its own weight instead of the uniform average used by Grad-CAM. Those weights multiply **positive feature-map gradients**, not raw input pixels, so calling it a "weighted average of pixels" is strictly false.
:::

Plain **CAM** needs no backward pass because it uses the final linear layer's weights $w_k^c$ directly after global average pooling: $L_{\text{CAM}}^c = \sum_k w_k^c A^k$. **Grad-CAM** removes that architectural constraint by replacing $w_k^c$ with the spatially averaged gradient $\alpha_k^c$, and applies ReLU to keep only regions that increase the target class score. Note that Grad-CAM uses the raw pre-softmax logit $y^c$, not the cross-entropy loss.

<figure><svg viewBox="0 0 700 176" role="img" aria-label="Grad-CAM pipeline from feature maps and gradients to heatmap" font-family="sans-serif"><defs><marker id="ga" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8b99a9"/></marker><marker id="gah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#5cd6b8"/></marker><marker id="gay" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#f2c57c"/></marker></defs><rect x="12" y="20" width="124" height="50" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="74" y="42" text-anchor="middle" fill="#e9eef4" font-size="15">Conv maps</text><text x="74" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15">A [C,H,W]</text><rect x="12" y="104" width="124" height="50" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="74" y="126" text-anchor="middle" fill="#5cd6b8" font-size="15">Gradients</text><text x="74" y="145" text-anchor="middle" fill="#b4c0cd" font-size="15">dy^c / dA^k</text><line x1="136" y1="129" x2="162" y2="129" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#gah)"/><rect x="166" y="104" width="114" height="50" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="223" y="126" text-anchor="middle" fill="#5cd6b8" font-size="15">GAP</text><text x="223" y="145" text-anchor="middle" fill="#b4c0cd" font-size="15">avg H x W</text><line x1="280" y1="129" x2="306" y2="129" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#gah)"/><rect x="310" y="104" width="96" height="50" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/><text x="358" y="126" text-anchor="middle" fill="#f2c57c" font-size="15">Weights</text><text x="358" y="145" text-anchor="middle" fill="#b4c0cd" font-size="15">alpha_k^c</text><path d="M 136 45 L 472 45 L 472 60" fill="none" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#ga)"/><path d="M 406 129 L 472 129 L 472 114" fill="none" stroke="#f2c57c" stroke-width="1.8" marker-end="url(#gay)"/><rect x="428" y="64" width="88" height="46" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="472" y="84" text-anchor="middle" fill="#e9eef4" font-size="15">Weighted</text><text x="472" y="102" text-anchor="middle" fill="#e9eef4" font-size="15">sum</text><line x1="516" y1="87" x2="540" y2="87" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#ga)"/><rect x="544" y="64" width="66" height="46" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="577" y="92" text-anchor="middle" fill="#5cd6b8" font-size="15">ReLU</text><line x1="610" y1="87" x2="628" y2="87" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#ga)"/><rect x="632" y="60" width="58" height="54" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/><text x="661" y="83" text-anchor="middle" fill="#f2c57c" font-size="15">Heat</text><text x="661" y="102" text-anchor="middle" fill="#f2c57c" font-size="15">map</text></svg><figcaption>Figure 2. Grad-CAM averages class-score gradients over each feature map to get $\alpha_k^c$, forms a weighted sum, and applies ReLU.</figcaption></figure>

**Worked Grad-CAM.** Two $2 \times 2$ feature maps ($Z = 4$) with gradients of pre-softmax logit $y^c$:

$$A^1 = \begin{bmatrix} 2 & 0 \\ 1 & 3 \end{bmatrix}, \frac{\partial y^c}{\partial A^1} = \begin{bmatrix} 4 & 2 \\ 0 & 2 \end{bmatrix}, \quad A^2 = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix}, \frac{\partial y^c}{\partial A^2} = \begin{bmatrix} -2 & 0 \\ -2 & 0 \end{bmatrix}$$

1. GAP weights: $\alpha_1^c = \frac{4+2+0+2}{4} = 2$, $\alpha_2^c = \frac{-2+0-2+0}{4} = -1$.
2. Weighted sum: $2A^1 - A^2 = \begin{bmatrix} 3 & -2 \\ -1 & 6 \end{bmatrix}$.
3. ReLU keeps positive evidence: $L_{\text{Grad-CAM}}^c = \begin{bmatrix} 3 & 0 \\ 0 & 6 \end{bmatrix}$.

### Guided backpropagation and Guided Grad-CAM

**Guided backpropagation** passes gradients through ReLU only when both the forward activation and backward gradient are positive, dropping negative gradients. That yields fine-grained edges that are not class-discriminative. **Guided Grad-CAM** multiplies Guided Backprop element-wise with upsampled Grad-CAM, giving a map that is both fine-grained and class-discriminative.

{{pyq:640653821597}}

{{pyq:6406531815737}}

## Neural style transfer and the Gram matrix

Style transfer synthesises an image matching the spatial layout of a content image (via raw conv feature activations) and the texture, colour, and brushwork of a style image (via **Gram matrices**). Flatten each channel $i$ of shape `[C, H, W]` into vector $F_i$ of length $HW$. The $C \times C$ Gram matrix is:

$$G_{i,j} = \sum_{k=1}^{HW} F_{i,k} F_{j,k}$$

Summing over space $k$ captures channel co-occurrence while discarding location. For $F_1 = [1, 0, 2, 1]$ and $F_2 = [2, 1, 0, 1]$: $G_{1,1} = 1+0+4+1 = 6$, $G_{1,2} = G_{2,1} = 2+0+0+1 = 3$, $G_{2,2} = 4+1+0+1 = 6$. Permuting both vectors to `[3, 2, 0, 1]` yields $F_1' = [1, 2, 1, 0], F_2' = [1, 0, 2, 1]$, giving the same $G = \begin{bmatrix} 6 & 3 \\ 3 & 6 \end{bmatrix}$. Style loss minimizes squared error between the generated image's Gram matrix and the style image's Gram matrix.

{{pyq:640653821599}}

## Do not lose marks here

- **AlexNet params vs FLOPs:** ~5% to 6% conv params does *not* mean least compute; conv layers do $>90\%$ of FLOPs.
- **AlexNet layers and LRN:** 5 conv + 3 FC (not 8 conv). LRN is non-trainable.
- **ResNet vs DenseNet:** ResNet adds $F(x) + x$; DenseNet concatenates $[x_0, x_1, \dots]$.
- **Degradation vs overfitting:** Degradation raises *training* error; overfitting lowers training error and raises validation error.
- **GAP direction:** Averages *within each channel* (`[C, H, W]` to `[C, 1, 1]`), not across channels.
- **CAM vs Grad-CAM:** CAM needs GAP + FC and no backward pass (final layer only); Grad-CAM works on any CNN layer via gradients.
- **Activation maximization:** Gradient *ascent* ($\arg\max_I$), not descent, with pixel regularization.
- **Grad-CAM++ and Guided Backprop:** Grad-CAM++ weights positive *gradients*, not raw pixels; Guided Backprop drops *negative* gradients.
- **Fine-tuning:** Never freeze a random new head; `bn.eval()` freezes running stats, not $\gamma$ and $\beta$.

## Two-minute recap

- Eight ideas: LeNet (conv+pool+FC), AlexNet (ReLU+Dropout+fixed LRN), VGG ($3 \times 3$ stacks), Inception (branches + $1 \times 1$ bottlenecks), ResNet (additive skips), DenseNet (concatenation), MobileNet (depthwise separable), EfficientNet (compound scaling).
- $1 \times 1$ conv mixes channels without changing $H, W$. Depthwise separable cuts $3 \times 3$ cost by $8\times$ to $9\times$.
- EfficientNet scales $d = \alpha^\phi, w = \beta^\phi, r = \gamma^\phi$ under $\alpha \beta^2 \gamma^2 \approx 2$.
- Residual block $y = F(x) + x$ eases identity learning and gives $\partial y / \partial x = \partial F / \partial x + I$.
- ResNet-50 bottleneck uses $1 \times 1, 3 \times 3, 1 \times 1$ convs.
- Small datasets: freeze backbone, train head first, then unfreeze with differential LR; use dropout and freeze BN running stats.
- Grad-CAM pools $\partial y^c / \partial A^k$ spatially, sums $\alpha_k^c A^k$, and applies ReLU; Guided Grad-CAM multiplies it with Guided Backprop.
- Gram matrix $G_{i,j} = \sum_k F_{i,k} F_{j,k}$ captures texture co-occurrence without spatial layout.

## Key terms

- **Weight sharing**: Reusing one kernel across all spatial positions, cutting parameters without reducing FLOPs per position.
- **Local response normalization**: A fixed, non-trainable AlexNet layer suppressing activations using squared neighbouring channel values.
- **Inception module**: Parallel $1 \times 1$, $3 \times 3$, $5 \times 5$, and pooling branches concatenated along channels.
- **Depthwise separable convolution**: One spatial filter per input channel followed by a $1 \times 1$ pointwise convolution.
- **Compound scaling**: Scaling depth, width, and resolution together via $\phi$ under $\alpha \beta^2 \gamma^2 \approx 2$.
- **Degradation problem**: Higher training error in deeper plain CNNs due to optimization difficulty, not overfitting.
- **Residual block**: A block computing $y = F(x) + x$ so gradients keep a direct $+I$ path.
- **Bottleneck block**: ResNet-50's $1 \times 1, 3 \times 3, 1 \times 1$ block compressing channels before $3 \times 3$ filtering.
- **Catastrophic forgetting**: Overwriting pretrained weights with large early fine-tuning gradients.
- **Differential learning rates**: Smaller LR on a pretrained backbone and larger LR on a new head.
- **Saliency map**: Max magnitude across RGB of the class-score gradient with respect to input pixels.
- **Grad-CAM**: Heatmap weighting conv feature maps by spatially averaged class-score gradients, followed by ReLU.
- **Guided backpropagation**: ReLU backward pass keeping only entries with positive activation and positive gradient.
- **Gram matrix**: The $C \times C$ matrix of channel dot products encoding texture without spatial layout.
