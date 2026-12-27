Symbols: $H, W$ are image height and width, $C_{\text{in}}, C_{\text{out}}$ are input and output channels, $K$ is kernel size, $P$ is padding per side, $S$ is stride, $d$ is dilation, $B$ is batch size, $N$ is sample or token count, and $D$ is embedding or hidden size.

## Key exam conventions

These are the exact conventions used by the official answer keys in this course.

| Rule | What the official key uses | Watch out |
|---|---|---|
| Conv / pool rounding | Floor: $\lfloor (N + 2P - K) / S \rfloor + 1$ | Partial windows at the border are dropped |
| Biases in counts | Ignored if stated; else $+C_{\text{out}}$ per conv layer, $+D_{\text{out}}$ per dense layer | Check if the prompt says "ignore bias" |
| MACs | Multiply-only: $1$ MAC $= 1$ multiply-accumulate | Do not double to FLOPs unless asked |
| Momentum | $V_t = \gamma V_{t-1} + \alpha g_t$<br>$\theta_{t+1} = \theta_t - V_t$ | Not PyTorch's $\theta_t - \alpha(\gamma V_{t-1} + g_t)$ |
| IoU box widths | Exclusive / continuous: $x_2 - x_1$ and $y_2 - y_1$ | Inclusive pixel count adds $+1$ per side |
| Guidance (CFG) | $\tilde{\epsilon} = \epsilon_\varnothing + \gamma(\epsilon_c - \epsilon_\varnothing)$ | $\gamma = 0$ is unconditional; $\gamma = 1$ is conditional |
| Logs | Natural log $\ln$ (base $e$) | Used in cross-entropy, softplus, InfoNCE and VAE KL |
| Integral image | 1-indexed with $0$ outside row $0$ and col $0$ | Row/col $r_1 - 1$ sits just before the box |
| Batch iterations | Floor $\lfloor N / B \rfloor$ when last partial batch is dropped | Ceiling $\lceil N / B \rceil$ when it is kept |

## CNN output sizes, parameters and MACs

| What | Formula | Tiny example |
|---|---|---|
| 1D or 2D output size | $\left\lfloor \dfrac{N + 2P - K}{S} \right\rfloor + 1$ | $N=17, K=3, P=1, S=2 \Rightarrow \lfloor 16/2 \rfloor + 1 = 9$ |
| Dilated output size | $K_{\text{eff}} = d(K - 1) + 1$, then plug into row above | $N=17, K=3, P=1, S=2, d=2 \Rightarrow K_{\text{eff}}=5 \Rightarrow 8$ |
| Pooling output size | Same floor formula (usually $P = 0$) | $N=16, K=2, S=2, P=0 \Rightarrow 8$ |
| Conv weights (no bias) | $K_h \times K_w \times C_{\text{in}} \times C_{\text{out}}$ | $3\times 5$, $C_{\text{in}}=4, C_{\text{out}}=10 \Rightarrow 600$ |
| Conv parameters (with bias) | $K_h \times K_w \times C_{\text{in}} \times C_{\text{out}} + C_{\text{out}}$ | $3\times 3$, $C_{\text{in}}=8, C_{\text{out}}=12 \Rightarrow 864 + 12 = 876$ |
| Conv MACs | $K_h \times K_w \times C_{\text{in}} \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}$ | $3\times 3$, $8\to 12$, $10\times 10$ out $\Rightarrow 86{,}400$ |
| Depthwise params (no bias) | $K^2 \times M$ ($M = C_{\text{in}}$) | $K=3, M=6 \Rightarrow 54$ |
| Pointwise params (no bias) | $1 \times 1 \times M \times N$ ($N = C_{\text{out}}$) | $M=6, N=20 \Rightarrow 120$ |
| Depthwise-separable total | $K^2 M + MN$ (plus $M + N$ if biases kept) | $K=3, M=6, N=20 \Rightarrow 174$ (vs $1{,}080$ std) |
| Depthwise-separable MACs | $(K^2 M + MN) \times H_{\text{out}} \times W_{\text{out}}$ | Above on $8\times 8$ out $\Rightarrow 3{,}456 + 7{,}680 = 11{,}136$ |
| Param ratio vs standard | $\dfrac{K^2 M + MN}{K^2 MN} = \dfrac{1}{N} + \dfrac{1}{K^2}$ | $K=3, N=20 \Rightarrow 0.1611$ |
| ResNet bottleneck params | $C_{\text{in}} C_{\text{mid}} + K^2 C_{\text{mid}}^2 + C_{\text{mid}} C_{\text{out}}$ (no bias) | $64 \to 16 \to 16 \to 64$, $K=3 \Rightarrow 4{,}352$ |
| MLP weights (no bias) | $\sum_l n_{l-1} n_l$ | $20 \to 15 \to 4 \Rightarrow 300 + 60 = 360$ |
| MLP params (with bias) | $\sum_l (n_{l-1} + 1) n_l$ | $20 \to 15 \to 4 \Rightarrow 360 + 19 = 379$ |
| Receptive field & jump | $r_l = r_{l-1} + (K_l - 1) j_{l-1}$<br>$j_l = j_{l-1} S_l$<br>(start $r_0=1, j_0=1$) | Conv $3$/s1 $\to$ pool $2$/s2 $\to$ conv $3$/s1: $r=3,4,8$; $j=1,2,2$ |

Parameter count never depends on image height or width because weights are shared across space. Output spatial size and MACs do.

Disputed key: The May 2025 morning key marked `100` for two successive $6\times 6$ convolutions ($P=1, S=2$) on a $64\times 64$ input; the floor formula gives $31$, then $14$.

## Image basics and filtering

| What | Formula | Tiny example |
|---|---|---|
| Uncompressed memory | $H \times W \times C \times \text{bytes per pixel}$ | $120 \times 80$ RGB, 8-bit (1 B) $\Rightarrow 28{,}800$ B |
| Cross-correlation vs conv | Correlation: no flip. 2D conv: flip kernel $180^\circ$ first | $\begin{bmatrix}1&2\\3&4\end{bmatrix}$ and $\begin{bmatrix}1&0\\0&2\end{bmatrix}$: corr $=9$, conv $=6$ |
| Combined Gaussian blur | $\sigma_{\text{eq}} = \sqrt{\sigma_1^2 + \sigma_2^2}$ | $\sigma_1=0.6, \sigma_2=0.8 \Rightarrow \sigma_{\text{eq}}=1.0$ |
| Median filter | Sort window values, pick the middle element | $[5,80,7,6,9,8,4,10,11] \Rightarrow$ middle is $8$ |
| Contrast stretch to $[0,255]$ | $I' = \dfrac{I - I_{\min}}{I_{\max} - I_{\min}} \times 255$ | $[10,50]$, $I=20 \Rightarrow 63.75$ |
| Stretch to $[a,b]$ | $I' = \dfrac{I - I_{\min}}{I_{\max} - I_{\min}}(b - a) + a$ | $[2,10] \to [1,9]$, $I=4 \Rightarrow 3$ |
| Integral image sum (1-idx) | $\text{II}[r_2,c_2] - \text{II}[r_1-1,c_2]$<br>$- \text{II}[r_2,c_1-1] + \text{II}[r_1-1,c_1-1]$ | $\text{II}=\begin{bmatrix}2&5&7\\6&13&18\\9&21&30\end{bmatrix}$, $2{:}3,2{:}3 \Rightarrow 30-7-9+2=16$ |
| Separable filter ops | Rank-1 $K = v h^\top$: $2k$ ops per pixel instead of $k^2$ | $k=5$, $10\times 10$ out: $1{,}000$ vs $2{,}500$ |

| Filter type | Weight sum | Effect | Examples |
|---|---|---|---|
| Low-pass (smoothing) | $1$ (positive weights) | Blurs noise, preserves flat regions | Box/mean, Gaussian |
| High-pass (edge) | $0$ (positive and negative) | Drops flat regions, highlights edges (course convention; Sobel and Prewitt are strictly band-pass) | Sobel $G_x, G_y$, Prewitt, Laplacian, $[-1, 1]$ |
| Median (non-linear) | Not a linear kernel | Removes salt-and-pepper noise, keeps sharp edges | Sorted window middle |

## Optimisers, regularisation and evaluation

| What | Formula | Tiny example |
|---|---|---|
| Momentum (official key) | $V_t = \gamma V_{t-1} + \alpha g_t$<br>$\theta_{t+1} = \theta_t - V_t$ | $\theta=1, g=0.5, V=0.4, \alpha=0.2, \gamma=0.5 \Rightarrow V_t=0.3, \theta_{t+1}=0.7$ |
| Momentum (PyTorch SGD) | $V_t = \gamma V_{t-1} + g_t$<br>$\theta_{t+1} = \theta_t - \alpha V_t$ | Same numbers $\Rightarrow V_t=0.7, \theta_{t+1}=0.86$ |
| L2 weight decay step | $w \leftarrow (1 - \eta\lambda)w - \eta g$ | $w=2, g=0.5, \lambda=0.1, \eta=0.5 \Rightarrow 1.65$ |
| Mixup | $\tilde{x}=\lambda x_i+(1-\lambda)x_j$<br>$\tilde{y}=\lambda y_i+(1-\lambda)y_j$ | $\lambda=0.7, x_i=10, x_j=0 \Rightarrow \tilde{x}=7$ |
| BatchNorm (train) | $\hat{x} = \dfrac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$<br>then $\gamma\hat{x} + \beta$ | $[2,4,6]$: $\mu=4, \sigma^2=8/3$, $\hat{x}(6)=1.2247$ ($\epsilon\to 0, \gamma=1, \beta=0$) |
| Iterations per epoch | $\lfloor N / B \rfloor$ (drop last) or $\lceil N / B \rceil$ (keep last) | $N=500, B=32 \Rightarrow 15$ (drop) or $16$ (keep) |

| Concept | Fact for true-or-false questions |
|---|---|
| L1 vs L2 | L1 ($\lambda\sum\lvert w_i\rvert$) pushes weights to exact zero (sparse). L2 ($\frac{\lambda}{2}\sum w_i^2$) shrinks magnitudes smoothly |
| Dropout | Drops random neuron activations at rate $p$ during training (not data samples). Classic test-time scale is keep rate $1 - p$ |
| Early stopping | Stops when validation loss stops improving; acts like regularisation |
| Adam | Keeps first moment (mean gradient) and second moment (mean squared gradient) with bias correction; merges Momentum + RMSProp |
| RMSProp vs Adagrad | RMSProp fixes Adagrad's shrinking learning rate using an exponential moving average |
| BatchNorm mode | Train uses mini-batch stats and updates running stats. Eval uses frozen running stats |
| Data splits | Train fits weights. Validation tunes hyperparameters ($k$-fold CV if small). Test stays untouched until the end |
| Overfitting | Train loss keeps falling while validation loss rises steadily |

Disputed key: Both May 2025 keys (morning and afternoon) marked classic Dropout test-time scaling by $p$ alongside option B; the usual definition gives keep rate $1 - p$.

## Backpropagation, activations and softmax

| What | Formula | Tiny example |
|---|---|---|
| Chain rule (scalar) | $\dfrac{\partial L}{\partial w} = \dfrac{\partial L}{\partial y}\dfrac{\partial y}{\partial a}\dfrac{\partial a}{\partial w}$ | $a=wx+b, y=\text{ReLU}(a), L=\tfrac{1}{2}(y-t)^2$; $x=4,w=1,b=2,t=9 \Rightarrow -12$ |
| Multiply gate $f=qz$ | $\partial f/\partial q = z$, $\partial f/\partial z = q$ | $q=3, z=-4 \Rightarrow \partial f/\partial q = -4$ |
| Add gate $q=x+y$ | $\partial q/\partial x = 1$, $\partial q/\partial y = 1$ | Passes upstream gradient unchanged to both inputs |
| Shared kernel gradient | $\dfrac{\partial L}{\partial k_j} = \sum_i \dfrac{\partial L}{\partial y_i} x_{i+j}$ | $x=[1,2,3], \frac{\partial L}{\partial y}=[1,4] \Rightarrow \frac{\partial L}{\partial k_0}=9, \frac{\partial L}{\partial k_1}=14$ |
| Softmax | $p_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | $z=[0,1,3]$: $e^z=[1, 2.7183, 20.0855]$, $p=[0.0420, 0.1142, 0.8438]$ |

| Activation | Formula $f(s)$ | Derivative $f'(s)$ | Value at $s=2$ | Value at $s=-2$ |
|---|---|---|---|---|
| Linear | $s$ | $1$ | $2$ | $-2$ |
| Indicator (step) | $1$ if $s>0$, else $0$ | $0$ ($s\neq 0$) | $1$ | $0$ |
| ReLU | $\max(0, s)$ | $1$ if $s>0$, else $0$ | $2$ | $0$ |
| Leaky ReLU ($\alpha=0.01$) | $s$ if $s\ge 0$, else $0.01s$ | $1$ if $s>0$, else $0.01$ | $2$ | $-0.02$ |
| Sigmoid | $\dfrac{1}{1+e^{-s}}$ | $f(s)(1-f(s))$ | $0.8808$ ($f'=0.1050$) | $0.1192$ ($f'=0.1050$) |
| Tanh | $\dfrac{e^s-e^{-s}}{e^s+e^{-s}}$ | $1 - f(s)^2$ | $0.9640$ ($f'=0.0707$) | $-0.9640$ ($f'=0.0707$) |
| Softplus | $\ln(1 + e^s)$ | $\sigma(s)$ | $2.1269$ | $0.1269$ |

Useful identity: $\sigma(x) = \dfrac{\tanh(x/2) + 1}{2}$, never $(\tanh(x) - 1)/2$.

Disputed key: The May 2025 afternoon key marked `0.99` (truncated) for $\sigma(26.01)$; the exact value rounds to `1.00` (`1`).

## Attention, Transformers and ViT

| What | Formula | Tiny example |
|---|---|---|
| Scaled dot-product attention | $\operatorname{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)V$ | $d_k=4$ ($\sqrt{d_k}=2$), scores $[6,2]\to[3,1]$, $\alpha=[0.8808,0.1192]$ |
| Attention output vector | $\sum_j \alpha_j V_j$ | With $V=[[1,5],[9,1]]$ above $\Rightarrow [1.9536, 4.5232]$ |
| Seq2seq context vector | $c_t = \sum_{j=1}^T \alpha_{tj} h_j$, $\sum_j \alpha_{tj} = 1$ | Weights come from softmax of alignment scores |
| ViT patch count | $N = \dfrac{H}{P}\cdot\dfrac{W}{P}$ (channels span inside one patch) | $224\times 224\times 3$, $P=16 \Rightarrow 196$ patches ($197$ with CLS) |
| ViT flattened patch length | $P^2 C$ | $16\times 16\times 3 \Rightarrow 768$ |
| Pairwise attention matrix | $N \times N$ entries per head | $196$ patches $\Rightarrow 38{,}416$ scores per head |

ViT order of operations: split into $P\times P$ patches $\to$ flatten and linearly project $\to$ prepend learnable `[CLS]` token $\to$ add positional embeddings $\to$ Transformer encoder blocks (all keeping constant resolution).

Disputed key: The September 2025 morning key marked linear projection (B) immediately before adding positional embeddings; the usual ViT order prepends the `[CLS]` token (C) first.

| Statement | True or false |
|---|---|
| Vanilla Transformer uses recurrence | False. Self-attention runs in parallel with positional encodings |
| Soft vs hard attention | Soft sums over all $L$ states (more compute). Hard samples one location |
| Vanilla ViT changes resolution per block | False. Resolution stays fixed across all encoder blocks (Swin merges patches) |
| Encoder-decoder cross-attention | Queries come from the decoder; keys and values come from the encoder |
| Decoder masked self-attention | Masks future target tokens so position $t$ cannot see $t+1$ |

## GANs, VAEs and autoencoders

| What | Formula | Tiny example |
|---|---|---|
| VAE reparameterisation | $z = \mu + \sigma \odot \epsilon$, $\epsilon\sim\mathcal{N}(0,I)$ | $\mu=[0.5,-0.2], \sigma=[0.4,0.5], \epsilon=[1,-2] \Rightarrow [0.9,-1.2]$ |
| VAE KL to $\mathcal{N}(0, I)$ | $-\dfrac{1}{2}\sum_j \left(1 + \ln\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$ | $\mu=[0.5,-1], \sigma=[1,2] \Rightarrow 1.4319$ |
| Equivalent KL form | $\dfrac{1}{2}\sum_j \left(\mu_j^2 + \sigma_j^2 - 1 - \ln\sigma_j^2\right)$ | Same numbers: $\frac{1}{2}(0.25 + 4 - 1.3863) = 1.4319$ |
| VAE objective | Maximize ELBO $= \mathbb{E}[\ln p(x\mid z)] - D_{\text{KL}}(q(z\mid x)\Vert p(z))$ | Lower bound on intractable $\ln p(x)$ |

| Model / term | Fact for true-or-false questions |
|---|---|
| Generative vs discriminative | Generative models $P(x)$ or $P(x\mid y)P(y)$. Discriminative models $P(y\mid x)$ directly |
| GAN | Implicit model (no explicit density). Generator $G$ vs discriminator $D$. Sharp images, risk of mode collapse |
| StyleGAN | 8-layer FC mapping network maps $z\in\mathbb{R}^{512}$ to $w\in\mathbb{R}^{512}$ (same dimension) |
| ProgressiveGAN | Grows generator and discriminator resolution gradually during training |
| VAE | Explicit lower bound (ELBO). Often blurrier than GANs due to pixel-wise reconstruction loss |
| VQ-VAE | Uses a discrete codebook lookup table of $K$ learnable embedding vectors |
| Linear autoencoder | With MSE loss and bottleneck $k$, learns the same subspace as top-$k$ PCA |
| MIG | Mutual Information Gap measures disentanglement of latent factors |

Disputed key: The May 2025 morning key marked C ("StyleGAN mapping FC layers do not change dimension") as false alongside D; actually only D is false, since StyleGAN maps $\mathbb{R}^{512} \to \mathbb{R}^{512}$.

## Object detection and evaluation

| What | Formula | Tiny example |
|---|---|---|
| IoU (exclusive, official key) | Area of overlap $\div$ area of union; width $= x_2 - x_1$ | $A=(1,1,7,5), B=(4,2,10,7)$: $9 / (24+30-9) = 0.2$ |
| IoU (inclusive pixel count) | Width $= x_2 - x_1 + 1$, height $= y_2 - y_1 + 1$ | Same boxes: $16 / (35+42-16) = 0.2623$ |
| 11-point AP | Mean of max precision at recalls $\{0.0, 0.1, \dots, 1.0\}$ | Mean of $[1,1,1,0.8,0.8,0.6,0.5,0.4,0.2,0.1,0.1] = 0.5909$ |
| mAP | Mean of AP across all object classes | Class average of per-class AP |
| RPN box regression terms | Count of foreground proposals only ($p_i^* = 1$) | Minibatch of 2 with 4 and 9 foreground $\Rightarrow 13$ terms |

| Detector / part | Fact for true-or-false questions |
|---|---|
| Faster R-CNN (two-stage) | Stage 1 RPN predicts objectness + box deltas for anchors. Stage 2 classifies and refines RoIs |
| YOLO / SSD (single-stage) | Predict boxes and classes directly in one forward pass without a separate RPN |
| RetinaNet / Focal loss | Down-weights easy background examples to fix foreground-background class imbalance |
| FPN | Top-down pathway + lateral connections combine strong semantics with high resolution (helps small objects) |
| DETR | CNN backbone + Transformer encoder-decoder; single low-res feature map hurts small objects |
| NMS | Keeps highest-scoring box, drops boxes overlapping above IoU threshold; can drop close crowded objects |

## Edges, corners, SIFT and classic features

| What | Formula | Tiny example |
|---|---|---|
| Harris cornerness | $R = \det(M) - k\,(\operatorname{tr}(M))^2$<br>$M = \sum \begin{bmatrix}I_x^2 & I_x I_y\\ I_x I_y & I_y^2\end{bmatrix}$ | $\sum I_x^2=10, \sum I_y^2=4, \sum I_x I_y=0, k=0.04 \Rightarrow 40 - 7.84 = 32.16$ |
| DoG count per octave | $s$ Gaussian blurs $\Rightarrow s - 1$ DoG images | $s = 4 \Rightarrow 3$ DoG images, $1$ middle extrema layer |
| Sobel orientation | Horizontal and vertical $3\times 3$ derivatives $(G_x, G_y)$ | $\theta = \operatorname{atan2}(G_y, G_x)$ |

| SIFT stage (in order) | What it does |
|---|---|
| 1. Scale-space extrema | Build DoG pyramid (approximates LoG); find 3D local extrema across space and scale |
| 2. Keypoint localization | Refine location with Taylor expansion; drop low-contrast and edge responses |
| 3. Orientation assignment | Pick dominant gradient direction from local histogram (rotation invariance) |
| 4. Keypoint descriptor | Build local orientation histograms (illumination and slight viewpoint robustness) |

| Canny stage (in order) | What it does |
|---|---|
| 1. Gaussian smoothing | Suppress pixel noise before taking derivatives |
| 2. Gradient magnitude & angle | Compute edge strength and direction |
| 3. Non-maximum suppression | Thin thick ridges down to 1-pixel peaks |
| 4. Double thresholding | Label pixels as strong, weak, or non-edge |
| 5. Hysteresis tracking | Keep weak edges only if connected to strong edges |

| Harris eigenvalues $(\lambda_1, \lambda_2)$ | Region |
|---|---|
| Both small | Flat region |
| One large, one small | Edge |
| Both large | Corner ($R > 0$) |

Classic feature facts: Gaussian smooths noise; Sobel finds first-derivative edges; LoG finds edges at zero crossings (approximated by DoG); Gabor filter banks capture texture; MSER tracks stable extremal blobs with a component tree.

## Contrastive, self-supervised, CLIP and BLIP

| What | Formula | Tiny example |
|---|---|---|
| InfoNCE loss | $-\ln\!\left(\dfrac{\exp(s^+ / \tau)}{\exp(s^+ / \tau) + \sum_i \exp(s_i^- / \tau)}\right)$ | $s^+=3, s^-=[1,0], \tau=1$: $p=0.8438$, $L=0.1698$ |
| Cosine similarity | $\dfrac{I \cdot T}{\lVert I \rVert\,\lVert T \rVert}$ (equals $I \cdot T$ only if unit-norm) | $I=[3,4], T=[4,3] \Rightarrow 24/25 = 0.96$ |
| CLIPScore (Hessel) | $2.5 \max(\cos(I, T), 0)$ | $\cos=0.96 \Rightarrow 2.4$ |
| FGSM attack | $x^* = x + \epsilon\,\operatorname{sign}(\nabla_x L(x, y))$ | $x=[2,5,1], g=[0.3,-0.8,0], \epsilon=0.05 \Rightarrow [2.05, 4.95, 1]$ |

Watch out: smaller temperature $\tau$ sharpens the softmax distribution (pushes harder on hard negatives). FGSM adds the sign (gradient ascent on loss), ignoring gradient magnitude.

| Model / concept | Fact for true-or-false questions |
|---|---|
| CLIP | Two encoders (image + text) trained with symmetric cross-entropy over the batch cosine similarity matrix |
| SimCLR / MoCo | Contrastive self-supervised learning pulling augmented views of the same image together |
| BLIP | MED architecture: ViT image encoder + BERT text encoder (`<CLS>`) + image-grounded text encoder (`<Encode>`) + causal decoder (`<Decode>`); losses $L_{\text{ITC}}, L_{\text{ITM}}, L_{\text{LM}}$ |
| Adversarial attacks | FGSM and PGD are white-box (need gradients of the model) |

Disputed key: The May 2025 afternoon key marked only cosine similarity (C) as true for CLIP, omitting cross-entropy loss (A); both A and C are true.

## RNN, LSTM, GRU and sequences

| What | Formula | Tiny example |
|---|---|---|
| Vanilla RNN forward | $h_t = \phi(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$<br>$o_t = V h_t$ | $\phi=\sigma$ (sigmoid), $U=2, W=1, V=3, h_0=0, x=[1,-1]$: $h_1=0.8808, h_2=0.2462, o_2=0.7385$ |
| RNN params (no bias) | $d_h d_x + d_h^2$ | $d_x=6, d_h=4 \Rightarrow 24 + 16 = 40$ (with bias: $44$) |
| LSTM params (no bias) | $4(d_h d_x + d_h^2)$ | $d_x=6, d_h=4 \Rightarrow 160$ (with bias: $176$) |
| GRU params (no bias) | $3(d_h d_x + d_h^2)$ | $d_x=6, d_h=4 \Rightarrow 120$ (with bias: $132$) |

| Sequence fact | True or false |
|---|---|
| Sentiment classification | Many-to-one RNN (reads sequence, outputs one label) |
| Vanishing gradients | Repeatedly multiplying by $W_{hh}$ and sigmoid/tanh derivatives across BPTT steps shrinks gradients |
| Mitigations | Gradient clipping (for exploding), LSTM/GRU gating (for vanishing), better init / residual connections |
| Reversing source input | Seq2seq alignment trick (Sutskever), not a fix for vanishing gradients |

Disputed key: The May 2025 morning key also marked reversing the input sequence (D) as a gradient fix alongside A and C; it is only a seq2seq alignment trick.

## Diffusion models and guidance

| What | Formula | Tiny example |
|---|---|---|
| DDPM forward sample | $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon$ | $\bar{\alpha}_t=0.64, x_0=1.5, \epsilon=0.5 \Rightarrow 0.8(1.5)+0.6(0.5)=1.5$ |
| CFG guided noise | $\tilde{\epsilon} = \epsilon_\varnothing + \gamma(\epsilon_c - \epsilon_\varnothing)$ | $\epsilon_\varnothing=0.2, \epsilon_c=0.8, \gamma=2 \Rightarrow 1.4$ |
| Reverse variance steps | $\left\lceil \dfrac{v_{\text{start}} - v_{\text{target}}}{\Delta v_{\text{step}}} \right\rceil$ | $v: 0.80 \to 0.05$, $\Delta=0.03 \Rightarrow 25$ steps ($0.06 \Rightarrow \lceil 24.67 \rceil = 25$) |
| Linear $\beta_t$ sum | $T \cdot \dfrac{\beta_1 + \beta_T}{2}$ | $\beta_1=0.01, \beta_T=0.04, T=100 \Rightarrow 2.5$ (exam sum; real DDPM variance is $1-\bar{\alpha}_T<1$) |

CFG trade-off: $\gamma = 0$ is purely unconditional (more diverse). Raising $\gamma$ improves conditioning fidelity but lowers diversity at very high values. It does not guarantee zero mode collapse and does not use an external classifier.

## CNN architectures, transfer learning and visualisation

| Architecture / method | Fact for true-or-false questions |
|---|---|
| AlexNet | Popularized ReLU, dropout, and fixed (non-trainable) LRN on 5 conv + 3 FC layers |
| ResNet | Skip (identity) connections let deep nets avoid degradation (higher training error than shallower plain nets) |
| ResNet-50 bottleneck | Uses $1\times 1$ (reduce) $\to 3\times 3 \to 1\times 1$ (expand) convolutions |
| MobileNet / Xception | Uses depthwise-separable convolutions to slash parameters and MACs |
| Fine-tuning on small data | Freeze early layers or use small learning rate + regularisation to prevent overfitting and catastrophic forgetting |
| Grad-CAM | Weights conv feature maps (usually last) by spatial average of pre-softmax logit gradients and applies ReLU; works on any trained CNN with no retraining |
| Grad-CAM++ | Improves Grad-CAM on multiple object instances and occlusion using a pixel-wise weighted average of positive feature-map gradients (not raw pixels) |
| Style transfer Gram matrix | $G_{ij} = \sum_k F_{ik} F_{jk}$ (channel correlation, shape $C\times C$); captures texture/style without spatial layout |

## Semantic, instance and promptable segmentation

| Task | Output | Example ("4 cars in a photo") |
|---|---|---|
| Classification | One class vector for whole image | "There is a car" |
| Object detection | Bounding box + class per object | "4 boxes labelled car" |
| Semantic segmentation | Spatial grid of $C$ class scores per pixel | "These pixels are car" (all cars merged) |
| Instance segmentation | Separate pixel mask per object | "4 masks: car 1, car 2, car 3, car 4" |

| Model | Fact for true-or-false questions |
|---|---|
| SegNet | Encoder $2\times 2$ max-pool saves 2-bit `(row, col)` index (`00` top-left, `01` top-right, `10` bottom-left, `11` bottom-right). Decoder unpools into saved slot and fills others with $0$ |
| SAM | Promptable (points, boxes, text, masks), trained on SA-1B, class-agnostic, zero-shot on unseen objects. Not label-assigning, not tiny-hardware, not perfect |
