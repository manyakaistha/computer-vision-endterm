Training a vision model means nudging millions of weights downhill on a loss surface so predictions work on unseen images. Optimisers set the size and direction of each step, while regularisation, normalisation and data augmentation stop memorisation. The exam tests short update calculations and true-or-false statements about these methods.

:::pre You need
- Derivatives and the chain rule (slope of a loss for each weight): [the maths page](learn-foundations.html).
- Mean and variance (used in normalisation): [the maths page](learn-foundations.html).
- Vectors, layers and parameters: [the maths page](learn-foundations.html).
- Exponential moving average: $s_t = \beta s_{t-1} + (1 - \beta) x_t$ with $0 < \beta < 1$; larger $\beta$ remembers further back.
:::

## What gets asked

Counts cover the 5 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Marks | Per part | What you do |
| :--- | :---: | :---: | :---: | :--- |
| Regularisation and norm | 5 of 5 | 14 | 1 to 3 | Judge statements on L1, L2, dropout, early stopping, Mixup, BatchNorm |
| Momentum and Adam | 4 of 5 | 8 | 2 | Compute a momentum update or judge optimiser claims |
| Overfitting and tuning | 4 of 5 | 7 | 1 to 2 | Read loss curves, pick $k$-fold CV, spot test-set leakage |
| Training iterations | 1 of 5 | 1 | 1 | Count updates per epoch from dataset and batch size |

## Gradient descent, batches, epochs and iterations

A loss $L(\theta)$ scores how wrong predictions are for parameters $\theta$. Like walking downhill in fog, you step opposite to the slope. Backpropagation runs the chain rule once backward through the computation graph, reusing intermediate derivatives instead of recomputing them per weight (see [backpropagation](learn-backprop.html)). Gradient descent then updates:

$$\theta_{t+1} = \theta_t - \eta \, g_t, \qquad g_t = \nabla_{\theta_t} L(\theta_t)$$

Here $\theta_t$ is the parameter at step $t$, $\eta$ (or $\alpha$) is the learning rate, and $g_t$ is the gradient at $\theta_t$.

**Worked step.** Take $L(w) = (w - 3)^2$, so $g = 2(w - 3)$, starting at $w_0 = 1.0$ with $\eta = 0.25$:
1. $L(1.0) = 4.0$, $g_0 = 2(1.0 - 3) = -4.0$, so $w_1 = 1.0 - 0.25(-4.0) = 2.0$.
2. $L(2.0) = 1.0$, $g_1 = 2(2.0 - 3) = -2.0$, so $w_2 = 2.0 - 0.25(-2.0) = 2.5$ ($L = 0.25$).

Computing $g_t$ over all $N$ images is slow, so training uses mini-batches of size $B$:
- **Full-batch GD** uses all $N$ images: clean gradient, slow update.
- **SGD** uses 1 image: noisy, fast per update.
- **Mini-batch SGD** uses $B$ images (often 32 or 64).
- An **epoch** is one full pass over the dataset; an **iteration** is one update from one mini-batch.

If the incomplete final batch is dropped (`drop_last=True`), one epoch has $\lfloor N / B \rfloor$ iterations. If it is kept, one epoch has $\lceil N / B \rceil$.

**Worked example.** With $N = 1{,}000$ images and $B = 32$, $1{,}000 / 32 = 31.25$: $31$ full batches ($992$ images) plus $8$ leftover images. Dropping the last batch gives $31$ iterations per epoch ($155$ in 5 epochs). Keeping it gives $32$ ($160$ in 5 epochs).

**True-or-false check:** SGD noise can help escape shallow local minima and saddle points when nearby gradients still guide the step, but it does not guarantee faster exact convergence. A large fixed learning rate can overshoot and diverge.

{{pyq:6406531862829}}

## Momentum, RMSProp and Adam

Plain gradient descent reacts only to the current slope, so it zig-zags across narrow valleys. **Momentum** adds a velocity memory of past updates, like a heavy ball rolling downhill: steady slopes reinforce and speed up, while noisy sign flips cancel.

### Exact convention used in the papers

The end-term numerical keys put the learning rate $\alpha$ inside $V_t$ with no bias correction:

$$V_t = \gamma V_{t-1} + \alpha \, \nabla_{\theta_t} L(\theta_t), \qquad \theta_{t+1} = \theta_t - V_t$$

Here $V_{t-1}$ is the previous velocity, $\gamma \in [0, 1)$ is the momentum coefficient, $\alpha$ is the learning rate, and $\nabla_{\theta_t} L(\theta_t)$ is the current gradient. Other conventions exist: PyTorch SGD uses $V_t = \gamma V_{t-1} + g_t,\ \theta_{t+1} = \theta_t - \alpha V_t$; the negated form uses $V_t = \gamma V_{t-1} - \alpha g_t,\ \theta_{t+1} = \theta_t + V_t$; the EMA form uses $V_t = \gamma V_{t-1} + (1-\gamma) g_t,\ \theta_{t+1} = \theta_t - \alpha V_t$. When $V_{t-1} \neq 0$ is given, these disagree; use the paper form above for DA5006 keys.

Along a constant slope ($g_t \approx g$), velocity approaches $V \approx \frac{\alpha g}{1 - \gamma}$. That multiplies step size by $5\times$ when $\gamma = 0.8$ and $10\times$ when $\gamma = 0.9$.

**Two worked steps.** Let $\theta_0 = 2.0$, $V_{-1} = 0.0$, $\alpha = 0.2$, $\gamma = 0.8$, with $g_0 = 0.5$ and $g_1 = 0.4$.
1. Step 1: $V_0 = (0.8)(0.0) + (0.2)(0.5) = 0.10$, so $\theta_1 = 2.0 - 0.10 = 1.90$.
2. Step 2: $V_1 = (0.8)(0.10) + (0.2)(0.4) = 0.16$, so $\theta_2 = 1.90 - 0.16 = 1.74$.

The gradient shrank from $0.5$ to $0.4$, yet the step grew from $0.10$ to $0.16$ because velocity carried forward. Momentum tracks a **separate** velocity entry for each parameter (never one shared value across the whole network). **Nesterov momentum** goes one step further: it computes the gradient at a look-ahead point ($\theta_t - \gamma V_{t-1}$ under the paper convention), slowing earlier before overshooting a valley wall.

### Adagrad, RMSProp and Adam

- **Adagrad** sums all past squared gradients forever, shrinking the learning rate until training stalls.
- **RMSProp** fixes Adagrad by using an exponential moving average of squared gradients instead.
- **Adam** combines **Momentum** (first moment: mean gradient) with **RMSProp** (second moment: mean squared gradient) plus bias correction.

In plain words, Adam adapts each parameter's step size separately, damping large noisy gradients and boosting small steady ones:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Typically $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\epsilon = 10^{-8}$ prevents division by zero. Bias correction fixes the cold start from $m_0 = v_0 = 0$.

**Worked Adam step ($t = 1$).** Set $\theta_0 = 1.0$, $m_0 = v_0 = 0$, $g_1 = 0.4$, $\eta = 0.1$, $\beta_1 = 0.9$, $\beta_2 = 0.999$:
1. $m_1 = 0.1(0.4) = 0.04$, so $\hat{m}_1 = 0.04 / (1 - 0.9) = 0.40$.
2. $v_1 = 0.001(0.16) = 0.00016$, so $\hat{v}_1 = 0.00016 / (1 - 0.999) = 0.16$.
3. $\theta_1 = 1.0 - 0.1 \times \frac{0.40}{\sqrt{0.16} + 10^{-8}} \approx 0.90$.

| Statement | Verdict | Why |
| :--- | :---: | :--- |
| Momentum builds velocity and smooths flips | True | Same signs add; opposite cancel |
| Momentum makes mini-batch gradients unbiased | False | It weights past steps exponentially |
| Momentum removes the need for a learning rate | False | You still choose $\alpha$ and $\gamma$ |
| Momentum can oscillate around a minimum | True | Non-zero velocity carries past it |
| Adagrad fixes RMSProp's decaying step size | False | RMSProp fixes Adagrad |
| Adam merges RMSProp and Adagrad | False | Adam merges RMSProp and Momentum |

{{pyq:6406532136824}}

{{pyq:6406531422560}}

{{widget:optimizer}}

## L1, L2 and weight decay

Regularisation changes the learned weights even when the network architecture stays unchanged.

- **L2 (ridge)** adds $\frac{\lambda}{2} \sum_i w_i^2$ ($\lambda > 0$). Its gradient is $\lambda w_i$, so GD updates $w_i \leftarrow (1 - \eta \lambda) w_i - \eta g_i$. The factor $(1 - \eta \lambda)$ shrinks weights proportionally toward smaller magnitudes, rarely reaching exact zero.
- **L1 (lasso)** adds $\lambda \sum_i |w_i|$. Its subgradient $\lambda \, \mathrm{sign}(w_i)$ pulls every non-zero weight toward zero by the same constant amount $\eta \lambda$: $w_i \leftarrow w_i - \eta \lambda \, \mathrm{sign}(w_i) - \eta g_i$. That constant pull produces **sparse weights with many exact zeros**.
- **Weight decay** multiplies $w_i$ by $(1 - \eta \lambda)$ each step. Under plain SGD this equals L2. Under Adam, L2 passes $\lambda w_i$ into the adaptive scaling, while **decoupled weight decay (AdamW)** shrinks $w_i$ outside it.

**Worked comparison ($g_i = 0$, $\eta = 0.1$, $\lambda = 0.5$, so $\eta \lambda = 0.05$).**
- $w = 2.0$: L2 gives $1.90$ (shrink $0.10$); L1 gives $1.95$ (shrink $0.05$).
- $w = 0.2$: L2 gives $0.19$ (shrink $0.01$); L1 gives $0.15$ (shrink $0.05$).
- $w = 0.03$: L2 gives $0.0285$ (positive); L1 subgradient step gives $-0.02$ (crosses zero and can oscillate around $0$; proximal solvers clamp it to exact $0$).

<figure><svg viewBox="0 0 700 296" role="img" aria-label="L1 diamond and L2 circle constraint regions with loss contours">
<rect x="0" y="0" width="700" height="296" rx="10" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="175" y="34" fill="#e9eef4" font-size="18" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">L1 penalty (diamond)</text>
<line x1="65" y1="158" x2="285" y2="158" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="175" y1="60" x2="175" y2="250" stroke="#8b99a9" stroke-width="1.5"/>
<text x="292" y="163" fill="#b4c0cd" font-size="15" font-family="system-ui, sans-serif">w1</text>
<text x="167" y="70" fill="#b4c0cd" font-size="15" text-anchor="end" font-family="system-ui, sans-serif">w2</text>
<polygon points="175,104 229,158 175,212 121,158" fill="#5cd6b8" fill-opacity="0.16" stroke="#5cd6b8" stroke-width="2.5"/>
<ellipse cx="222" cy="86" rx="48" ry="18" transform="rotate(-14 222 86)" fill="none" stroke="#f2c57c" stroke-width="1.8" stroke-dasharray="5,4"/>
<ellipse cx="222" cy="86" rx="28" ry="10" transform="rotate(-14 222 86)" fill="none" stroke="#f2c57c" stroke-width="1.8" stroke-dasharray="5,4"/>
<circle cx="222" cy="86" r="3.5" fill="#f2c57c"/>
<circle cx="175" cy="104" r="6" fill="#5cd6b8" stroke="#1e2732" stroke-width="1.5"/>
<text x="162" y="106" fill="#5cd6b8" font-size="15" font-weight="600" text-anchor="end" font-family="system-ui, sans-serif">w1 = 0</text>
<text x="175" y="276" fill="#b4c0cd" font-size="15" text-anchor="middle" font-family="system-ui, sans-serif">Corner hits axis: sparse</text>
<line x1="350" y1="24" x2="350" y2="274" stroke="#425164" stroke-width="1.2" stroke-dasharray="4,4"/>
<text x="525" y="34" fill="#e9eef4" font-size="18" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">L2 penalty (circle)</text>
<line x1="415" y1="158" x2="635" y2="158" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="525" y1="60" x2="525" y2="250" stroke="#8b99a9" stroke-width="1.5"/>
<text x="642" y="163" fill="#b4c0cd" font-size="15" font-family="system-ui, sans-serif">w1</text>
<text x="517" y="70" fill="#b4c0cd" font-size="15" text-anchor="end" font-family="system-ui, sans-serif">w2</text>
<circle cx="525" cy="158" r="54" fill="#5cd6b8" fill-opacity="0.16" stroke="#5cd6b8" stroke-width="2.5"/>
<ellipse cx="587" cy="88" rx="46" ry="18" transform="rotate(-22 587 88)" fill="none" stroke="#f2c57c" stroke-width="1.8" stroke-dasharray="5,4"/>
<ellipse cx="587" cy="88" rx="26" ry="10" transform="rotate(-22 587 88)" fill="none" stroke="#f2c57c" stroke-width="1.8" stroke-dasharray="5,4"/>
<circle cx="587" cy="88" r="3.5" fill="#f2c57c"/>
<circle cx="549" cy="110" r="6" fill="#5cd6b8" stroke="#1e2732" stroke-width="1.5"/>
<text x="584" y="136" fill="#5cd6b8" font-size="15" font-weight="600" text-anchor="start" font-family="system-ui, sans-serif">both small</text>
<text x="525" y="276" fill="#b4c0cd" font-size="15" text-anchor="middle" font-family="system-ui, sans-serif">Smooth curve: shrinks all</text>
</svg><figcaption>Figure 1. Dashed loss contours hit the L1 diamond at a sharp corner on the axis ($w_1 = 0$, sparse), and touch the L2 circle off-axis where both weights stay small.</figcaption></figure>

## Dropout and data augmentation

**Dropout** randomly zeroes a fraction $p$ of hidden neuron activations at each training step. It never deletes bad training samples. It reduces co-adaptation (neurons relying too heavily on each other) and usually **lowers training accuracy** while helping test accuracy.

To match expected magnitudes when a fraction $1 - p$ stays active during training:
- **Classic dropout:** leave active units alone in training, and multiply activations by the **keep rate** $(1 - p)$ at test time. Multiplying by $p$ is wrong.
- **Inverted dropout** (PyTorch default): divide active units by $(1 - p)$ in training, and leave test time unchanged.

**Worked example ($p = 0.25$, keep rate $0.75$).** Four units each output $4.0$ (sum $16.0$). In classic dropout, expected training output is $0.75 \times 4.0 = 3.0$ (sum $12.0$), matching test scaling by $1 - p = 0.75$ (wrongly scaling by $p = 0.25$ gives $1.0$). In inverted dropout, kept units output $4.0 / 0.75 = 5.333$ in training, keeping the expected value at $4.0$ so test time needs no scaling.

**Data augmentation** applies label-preserving transforms (horizontal flips, crops, rotations, colour jitter) to expand visual diversity and improve generalisation. Avoid transforms that break labels, such as flipping digit `6` vertically.

**Mixup** blends two training examples $(x_i, y_i)$ and $(x_j, y_j)$ using $\lambda \in [0, 1]$ from $\text{Beta}(\alpha, \alpha)$:

$$\tilde{x} = \lambda x_i + (1 - \lambda) x_j, \qquad \tilde{y} = \lambda y_i + (1 - \lambda) y_j$$

Convex combinations **soften** labels into fractional targets and encourage linear behaviour between classes. For $\lambda = 0.6$ with $[1, 0]$ and $[0, 1]$, $\tilde{y} = [0.6, 0.4]$. Mixup never hardens labels.

{{pyq:6406532136832}}

## Batch normalisation and layer normalisation

Normalisation centres and scales activations, then applies learnable scale $\gamma$ and shift $\beta$:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat{x} + \beta$$

Here $\mu$ is the mean, $\sigma^2$ is the variance, and $\epsilon$ (such as $10^{-5}$) avoids division by zero.

| Layer | Common in | Averages over (`[N, C, H, W]`) | Uses batch | Train vs eval |
| :--- | :--- | :--- | :---: | :--- |
| BatchNorm | CNNs | One channel across `(N, H, W)` | Yes | Different |
| LayerNorm | Transformers | One example across `(C, H, W)` | No | Identical |

GroupNorm splits $C$ into fixed groups per image and normalises within each group, so it differs from BatchNorm and does not depend on batch size. On tensor `[16, 64, 32, 32]`, BatchNorm averages $16 \times 32 \times 32 = 16{,}384$ values per channel, while LayerNorm averages $64 \times 32 \times 32 = 65{,}536$ values per image.

- **BatchNorm training:** uses mini-batch $\mu_B, \sigma_B^2$ and updates exponential moving averages (running mean and variance).
- **BatchNorm inference (`model.eval()`):** freezes those **running statistics** so single-image predictions stay deterministic.

**Worked example.** One channel holds $[2, 4, 4, 6]$. Mean $\mu_B = 4.0$, population variance $\sigma_B^2 = (4+0+0+4)/4 = 2.0$ ($\sigma_B \approx 1.4142$), normalised values $[-1.4142, 0, 0, 1.4142]$. Starting from running $(0, 1)$ with momentum $0.1$ (note PyTorch's BatchNorm momentum weights the **new** batch, opposite to SGD momentum $\gamma$): $\mu_{\text{run}} = 0.9(0) + 0.1(4) = 0.4$, $\sigma^2_{\text{run}} = 0.9(1) + 0.1(2) = 1.1$ (PyTorch uses the unbiased variance $8/3 \approx 2.667$ when updating `running_var`).

{{pyq:6406531862832}}

## Reading loss curves, overfitting and tuning

Split data into three disjoint parts: **training** fits weights, **validation** selects hyperparameters and stopping epoch, and **test** stays untouched for one final unbiased generalisation score.

<figure><svg viewBox="0 0 700 280" role="img" aria-label="Training loss and validation loss curves showing underfitting, early stopping point, and overfitting">
<rect x="0" y="0" width="700" height="280" rx="10" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<rect x="76" y="42" width="144" height="184" fill="#425164" fill-opacity="0.18"/>
<rect x="360" y="42" width="296" height="184" fill="#f2c57c" fill-opacity="0.08"/>
<line x1="76" y1="226" x2="656" y2="226" stroke="#8b99a9" stroke-width="1.8"/>
<line x1="76" y1="42" x2="76" y2="226" stroke="#8b99a9" stroke-width="1.8"/>
<line x1="360" y1="42" x2="360" y2="226" stroke="#e9eef4" stroke-width="1.6" stroke-dasharray="6,5"/>
<path d="M 88 68 C 165 130, 255 174, 360 192 C 460 206, 555 212, 646 216" fill="none" stroke="#5cd6b8" stroke-width="3"/>
<path d="M 88 62 C 165 112, 255 144, 360 148 C 450 150, 540 112, 646 66" fill="none" stroke="#f2c57c" stroke-width="3"/>
<circle cx="360" cy="148" r="6" fill="#f2c57c" stroke="#1e2732" stroke-width="1.8"/>
<text x="148" y="34" fill="#b4c0cd" font-size="15" text-anchor="middle" font-family="system-ui, sans-serif">Underfitting</text>
<text x="360" y="34" fill="#e9eef4" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Early stop here</text>
<text x="530" y="34" fill="#f2c57c" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Overfitting</text>
<text x="485" y="106" fill="#f2c57c" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Validation loss</text>
<text x="485" y="192" fill="#5cd6b8" font-size="15" font-weight="600" text-anchor="middle" font-family="system-ui, sans-serif">Training loss</text>
<line x1="620" y1="81" x2="620" y2="213" stroke="#b4c0cd" stroke-width="1.6" stroke-dasharray="4,3"/>
<text x="610" y="154" fill="#b4c0cd" font-size="15" text-anchor="end" font-family="system-ui, sans-serif">Gap widens</text>
<text x="366" y="260" fill="#b4c0cd" font-size="16" text-anchor="middle" font-family="system-ui, sans-serif">Training epochs</text>
<text x="28" y="134" fill="#b4c0cd" font-size="16" text-anchor="middle" transform="rotate(-90 28 134)" font-family="system-ui, sans-serif">Loss</text>
</svg><figcaption>Figure 2. Training loss keeps falling while validation loss bottoms out and rises as the model memorises noise. Stop at the minimum validation loss.</figcaption></figure>

| Pattern | Diagnosis | Fix |
| :--- | :--- | :--- |
| Train and val both high | Underfitting | More capacity, train longer, less regularisation |
| Train falls, val rises | Overfitting | Early stopping, L2, dropout, augmentation, simpler model |
| Wild jumps or exploding | LR too high | Lower learning rate |
| Barely moves downward | LR too low | Raise LR or use momentum/Adam |

Because mini-batches are noisy, validation performance does **not** have to improve after every single update step; watch the trend across epochs. **Early stopping** halts when validation loss stops improving (similar to L2 on quadratic losses). The **weight-change criterion** halts when $\lVert \mathbf{w}_{t+1} - \mathbf{w}_t \rVert$ falls below a tiny threshold, not when error stops dropping.

On a small dataset, use **$k$-fold cross-validation**: hold out the test set, split the remaining data into $k$ folds, train $k$ times rotating the validation fold, average scores, retrain on all training data, and evaluate once on the test set.

:::trap Test-set leakage
Using the test set to pick hyperparameters or choose between models leaks test information into selection and produces an overly optimistic score.
:::

{{pyq:6406531862822}}

{{pyq:6406531422544}}

## Do not lose marks here

- **Momentum form:** paper keys use $V_t = \gamma V_{t-1} + \alpha g_t$, $\theta_{t+1} = \theta_t - V_t$. PyTorch SGD puts $\alpha$ outside $V_t$, differing whenever $V_{t-1} \neq 0$.
- **L1 vs L2:** L1 drives weights to exact zeros (diamond); L2 shrinks magnitudes smoothly (circle).
- **Dropout scaling:** dropping fraction $p$ means classic test scaling uses keep rate $1 - p$, not $p$. (Both May 2025 keys, morning and afternoon, marked scaling by $p$ alongside option B; the usual definition gives $1 - p$.)
- **Dropout target:** masks hidden activations, never bad training samples, and typically lowers training accuracy.
- **Optimiser order:** RMSProp fixes Adagrad (not reverse). Adam merges RMSProp and Momentum (not Adagrad).
- **BatchNorm modes:** batch stats plus running updates in training; frozen running stats in `model.eval()`.
- **Weight-change criterion:** checks $\lVert \mathbf{w}_{t+1} - \mathbf{w}_t \rVert < \epsilon$, not error drop.
- **Step-to-step dips:** validation loss need not improve on every single noisy update.
- **Mixup:** softens labels to fractional targets, never hardens them.

## Two-minute recap

- One epoch takes $\lfloor N / B \rfloor$ iterations if the final incomplete batch is dropped, or $\lceil N / B \rceil$ if kept.
- Paper momentum: $V_t = \gamma V_{t-1} + \alpha g_t$, $\theta_{t+1} = \theta_t - V_t$; speeds steady slopes, still needs $\alpha$.
- Adagrad sums squared gradients forever; RMSProp uses an EMA; Adam combines Momentum and RMSProp with bias correction.
- L1 gives sparse exact zeros; L2 shrinks smoothly; AdamW decouples weight decay from adaptive scaling.
- Dropout zeroes hidden units in training; classic test scales by $1 - p$, inverted scales active training units by $1/(1-p)$.
- Mixup blends image pairs and labels into soft fractional targets.
- BatchNorm averages `(N, H, W)` with running stats at eval; LayerNorm averages `(C, H, W)` identically in both modes.
- Falling train loss plus rising val loss means overfitting; fix with early stopping, L2, dropout or augmentation, and tune via validation or $k$-fold CV.

## Key terms

- **Gradient descent**: Updating parameters opposite to the loss gradient at each step.
- **Learning rate**: Scalar multiplier controlling update step size.
- **Epoch**: One full pass over the training dataset.
- **Iteration**: One parameter update from a single mini-batch.
- **Momentum**: Velocity memory of past gradients that speeds steady slopes and damps flips.
- **RMSProp**: Adaptive optimiser replacing Adagrad's growing sum with a moving average of squared gradients.
- **Adam**: Optimiser merging Momentum's first moment and RMSProp's second moment with bias correction.
- **L1 regularisation**: Absolute-weight penalty driving many weights to exact zero.
- **L2 regularisation**: Squared-weight penalty shrinking magnitudes smoothly toward zero.
- **Weight decay**: Multiplicative shrinkage of weights each step, equal to L2 under plain SGD.
- **Dropout**: Training-time masking of random hidden activations to reduce co-adaptation.
- **Mixup**: Augmentation taking convex combinations of input pairs and labels to soften targets.
- **Batch normalisation**: Channel-wise normalisation over batch and space using running stats at inference.
- **Layer normalisation**: Per-example normalisation over feature axes, identical in training and inference.
- **Early stopping**: Halting training when validation loss stops improving.
- **Weight-change criterion**: Stopping when the weight update norm falls below a threshold.
- **$k$-fold cross-validation**: Rotating validation over $k$ training splits for reliable tuning on small datasets.
- **Test-set leakage**: Using test scores to pick hyperparameters or models, biasing final accuracy upward.
