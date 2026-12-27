Backpropagation computes how much a small change in every weight or input moves a network's scalar loss, by walking a computation graph backward with the chain rule. It is not an optimizer; optimizers such as SGD and Adam read these gradients afterward to update weights. In DA5006 end-term papers, you calculate gradients by hand on small graphs, evaluate activation values and derivatives, compute softmax probabilities, and trace how gradients flow through shared convolution weights.

:::pre You need
- Basic derivatives (power rule, exponential, logarithm) and the chain rule: see [the maths page](learn-foundations.html).
- Vectors, dot products, and indexing rows (`dim=1`) vs columns (`dim=0`) in a 2D array: see [the maths page](learn-foundations.html).
- Sliding a kernel across an input grid to compute a convolution or cross-correlation: see [the maths page](learn-foundations.html).
- What a neuron's pre-activation $s = w^\top x + b$ and scalar loss $L$ mean: see [the maths page](learn-foundations.html).
:::

## What gets asked

Counts below cover the **5 end-term papers from May 2025 to May 2026** (May 2025 morning, May 2025 afternoon, September 2025 morning, January 2026 morning, May 2026 morning).

| Question pattern | Papers | Total marks | Typical marks per part |
| :--- | :--- | :--- | :--- |
| Chain rule and computation graphs | 5 of 5 | 13 | 1 to 4 |
| Activation function values | 2 of 5 | 12 | 1 |
| Activation derivatives and properties | 1 of 5 | 4 | 2 |
| Softmax calculations | 1 of 5 | 2 | 1 |
| Convolution backprop and shared weights | 1 of 5 | 2 | 2 |

Computation graphs appear in every single paper. Activation values come in multi-part sets using one neuron pre-activation across six functions. Softmax and convolution backprop appear less often, but each is reliable marks once you learn the exact rule.

## Forward pass and backward pass on a computation graph

Think of a neural network as a chain of tiny arithmetic steps arranged left to right. A **forward pass** feeds input numbers in, evaluates every step, and saves the intermediate results. A **backward pass** (backpropagation, also called reverse-mode automatic differentiation) starts at the loss with gradient $1$ and moves right to left, multiplying each incoming gradient by the step's local derivative.

### Quick refresher on partial derivatives and the chain rule

A partial derivative $\partial L / \partial w$ treats every variable except $w$ as a frozen constant and asks how fast $L$ changes when you nudge $w$. If $L$ depends on $a$ and $a$ depends on $w$, the chain rule multiplies the two rates:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial w}$$

For a quick check, suppose $a = 4w + 1$ and $L = a^2$ at $w = 1$. Forward: $a = 5$, $L = 25$. Local derivatives: $\partial L / \partial a = 2a = 10$ and $\partial a / \partial w = 4$. Multiply: $\partial L / \partial w = 10 \times 4 = 40$.

### Gate rules used on exam graphs

Every gate node receives an **upstream gradient** $\partial L / \partial \text{out}$ from the right and passes $\text{upstream} \times \text{local derivative}$ to each input on the left:

- **Add gate** ($z = u + v$): local derivatives are $\partial z / \partial u = 1$ and $\partial z / \partial v = 1$. It copies the upstream gradient unchanged to both inputs.
- **Multiply gate** ($z = u \cdot v$): local derivatives are $\partial z / \partial u = v$ and $\partial z / \partial v = u$. It swaps the inputs: the gradient flowing to $u$ equals upstream times $v$, not $u$.
- **Max gate** ($z = \max(u, v)$): local derivative is $1$ for the larger input and $0$ for the smaller input (at a tie $u = v$, frameworks pick a convention such as $0$ or $0.5$). It routes the entire upstream gradient to the winner and sends $0$ to the loser.
- **Activation gate** ($z = f(u)$): local derivative is $f'(u)$, evaluated using the forward input $u$ (or the saved output $z$).

### Worked graph: add, multiply, max, and sigmoid

Consider the graph for $L = \frac{1}{2}(a - 1)^2$ where $p = w \cdot x$, $s = p + b$, $m = \max(s, k)$, and $a = \sigma(m)$. Use inputs $w = 2$, $x = 3$, $b = -6$, and $k = -2$.

<figure><svg viewBox="0 0 700 296" role="img" aria-label="Computation graph for L equals half of sigma of max of w x plus b and k minus 1 squared, showing forward values in teal and backward gradients in amber" xmlns="http://www.w3.org/2000/svg"><defs><marker id="arr1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#8b99a9"/></marker></defs><rect x="16" y="12" width="14" height="14" rx="3" fill="#5cd6b8"/><text x="38" y="25" fill="#e9eef4" font-size="15" font-family="sans-serif">Forward value</text><rect x="174" y="12" width="14" height="14" rx="3" fill="#f2c57c"/><text x="196" y="25" fill="#e9eef4" font-size="15" font-family="sans-serif">Backward gradient (∂L/∂var)</text><text x="680" y="25" text-anchor="end" fill="#b4c0cd" font-size="15" font-family="sans-serif">L = ½(a − 1)²</text><line x1="88" y1="73" x2="136" y2="108" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="88" y1="167" x2="136" y2="136" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="179" y1="122" x2="257" y2="122" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="282" y1="214" x2="282" y2="147" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="305" y1="122" x2="376" y2="122" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="408" y1="214" x2="408" y2="146" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="438" y1="122" x2="504" y2="122" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><line x1="552" y1="122" x2="618" y2="122" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/><rect x="16" y="54" width="72" height="38" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="52" y="79" text-anchor="middle" fill="#e9eef4" font-size="16" font-family="sans-serif">w = 2</text><text x="52" y="114" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.375</text><rect x="16" y="148" width="72" height="38" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="52" y="173" text-anchor="middle" fill="#e9eef4" font-size="16" font-family="sans-serif">x = 3</text><text x="52" y="208" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.25</text><rect x="242" y="214" width="80" height="38" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="282" y="239" text-anchor="middle" fill="#e9eef4" font-size="16" font-family="sans-serif">b = −6</text><text x="282" y="274" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.125</text><rect x="368" y="214" width="80" height="38" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="408" y="239" text-anchor="middle" fill="#e9eef4" font-size="16" font-family="sans-serif">k = −2</text><text x="408" y="274" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">0</text><circle cx="156" cy="122" r="23" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="156" y="129" text-anchor="middle" fill="#e9eef4" font-size="22" font-family="sans-serif">×</text><circle cx="282" cy="122" r="23" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="282" y="129" text-anchor="middle" fill="#e9eef4" font-size="22" font-family="sans-serif">+</text><rect x="378" y="100" width="60" height="44" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="408" y="128" text-anchor="middle" fill="#e9eef4" font-size="17" font-family="sans-serif">max</text><circle cx="529" cy="122" r="23" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="529" y="128" text-anchor="middle" fill="#e9eef4" font-size="20" font-family="sans-serif">σ</text><rect x="620" y="100" width="58" height="44" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="649" y="128" text-anchor="middle" fill="#e9eef4" font-size="17" font-family="sans-serif">L</text><text x="219" y="109" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">p = 6</text><text x="219" y="147" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.125</text><text x="342" y="109" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">s = 0</text><text x="342" y="147" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.125</text><text x="472" y="109" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">m = 0</text><text x="472" y="147" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.125</text><text x="586" y="109" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">a = 0.5</text><text x="586" y="147" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">−0.5</text><text x="649" y="88" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">0.125</text><text x="649" y="167" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">1</text></svg><figcaption>Forward pass (left to right, teal) computes and stores intermediate values; backward pass (right to left, amber) multiplies each upstream gradient by the local derivative.</figcaption></figure>

**Forward pass (left to right):**

1. Multiply: $p = w \cdot x = 2 \times 3 = 6$.
2. Add: $s = p + b = 6 + (-6) = 0$.
3. Max: $m = \max(s, k) = \max(0, -2) = 0$.
4. Sigmoid: $a = \sigma(0) = \frac{1}{1 + e^0} = \frac{1}{2} = 0.5$.
5. Loss: $L = \frac{1}{2}(0.5 - 1)^2 = \frac{1}{2}(0.25) = 0.125$.

**Backward pass (right to left):**

1. Loss node: $\partial L / \partial L = 1$. Since $\frac{d}{da}\left[\frac{1}{2}(a - 1)^2\right] = a - 1$, we get $\partial L / \partial a = 1 \times (0.5 - 1) = -0.5$.
2. Sigmoid node: $\sigma'(m) = a(1 - a) = 0.5 \times 0.5 = 0.25$, so $\partial L / \partial m = (-0.5) \times 0.25 = -0.125$.
3. Max node: $s = 0$ beat $k = -2$. The gradient flows to $s$ and stops at $k$: $\partial L / \partial s = -0.125 \times 1 = -0.125$, and $\partial L / \partial k = -0.125 \times 0 = 0$.
4. Add node: both inputs receive the upstream gradient unchanged: $\partial L / \partial p = -0.125$ and $\partial L / \partial b = -0.125$.
5. Multiply node: swap inputs. $\partial L / \partial w = (-0.125) \times x = (-0.125) \times 3 = -0.375$, and $\partial L / \partial x = (-0.125) \times w = (-0.125) \times 2 = -0.25$.

The negative sign on $\partial L / \partial w = -0.375$ makes sense: raising $w$ pushes $a$ closer to $1$, which lowers the loss $L$. If instead the activation had been $\mathrm{ReLU}(s) = \max(0, s)$ with a negative input like $s = -3$, the max gate would have chosen $0$ and killed every gradient earlier in the graph ($\partial L / \partial w = \partial L / \partial x = \partial L / \partial b = 0$).

{{pyq:6406532136823}}

## Shared variables and fan-out nodes

Sometimes one variable feeds two or more arrows going forward. This is called a **fan-out** node (or a shared weight when a parameter is reused). Nudging that variable changes the loss through every outgoing branch at the same time, so the multivariable chain rule says you **add** the gradient contributions from all outgoing branches:

$$\frac{\partial L}{\partial h} = \frac{\partial L}{\partial b_1}\frac{\partial b_1}{\partial h} + \frac{\partial L}{\partial b_2}\frac{\partial b_2}{\partial h}$$

Do not average the branch gradients, multiply them, or keep only the largest one. If a variable feeds two paths that each send back gradient $3$, nudging it by a tiny step $\epsilon$ moves the loss by $3\epsilon + 3\epsilon = 6\epsilon$, so the true gradient is $6$, not $3$ or $9$.

### Worked example with a fan-out variable

Let $u = x + y$, $v = y + 2$, and $f = u \cdot v$, with inputs $x = 4$ and $y = 3$. Note that $y$ feeds both $u$ and $v$.

1. Forward pass: $u = 4 + 3 = 7$, $v = 3 + 2 = 5$, and $f = 7 \times 5 = 35$.
2. Multiply gate: $\partial f / \partial u = v = 5$ and $\partial f / \partial v = u = 7$.
3. Local derivatives: $\partial u / \partial x = 1$, $\partial u / \partial y = 1$, and $\partial v / \partial y = 1$.
4. Input $x$ has one outgoing path ($x \to u \to f$): $\partial f / \partial x = 5 \times 1 = 5$.
5. Input $y$ has two outgoing paths ($y \to u \to f$ and $y \to v \to f$): $\partial f / \partial y = (5 \times 1) + (7 \times 1) = 12$.

Quick algebraic check: $f = (x + y)(y + 2) = xy + 2x + y^2 + 2y$, so $\partial f / \partial y = x + 2y + 2 = 4 + 6 + 2 = 12$.

{{pyq:6406531422565}}

## Activation functions and their values

Without a nonlinear activation function between layers, stacking ten linear layers collapses mathematically into one linear layer. A single neuron first computes a scalar **pre-activation** $s = w^\top x + b$ (dot product of weights and inputs, plus bias), then passes $s$ through an activation function $a(s)$ to produce the output $z$.

| Activation | Formula $a(s)$ | Output range | Center | Derivative $a'(s)$ |
| :--- | :--- | :--- | :--- | :--- |
| Sigmoid | $\dfrac{1}{1 + e^{-s}}$ | $(0, 1)$ | $0.5$ | $a(s)\bigl(1 - a(s)\bigr)$ |
| Tanh | $\dfrac{e^s - e^{-s}}{e^s + e^{-s}}$ | $(-1, 1)$ | $0$ | $1 - a(s)^2$ |
| ReLU | $\max(0, s)$ | $[0, \infty)$ | n/a | $0$ if $s < 0$, $1$ if $s > 0$ |
| Leaky ReLU | $s$ if $s > 0$, $\alpha s$ if $s \le 0$ | $(-\infty, \infty)$ | n/a | $\alpha$ if $s < 0$, $1$ if $s > 0$ |
| Linear | $s$ | $(-\infty, \infty)$ | $0$ | $1$ |
| Indicator | $1$ if $s > 0$, $0$ if $s \le 0$ | $\{0, 1\}$ | n/a | $0$ (for $s \ne 0$) |
| Softplus | $\ln(1 + e^s)$ | $(0, \infty)$ | n/a | $\sigma(s)$ |

Conventions used in the exam keys:

- **Leaky ReLU slope $\alpha$**: when a question leaves $\alpha$ unstated, use $\alpha = 0.01$. When $s > 0$, you do not need $\alpha$ at all because the output is $s$.
- **Indicator function**: returns $1$ when $s > 0$ and $0$ when $s \le 0$ (not $\{-1, +1\}$).
- **Softplus**: uses the natural logarithm $\ln$ (base $e$), never $\log_{10}$. For large positive $s$, avoid overflow by computing $s + \ln(1 + e^{-s})$.

### Worked example: positive and negative pre-activations

Suppose $x = [2, -1, 3]$, $w = [0.5, -1.0, 0.2]$, and $b = -0.6$. The pre-activation is:

$$s = (2)(0.5) + (-1)(-1.0) + (3)(0.2) + (-0.6) = 1.0 + 1.0 + 0.6 - 0.6 = 2.0$$

Below are all seven activations evaluated at $s = 2.0$ and, for contrast, at a negative pre-activation $s = -1.0$:

| Activation | At $s = 2.0$ | At $s = -1.0$ |
| :--- | :--- | :--- |
| Sigmoid | $1 / (1 + e^{-2}) \approx 0.8808$ | $1 / (1 + e^{1}) \approx 0.2689$ |
| Tanh | $\tanh(2) \approx 0.9640$ | $\tanh(-1) \approx -0.7616$ |
| ReLU | $\max(0, 2) = 2$ | $\max(0, -1) = 0$ |
| Leaky ReLU ($\alpha = 0.01$) | $2$ | $0.01 \times (-1) = -0.01$ |
| Linear | $2$ | $-1$ |
| Indicator | $1$ | $0$ |
| Softplus | $\ln(1 + e^2) \approx 2.1269$ | $\ln(1 + e^{-1}) \approx 0.3133$ |

Notice that Softplus is always slightly above $\mathrm{ReLU}(s)$: $2.1269 > 2$ and $0.3133 > 0$.

{{pyq:6406531422570}}

{{pyq:6406531046072}}

## Activation derivatives and symmetry facts

Exam papers test two things here: matching each activation to its derivative formula, and judging true/false statements about sigmoid and tanh.

- **Sigmoid derivative**: writing $f = \sigma(s) = (1 + e^{-s})^{-1}$, differentiating gives $f'(s) = \frac{e^{-s}}{(1 + e^{-s})^2} = f(1 - f)$. Its maximum occurs at $s = 0$, where $f = 0.5$ and $f'(0) = 0.25$.
- **Tanh derivative**: $f(s) = \tanh(s)$ satisfies $f'(s) = \mathrm{sech}^2(s) = 1 - f(s)^2$ (where $\mathrm{sech}(s) = 1/\cosh(s)$). Its maximum is $f'(0) = 1$.
- **ReLU and Leaky ReLU derivatives**: check the sign of the **input** $s$. ReLU has slope $0$ for $s < 0$ and $1$ for $s > 0$. Leaky ReLU replaces $0$ with $\alpha = 0.01$ for $s < 0$ and keeps $1$ for $s > 0$. (At the corner $s = 0$, frameworks pick a convention such as $0$.)
- **Softplus derivative**: $\frac{d}{ds}\ln(1 + e^s) = \frac{e^s}{1 + e^s} = \sigma(s)$.

### Four sigmoid and tanh facts tested in MSQs

1. **Conversion identities**: $\tanh(x) = 2\sigma(2x) - 1$, and rearranging gives $\sigma(x) = \frac{\tanh(x/2) + 1}{2}$. Always sanity-check an option at $x = 0$: $\sigma(0) = 0.5$ and $(\tanh(0) + 1)/2 = 0.5$.
2. **Centering**: sigmoid outputs lie in $(0, 1)$, centered at $0.5$. Tanh outputs lie in $(-1, 1)$, centered at $0$.
3. **Symmetry of $\sigma'$**: since $\sigma(-x) = 1 - \sigma(x)$, we have $\sigma'(-x) = (1 - \sigma(x))\sigma(x) = \sigma'(x)$. So $\sigma'$ is an **even** function symmetric around the **y-axis** ($x = 0$), not point-symmetric around the origin $(0, 0)$. Check at $s = \pm 2$: $\sigma'(2) = \sigma'(-2) \approx 0.1050$.
4. **Vanishing at saturation**: as $|s|$ grows large, $\sigma(s)$ approaches $0$ or $1$, so $\sigma'(s) = \sigma(s)(1 - \sigma(s))$ shrinks toward $0$. At $s = \pm 10$, $\sigma'(\pm 10) \approx 0.000045$. Gradients vanish, not explode.

{{pyq:6406531422539}}

{{pyq:6406531422556}}

## Softmax and its PyTorch axis

Softmax converts a vector of raw class scores (logits) $z = [z_1, \dots, z_C]$ into positive probabilities that sum to $1$:

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

In PyTorch, `dim=1` normalizes **across each row** (moving across columns, which is the class axis for shape `[batch, classes]`). Setting `dim=0` normalizes down each column instead.

### Worked example with rounding and stability shift

Consider the PyTorch tensor `x = torch.tensor([[1., 3., 0.], [2., 2., 2.]])` and `y = torch.softmax(x, dim=1)`.

1. Pick row `0`: $z = [1.0, 3.0, 0.0]$.
2. Exponentiate: $e^{1.0} \approx 2.7183$, $e^{3.0} \approx 20.0855$, $e^{0.0} = 1.0$.
3. Sum: $Z = 2.7183 + 20.0855 + 1.0 = 23.8038$.
4. Divide each term by $Z$: $p_0 = 2.7183 / 23.8038 \approx 0.1142$, $p_1 = 20.0855 / 23.8038 \approx 0.8438$, $p_2 = 1.0 / 23.8038 \approx 0.0420$.
5. Round to 2 decimals: `[0.11, 0.84, 0.04]`. (Individually rounded entries can sum to `0.99` or `1.01`, which is expected.)

If you had wrongly used `dim=0`, column `0` would be `[1.0, 2.0]`, giving `[0.2689, 0.7311]`.

**Shift invariance (numerical stability):** subtracting the same constant from every logit leaves softmax unchanged. Subtracting $\max(z) = 3$ turns `[1, 3, 0]` into `[-2, 0, -3]`, giving exponentials $0.1353, 1.0, 0.0498$ (sum $1.1851$), which avoids overflow for large logits and yields the exact same probabilities `[0.1142, 0.8438, 0.0420]`.

**Derivative (Jacobian):** because every $p_i$ depends on every $z_j$ through the shared denominator, softmax has a matrix of derivatives:

$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$$

where $\delta_{ij} = 1$ if $i = j$ and $0$ otherwise. For row `0` above, $\partial p_0 / \partial z_0 = 0.1142(1 - 0.1142) \approx 0.1012$ and $\partial p_0 / \partial z_1 = -0.1142 \times 0.8438 \approx -0.0964$.

{{pyq:6406531862821}}

## Backpropagation through a convolution and shared weights

In a fully connected layer, each weight touches one input and one output. In a convolutional layer, two properties change backpropagation: **local connectivity** (each output sees only a small patch) and **weight sharing** (the same kernel coefficient $K[u, v]$ is reused at every spatial output position $(i, j)$).

Because a kernel weight is reused across the entire feature map, it is a giant fan-out node in the computation graph. By the multivariable chain rule, its gradient **adds contributions from every output location** where it was applied:

$$\frac{\partial L}{\partial K[u, v]} = \sum_{i, j} \frac{\partial L}{\partial Y[i, j]} \, X[i + u, j + v]$$

For example, a $3 \times 3$ kernel sliding with stride $1$ and no padding over a $5 \times 5$ input produces a $3 \times 3$ output (9 positions), so each kernel coefficient sums 9 gradient terms. To keep spatial size unchanged at stride $1$ with an odd $k \times k$ kernel, pad each side by $\lfloor k/2 \rfloor$; the number of output feature maps equals the number of filters, not the input channel depth. Contrast this with max pooling, which has zero learnable weights and routes an output gradient to only the single winning input pixel.

<figure><svg viewBox="0 0 700 228" role="img" aria-label="Weight sharing in a 1D convolution showing kernel weights k0 and k1 fanning out to outputs y0, y1, and y2 so their gradients sum over all three positions" xmlns="http://www.w3.org/2000/svg"><defs><marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#5cd6b8"/></marker><marker id="arr3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#f2c57c"/></marker></defs><line x1="28" y1="22" x2="62" y2="22" stroke="#5cd6b8" stroke-width="2.5"/><text x="72" y="27" fill="#e9eef4" font-size="15" font-family="sans-serif">paths from k₀ (3 terms summed)</text><line x1="340" y1="22" x2="374" y2="22" stroke="#f2c57c" stroke-width="2.5" stroke-dasharray="6,4"/><text x="384" y="27" fill="#e9eef4" font-size="15" font-family="sans-serif">paths from k₁ (3 terms summed)</text><line x1="122" y1="90" x2="230" y2="70" stroke="#5cd6b8" stroke-width="2" marker-end="url(#arr2)"/><line x1="122" y1="94" x2="230" y2="128" stroke="#5cd6b8" stroke-width="2" marker-end="url(#arr2)"/><line x1="122" y1="98" x2="230" y2="186" stroke="#5cd6b8" stroke-width="2" marker-end="url(#arr2)"/><line x1="122" y1="164" x2="230" y2="78" stroke="#f2c57c" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arr3)"/><line x1="122" y1="168" x2="230" y2="136" stroke="#f2c57c" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arr3)"/><line x1="122" y1="172" x2="230" y2="194" stroke="#f2c57c" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arr3)"/><rect x="26" y="74" width="96" height="40" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="74" y="100" text-anchor="middle" fill="#e9eef4" font-size="16" font-family="sans-serif">k₀ = 1</text><text x="74" y="133" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">∂L/∂k₀ = 7</text><rect x="26" y="148" width="96" height="40" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/><text x="74" y="174" text-anchor="middle" fill="#e9eef4" font-size="16" font-family="sans-serif">k₁ = −2</text><text x="74" y="207" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">∂L/∂k₁ = −2</text><rect x="234" y="54" width="214" height="40" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="341" y="80" text-anchor="middle" fill="#e9eef4" font-size="15" font-family="sans-serif">y₀ = k₀x₀ + k₁x₁ = 0</text><rect x="234" y="112" width="214" height="40" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="341" y="138" text-anchor="middle" fill="#e9eef4" font-size="15" font-family="sans-serif">y₁ = k₀x₁ + k₁x₂ = −5</text><rect x="234" y="170" width="214" height="40" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="341" y="196" text-anchor="middle" fill="#e9eef4" font-size="15" font-family="sans-serif">y₂ = k₀x₂ + k₁x₃ = 3</text><text x="472" y="80" fill="#b4c0cd" font-size="15" font-family="sans-serif">g₀ = 1  (x₀=2, x₁=1)</text><text x="472" y="138" fill="#b4c0cd" font-size="15" font-family="sans-serif">g₁ = −1  (x₁=1, x₂=3)</text><text x="472" y="196" fill="#b4c0cd" font-size="15" font-family="sans-serif">g₂ = 2  (x₂=3, x₃=0)</text></svg><figcaption>Each kernel weight acts as a fan-out node feeding every output position. On the backward pass, $k_0$ sums its three contributions ($1 \times 2 + (-1) \times 1 + 2 \times 3 = 7$) and $k_1$ sums its three ($1 \times 1 + (-1) \times 3 + 2 \times 0 = -2$).</figcaption></figure>

### Worked 1D example: weight and input gradients

Let input $x = [2, 1, 3, 0]$ and kernel $k = [1, -2]$ with stride $1$ and no padding (cross-correlation, the PyTorch `Conv1d` convention).

- Forward: $y_0 = 1(2) + (-2)(1) = 0$, $y_1 = 1(1) + (-2)(3) = -5$, $y_2 = 1(3) + (-2)(0) = 3$.
- Suppose upstream gradients are $g = \partial L / \partial y = [1, -1, 2]$.
- Kernel gradients (sum over all 3 positions):
  - $\partial L / \partial k_0 = g_0 x_0 + g_1 x_1 + g_2 x_2 = 1(2) + (-1)(1) + 2(3) = 7$.
  - $\partial L / \partial k_1 = g_0 x_1 + g_1 x_2 + g_2 x_3 = 1(1) + (-1)(3) + 2(0) = -2$.
- Input gradients (sum every output that used $x_j$):
  - $\partial L / \partial x_0 = g_0 k_0 = 1(1) = 1$.
  - $\partial L / \partial x_1 = g_0 k_1 + g_1 k_0 = 1(-2) + (-1)(1) = -3$.
  - $\partial L / \partial x_2 = g_1 k_1 + g_2 k_0 = (-1)(-2) + 2(1) = 4$.
  - $\partial L / \partial x_3 = g_2 k_1 = 2(-2) = -4$.

:::key Convolution vs correlation on the backward pass
Match the operator to the forward definition used in the question ("full" means zero-padded at the boundaries so every input index receives its gradient):
- If forward is **cross-correlation** $Y[i, j] = \sum_{u,v} K[u, v] X[i+u, j+v]$ (as in PyTorch), then $\partial L / \partial X$ is a full **convolution** of $\partial L / \partial Y$ with the $180^\circ$-flipped kernel $K_{\text{rot}}$. (In the 1D example above, flipping `[1, -2]` gives `[-2, 1]`.)
- If forward is true mathematical **convolution** ($*$) $Y[u, v] = \sum_{a,b} X[u-a, v-b] K[a, b]$, then $\partial L / \partial X = \frac{\partial L}{\partial Y} \oplus K$, a full **cross-correlation** ($\oplus$) with the **unflipped** kernel $K$. On the same inputs with valid $u \in \{1, 2, 3\}$ ($y_0 = x_1 k_0 + x_0 k_1$, $y_1 = x_2 k_0 + x_1 k_1$, $y_2 = x_3 k_0 + x_2 k_1$) and $g = [1, -1, 2]$, $\partial L / \partial x = [g_0 k_1,\; g_0 k_0 + g_1 k_1,\; g_1 k_0 + g_2 k_1,\; g_2 k_0] = [-2, 3, -5, 2]$.
:::

{{pyq:640653821593}}

## Do not lose marks here

- **Multiply gate swaps inputs**: for $e = c \cdot d$, $\partial e / \partial c = d$, not $c$. With $c = 7, d = -2$, the gradient to $c$ is $-2$, not $7$.
- **Fan-out sums, never averages**: if $h$ feeds two branches contributing $4$ and $4$, $\partial L / \partial h = 8$, not $4$ and not $16$.
- **Backprop is not an optimizer**: backprop computes gradients; SGD and Adam update weights.
- **Check the sign of the pre-activation for ReLU**: $\mathrm{ReLU}'(s) = 0$ when $s < 0$ and $1$ when $s > 0$. Watch for matching-question traps that flip $s < 0$ and $s \ge 0$.
- **Forgetting the bias $b$ or flipping a minus sign**: in $s = w^\top x + b$, skipping $b$ corrupts every activation subquestion in a multi-part set.
- **Sigmoid and tanh identities**: $\sigma(x) = (\tanh(x/2) + 1)/2$ (plus, not minus). Sigmoid is centered at $0.5$ and tanh at $0$ (do not swap them). $\sigma'$ is symmetric across the y-axis, not around the origin, and vanishes at saturation. The May 2025 afternoon key marked `0.99` (truncated) for $\sigma(26.01)$; exact rounding to 2 decimals gives `1.00`.
- **Softplus base and size**: use natural log $\ln$, not $\log_{10}$. For positive $s$, softplus is strictly greater than $s$ (e.g., $\ln(1 + e^2) \approx 2.13 > 2$).
- **Softmax axis and rounding**: `dim=1` normalizes rows; rounding `0.6652` to 2 decimals gives `0.67`, not `0.66`. Do not divide raw logits without exponentiating first.
- **Weight sharing vs max pooling**: a convolution kernel accumulates gradients from every spatial position where it was applied; max pooling routes a gradient only to the single winning pixel.

## Two-minute recap

- Backpropagation runs forward to save intermediate values, then runs backward multiplying each upstream gradient by the node's local derivative.
- Add copies the gradient unchanged; multiply swaps its inputs; max sends the gradient to the winner and $0$ to the loser.
- When one variable feeds multiple branches (fan-out or shared weight), sum all incoming branch gradients.
- Sigmoid is centered at $0.5$ with $\sigma' = \sigma(1 - \sigma)$ (even around the y-axis, peaks at $0.25$, vanishes at saturation). Tanh is centered at $0$ with $\tanh' = 1 - \tanh^2$.
- ReLU outputs $\max(0, s)$ with slope $0$ for $s < 0$ and $1$ for $s > 0$. Leaky ReLU uses slope $\alpha = 0.01$ for $s < 0$. Softplus is $\ln(1 + e^s)$ and its derivative is $\sigma(s)$.
- Softmax computes $e^{z_i} / \sum_j e^{z_j}$ along `dim=1` (rows); subtract $\max(z)$ first to avoid overflow without changing the output.
- In a CNN, each kernel weight gradient sums $\frac{\partial L}{\partial Y[i,j]} X[i+u, j+v]$ across all output locations; forward convolution ($*$) pairs with backward correlation ($\oplus$) using the unflipped kernel.

## Key terms

- **Backpropagation**: Reverse-mode automatic differentiation that computes gradients of a scalar loss with respect to every parameter by applying the chain rule backward through a computation graph.
- **Computation graph**: A directed graph where nodes represent operations or variables and edges show how intermediate values flow into the final loss.
- **Forward pass**: Evaluating a network from inputs to loss and saving intermediate node values needed for derivatives.
- **Local derivative**: The partial derivative of a single gate's output with respect to one of its direct inputs.
- **Upstream gradient**: The gradient of the final loss with respect to a node's output, passed in from downstream layers during backpropagation.
- **Fan-out node**: A variable that feeds into two or more downstream branches, whose total gradient is the sum of all branch gradients.
- **Pre-activation**: The weighted sum of inputs plus bias $s = w^\top x + b$ computed before applying an activation function.
- **Sigmoid**: Smooth S-shaped activation $\sigma(s) = 1 / (1 + e^{-s})$ mapping real numbers to $(0, 1)$, centered at $0.5$.
- **Tanh**: Smooth S-shaped activation $\tanh(s)$ mapping real numbers to $(-1, 1)$, centered at $0$.
- **ReLU**: Rectified Linear Unit $\max(0, s)$, which zeroes negative inputs and passes positive inputs unchanged with slope $1$.
- **Leaky ReLU**: ReLU variant with a small positive slope $\alpha$ (commonly $0.01$) for negative inputs so gradients do not drop to zero.
- **Softplus**: Smooth upper approximation to ReLU defined as $\ln(1 + e^s)$, whose derivative is the sigmoid function.
- **Indicator function**: Hard binary step activation returning $1$ for positive input and $0$ otherwise.
- **Softmax**: Normalization function $e^{z_i} / \sum_j e^{z_j}$ turning a vector of logits into positive probabilities summing to $1$.
- **Saturation**: The flat extreme region of sigmoid or tanh where the derivative approaches $0$, causing gradients to vanish.
- **Weight sharing**: Reusing the same convolution kernel coefficients across all spatial locations, so each coefficient accumulates gradients from every output position.
