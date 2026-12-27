Diffusion models generate images by learning to reverse a gradual noising process: they add random Gaussian noise to a clean image over many steps, then train a neural network to strip that noise back off. In DA5006 end-term papers, this topic appears in short concept questions on classifier-free guidance and one-step arithmetic problems on forward sampling, reverse step counts, and linear noise schedules.

:::pre You need
- Core maths (mean, variance, normal distribution, products, and square roots): see [the maths page](learn-foundations.html).
- Variance: a non-negative number that measures how widely random values spread around their mean; standard Gaussian noise $\epsilon \sim \mathcal{N}(0, 1)$ has mean $0$ and variance $1$.
- Arithmetic sequence average: if values change linearly from $a$ to $b$, their mean across all terms is $(a + b)/2$ and their sum over $T$ terms is $T(a + b)/2$.
- Ceiling rounding $\lceil x \rceil$: round $x$ up to the next whole number, because you cannot take a fractional step.
:::

## What gets asked

These counts cover the 5 end-term papers from May 2025 to May 2026.

| Question pattern | Frequency | Marks per part |
| :--- | :--- | :--- |
| Classifier-free guidance (effect of scale $\gamma$) | 3 of 5 papers (5 marks total) | 1 to 2 marks |
| Reverse denoising steps (constant variance drop) | 2 of 5 papers (4 marks total) | 2 marks |
| Noise schedule variance sum (linear $\beta_t$) | 2 of 5 papers (4 marks total) | 2 marks |
| Direct DDPM forward sample ($x_t$ from $x_0$) | 1 of 5 papers (4 marks total) | 4 marks |

## Adding noise step by step

Start with a clean image $x_0$. Think of dropping tiny amounts of ink into clear water one drop at a time until nothing of the original picture remains. In a Denoising Diffusion Probabilistic Model (DDPM), each forward step $t = 1, 2, \dots, T$ shrinks the previous image slightly and adds fresh standard Gaussian noise $\epsilon_t \sim \mathcal{N}(0, 1)$.

Three schedule symbols control the noise level at step $t$:

- $\beta_t \in (0, 1)$ is the **noise variance** added at step $t$.
- $\alpha_t = 1 - \beta_t$ is the **signal fraction** kept at that single step.
- $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i = \alpha_1 \alpha_2 \cdots \alpha_t$ is the **cumulative signal product** surviving from $x_0$ to $x_t$.

One forward step updates $x_{t-1}$ to $x_t$ using square roots so that the total variance stays equal to $1$ whenever $x_{t-1}$ has unit variance:

$$x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon_t = \sqrt{\alpha_t}\, x_{t-1} + \sqrt{1 - \alpha_t}\, \epsilon_t$$

<figure><svg viewBox="0 0 700 185" role="img" aria-label="DDPM forward noising chain from x0 to xT with a direct shortcut arrow from x0 to xt and a reverse denoising step using a neural network"><defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker><marker id="arrH" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker><marker id="arrS" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#f2c57c"/></marker></defs><rect x="28" y="64" width="90" height="50" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="73" y="94" text-anchor="middle" fill="#e9eef4" font-size="18" font-family="sans-serif">x<tspan dy="5" font-size="15">0</tspan></text><text x="73" y="136" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">clean</text><rect x="198" y="64" width="90" height="50" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="243" y="94" text-anchor="middle" fill="#e9eef4" font-size="18" font-family="sans-serif">x<tspan dy="5" font-size="15">t-1</tspan></text><rect x="378" y="64" width="90" height="50" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="423" y="94" text-anchor="middle" fill="#e9eef4" font-size="18" font-family="sans-serif">x<tspan dy="5" font-size="15">t</tspan></text><rect x="572" y="64" width="90" height="50" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="617" y="94" text-anchor="middle" fill="#e9eef4" font-size="18" font-family="sans-serif">x<tspan dy="5" font-size="15">T</tspan></text><text x="617" y="136" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">noise</text><line x1="120" y1="81" x2="194" y2="81" stroke="#8b99a9" stroke-width="1.6" stroke-dasharray="5,4" marker-end="url(#arr)"/><text x="157" y="72" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">…</text><line x1="290" y1="81" x2="374" y2="81" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr)"/><text x="332" y="72" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">+β<tspan dy="4" font-size="15">t</tspan></text><line x1="470" y1="81" x2="568" y2="81" stroke="#8b99a9" stroke-width="1.6" stroke-dasharray="5,4" marker-end="url(#arr)"/><text x="519" y="72" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">…</text><path d="M 73 62 Q 248 12 423 62" fill="none" stroke="#5cd6b8" stroke-width="2" marker-end="url(#arrH)"/><text x="248" y="28" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">Direct jump using ᾱ<tspan dy="4" font-size="15">t</tspan><tspan dy="-4"> = ∏ α</tspan><tspan dy="4" font-size="15">i</tspan></text><line x1="376" y1="100" x2="292" y2="100" stroke="#f2c57c" stroke-width="2" marker-end="url(#arrS)"/><text x="334" y="138" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">reverse step</text><text x="334" y="160" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">uses ε<tspan dy="4" font-size="15">θ</tspan><tspan dy="-4">(x</tspan><tspan dy="4" font-size="15">t</tspan><tspan dy="-4">, t)</tspan></text></svg><figcaption>Forward diffusion adds small noise steps governed by $\beta$, while the cumulative product $\bar{\alpha}$ lets you jump straight from clean $x_0$ to noisy $x_t$. Reverse generation walks backward using the noise predicted by the network.</figcaption></figure>

Compute $\alpha_t$ and $\bar{\alpha}_t$ by hand for a three-step schedule $\beta_1 = 0.10$, $\beta_2 = 0.20$, $\beta_3 = 0.25$:

| Step $t$ | $\beta_t$ | $\alpha_t = 1 - \beta_t$ | $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$ | $\sqrt{\bar{\alpha}_t}$ | $\sqrt{1 - \bar{\alpha}_t}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $1$ | $0.10$ | $0.90$ | $0.900$ | $0.949$ | $0.316$ |
| $2$ | $0.20$ | $0.80$ | $0.90 \times 0.80 = 0.720$ | $0.849$ | $0.529$ |
| $3$ | $0.25$ | $0.75$ | $0.72 \times 0.75 = 0.540$ | $0.735$ | $0.678$ |

As $t$ rises, $\bar{\alpha}_t$ shrinks toward $0$, so the signal factor $\sqrt{\bar{\alpha}_t}$ drops and the noise factor $\sqrt{1 - \bar{\alpha}_t}$ grows toward $1$. Notice that you multiply the $\alpha_i$ values; you do not add the $\beta_i$ values.

## Jumping straight to step $t$

Running $1000$ sequential steps for every training image would be slow. Because a sum of independent Gaussian noises is still a single Gaussian, unrolling the step-by-step equation collapses into one closed-form jump from $x_0$ to any step $t$:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$$

Here $x_0$ is the clean value, $\bar{\alpha}_t \in [0, 1]$ is the cumulative signal product at step $t$, and $\epsilon \sim \mathcal{N}(0, 1)$ is one standard normal noise draw. The two weights satisfy $(\sqrt{\bar{\alpha}_t})^2 + (\sqrt{1 - \bar{\alpha}_t})^2 = \bar{\alpha}_t + (1 - \bar{\alpha}_t) = 1$, which keeps total variance preserved when $x_0$ and $\epsilon$ are independent with variance $1$.

**Worked example.** Suppose $\bar{\alpha}_t = 0.49$, $x_0 = 3$, and $\epsilon = -0.4$. Compute $x_t$ to three decimal places.

1. Signal coefficient: $\sqrt{0.49} = 0.7$.
2. Signal term: $0.7 \times 3 = 2.1$.
3. Noise variance fraction: $1 - 0.49 = 0.51$.
4. Noise coefficient: $\sqrt{0.51} \approx 0.714143$.
5. Noise term: $0.714143 \times (-0.4) \approx -0.285657$.
6. Sum: $x_t = 2.1 - 0.285657 = 1.814343 \approx 1.814$.

:::trap Never drop the square roots
If you plug in $\bar{\alpha}_t$ and $1 - \bar{\alpha}_t$ directly without square roots, the example above gives $0.49 \times 3 + 0.51 \times (-0.4) = 1.266$. That is wrong because $\bar{\alpha}_t$ and $1 - \bar{\alpha}_t$ are variances, and a random variable is scaled by standard deviation (the square root of variance).
:::

## What the network predicts and reverse steps

During training, you pick a clean image $x_0$, sample a random step $t$ and noise $\epsilon$, jump straight to $x_t$, and feed $(x_t, t)$ into a denoising network $\epsilon_\theta$. Rather than outputting the clean image directly, the network predicts the noise $\hat{\epsilon} = \epsilon_\theta(x_t, t)$ that was mixed in. It trains with mean squared error (MSE) between true and predicted noise:

$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon}\bigl[\lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2\bigr]$$

For a two-pixel example with true noise $\epsilon = [0.5, -1.0]$ and prediction $\hat{\epsilon} = [0.3, -0.6]$, the errors are $[0.2, -0.4]$, squared errors are $[0.04, 0.16]$, and $\text{MSE} = (0.04 + 0.16)/2 = 0.10$.

Once trained, you can estimate the clean image from any $x_t$ by rearranging the forward equation: $\hat{x}_0 = (x_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}) / \sqrt{\bar{\alpha}_t}$. In real DDPM sampling, however, you step backward one step at a time from $x_T$ to $x_0$. The mean of the reverse step $x_{t-1}$ is:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\,\epsilon_\theta(x_t, t)\right)$$

Using our earlier schedule at $t = 2$ ($\beta_2 = 0.20$, $\alpha_2 = 0.80$, $\bar{\alpha}_2 = 0.72$), with $x_2 = 1.0$ and $\hat{\epsilon} = 0.5$:

1. $\beta_2 / \sqrt{1 - \bar{\alpha}_2} = 0.20 / \sqrt{0.28} \approx 0.20 / 0.529150 \approx 0.377964$.
2. Inside the brackets: $1.0 - 0.377964 \times 0.5 = 0.811018$.
3. Multiply by $1 / \sqrt{0.80} \approx 1.118034$: $\mu_\theta \approx 0.907$.

In contrast, the 2024 and 2025 end-term numerical questions use a **simplified linear countdown** for the reverse process. Each step removes a constant variance $\Delta v_{\text{step}}$ from starting variance $v_{\text{start}}$ down to target variance $v_{\text{target}}$. The required number of integer steps is:

$$n = \left\lceil \frac{v_{\text{start}} - v_{\text{target}}}{\Delta v_{\text{step}}} \right\rceil$$

**Worked example.** Variance starts at $0.85$ at $T = 40$ and drops by $0.04$ per step. Find how many steps reach $0.10$ or lower. Compute $(0.85 - 0.10) / 0.04 = 0.75 / 0.04 = 18.75$. After $18$ steps, variance is $0.85 - 18 \times 0.04 = 0.13$ (still above $0.10$). After $19$ steps, variance is $0.85 - 19 \times 0.04 = 0.09 \le 0.10$. So the answer is $19$ steps. If the division is exact, for example $(0.80 - 0.20)/0.05 = 12$, report $12$ steps, not the resulting timestep label $T - 12$.

{{pyq:6406531422561}}

{{pyq:6406531431365}}

## Simplified variance-sum questions versus real DDPM

Several 2024 and 2025 papers ask for the "total variance of the noise added over $T$ timesteps" when $\beta_t$ varies linearly from $\beta_1$ to $\beta_T$, with a hint to use the average variance per step. That asks for the direct arithmetic-series sum:

$$\sum_{t=1}^{T} \beta_t = T \cdot \bar{\beta}, \qquad \bar{\beta} = \frac{\beta_1 + \beta_T}{2}$$

**Worked example.** Suppose $\beta_t$ increases linearly from $\beta_1 = 0.01$ to $\beta_{100} = 0.05$ over $T = 100$ steps.

1. Average variance per step: $\bar{\beta} = (0.01 + 0.05)/2 = 0.03$.
2. Sum over $100$ steps: $100 \times 0.03 = 3.00$.

:::key Exam convention versus real DDPM
Follow the prompt hint on variance-sum questions and compute $T(\beta_1 + \beta_T)/2$. In real DDPM, noise variances do not add up past $1$: at step $t$, the previous signal and noise are shrunk by $\alpha_t = 1 - \beta_t$ before adding $\beta_t$. For the linear schedule $0.01$ to $0.05$ over $T = 100$ steps above, the real cumulative signal product is $\bar{\alpha}_{100} \approx 0.0472$, so the actual variance of the accumulated noise in $x_{100}$ is $1 - \bar{\alpha}_{100} \approx 0.9528$, not $3.00$. Real DDPMs also normally increase $\beta_t$ over time, whereas some exam prompts decrease it.
:::

{{pyq:6406531422562}}

## Classifier-free guidance

Suppose you want a diffusion model to draw a picture matching a text prompt $c$. Classifier guidance uses gradients from a second, separately trained classifier that judges noisy images. Classifier-free guidance (CFG) removes that external classifier completely. During training, you randomly drop the condition $c$ part of the time (replacing it with a null token $\varnothing$) so a single denoising network learns both the conditional prediction $\epsilon_c = \epsilon_\theta(x_t, c)$ and the unconditional prediction $\epsilon_u = \epsilon_\theta(x_t, \varnothing)$.

At each sampling step, you run the network twice and blend the two predictions using the guidance scale $\gamma$:

$$\tilde{\epsilon}(x_t, c) = \epsilon_u + \gamma(\epsilon_c - \epsilon_u)$$

Some papers write an alternative form $\tilde{\epsilon} = \epsilon_c + w(\epsilon_c - \epsilon_u) = (1 + w)\epsilon_c - w\epsilon_u$, where $w = \gamma - 1$. In the papers for this course, the symbol $\gamma$ uses the $\epsilon_u + \gamma(\epsilon_c - \epsilon_u)$ form.

**Worked example.** Suppose $\epsilon_u = 0.2$ and $\epsilon_c = 1.0$, so the conditioning shift is $\epsilon_c - \epsilon_u = 0.8$.

| Guidance scale $\gamma$ | Calculation $\epsilon_u + \gamma(\epsilon_c - \epsilon_u)$ | Result $\tilde{\epsilon}$ | Effect on sampling |
| :--- | :--- | :--- | :--- |
| $\gamma = 0$ | $0.2 + 0 \times 0.8$ | $0.2$ | Pure unconditional generation; ignores $c$, still realistic, highest diversity |
| $\gamma = 1$ | $0.2 + 1 \times 0.8$ | $1.0$ | Plain conditional generation; no extra boost |
| $\gamma = 2.5$ | $0.2 + 2.5 \times 0.8$ | $2.2$ | Extrapolates past $\epsilon_c$; stronger match to $c$ |
| $\gamma = 5$ | $0.2 + 5 \times 0.8$ | $4.2$ | Very high fidelity to $c$; narrow diversity, risk of over-saturation |

Larger $\gamma$ pushes generation harder in the direction of the condition $c$ relative to unconditional images. It creates a fidelity-versus-diversity trade-off and does not eliminate mode collapse.

{{pyq:6406531862825}}

{{pyq:6406531431358}}

{{widget:ddpm}}

## Do not lose marks here

- **Forgetting the square roots in $x_t$:** write $\sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$, not $\bar{\alpha}_t x_0 + (1 - \bar{\alpha}_t)\epsilon$. For $\bar{\alpha}_t = 0.49, x_0 = 3, \epsilon = -0.4$, the right answer is $1.814$, not $1.266$.
- **Rounding step counts down:** if $(v_{\text{start}} - v_{\text{target}})/\Delta v_{\text{step}} = 18.75$, you need $19$ steps, not $18$, because at step $18$ the variance is still above the target.
- **Reporting $T - n$ instead of $n$:** in reverse countdown questions, $n$ is the number of reverse steps taken, not the remaining timestep index or total horizon $T$.
- **Missing the factor of $1/2$ in linear sums:** sum of $\beta_t$ is $T(\beta_1 + \beta_T)/2$. Do not compute $T(\beta_1 + \beta_T)$ or $T \cdot \beta_1$.
- **Confusing the two CFG conventions:** under $\epsilon_u + \gamma(\epsilon_c - \epsilon_u)$ (used in these exams), $\gamma = 0$ is unconditional and $\gamma = 1$ is conditional; under $\epsilon_c + w(\epsilon_c - \epsilon_u)$, $w = 0$ is conditional.
- **Claiming CFG equals classifier guidance or fixes mode collapse:** CFG uses no external classifier, and very large $\gamma$ reduces diversity rather than setting mode collapse to zero.

## Two-minute recap

- Forward DDPM sets $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$, with both $\alpha_t$ and $\bar{\alpha}_t$ shrinking as $t$ grows.
- Jump straight from clean $x_0$ to noisy $x_t$ via $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$.
- The denoising network $\epsilon_\theta(x_t, t)$ predicts the Gaussian noise $\epsilon$ using MSE loss.
- Simplified exam reverse-step questions count $\lceil (v_{\text{start}} - v_{\text{target}})/\Delta v_{\text{step}} \rceil$; report the step count $n$, rounded up.
- Simplified exam variance-sum questions compute $T(\beta_1 + \beta_T)/2$, whereas real DDPM bounds noise variance at $1 - \bar{\alpha}_t < 1$.
- CFG combines unconditional and conditional predictions from one network trained with conditioning dropout: $\tilde{\epsilon} = \epsilon_u + \gamma(\epsilon_c - \epsilon_u)$.
- Increasing $\gamma$ improves alignment with $c$ but lowers sample diversity at large values; $\gamma = 0$ gives unconditional sampling.

## Key terms

- **Diffusion model**: A generative model that learns to reverse a step-by-step noise corruption process to create data from random noise.
- **DDPM**: Denoising Diffusion Probabilistic Model, the standard discrete-time formulation using Gaussian noise schedules $\beta_t$.
- **Noise schedule**: The sequence of step variances $\beta_1, \dots, \beta_T \in (0, 1)$ controlling how quickly noise replaces signal.
- **Signal fraction $\alpha_t$**: The value $1 - \beta_t$ representing the fraction of signal variance retained at a single forward step $t$.
- **Cumulative signal product $\bar{\alpha}_t$**: The product $\prod_{i=1}^{t} \alpha_i$ measuring how much original signal $x_0$ survives at step $t$.
- **Forward process**: The fixed procedure that gradually adds Gaussian noise from clean $x_0$ to noisy $x_T$.
- **Reverse process**: The learned denoising procedure that moves backward from $x_T$ to generate a clean sample $x_0$.
- **Noise prediction network**: The neural network $\epsilon_\theta(x_t, t)$ trained with MSE loss to estimate the noise inside $x_t$.
- **Classifier-free guidance**: A sampling technique that blends unconditional and conditional predictions from one model without an external classifier.
- **Guidance scale $\gamma$**: The weight in $\epsilon_u + \gamma(\epsilon_c - \epsilon_u)$ controlling the trade-off between condition alignment and sample diversity.
- **Conditioning dropout**: Randomly replacing the condition $c$ with a null token $\varnothing$ during training so one model learns both predictions.
- **Fidelity-diversity trade-off**: The balance where larger guidance scales match the prompt more closely while producing less varied samples.
