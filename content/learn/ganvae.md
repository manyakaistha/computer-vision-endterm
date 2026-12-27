Generative models learn how data is distributed so they can create new samples, detect outliers, or model classes with Bayes' rule. The two families this lesson covers are variational autoencoders (VAEs), which learn a smooth latent space with an explicit probability bound, and generative adversarial networks (GANs), which train two competing networks without writing down a density. In the end term, this topic mixes short concept questions (true-or-false lists, matching, and named variants) with quick arithmetic on reparameterisation and KL divergence.

:::pre You need
- Mean, variance, standard deviation, and the normal distribution $\mathcal{N}(\mu, \sigma^2)$, plus natural logarithms $\ln$ (written $\log$ in the papers) and exponentials $e^x$; review [the maths page](learn-foundations.html) if rusty.
- KL divergence as a measure of mismatch between two probability distributions, also on [the maths page](learn-foundations.html).
- Bayes' rule: $P(y \mid x) = \dfrac{P(x \mid y) P(y)}{P(x)}$, where $x$ is an image or feature vector and $y$ is a class label.
- Basic layers, parameters, and backpropagation: gradients flow backward through addition, multiplication, and smooth functions, not through random sampling steps.
- Elementwise vector multiplication ($\odot$): multiply matching positions separately to keep the same vector length; never sum them into a dot product.
- Diffusion models appear in comparison statements; see [the diffusion lesson](learn-diffusion.html) for their full equations.
:::

## What gets asked

Counts below come from the 5 end-term papers from May 2025 to May 2026.

| Question pattern | Papers with it | Total marks in window | Typical marks per part |
| :--- | :--- | :--- | :--- |
| Reparameterisation arithmetic ($z = \mu + \sigma \odot \epsilon$) | 2 of 5 | 10 | 1 to 2 |
| Generative against discriminative (and family comparisons) | 2 of 5 | 7 | 1 to 3 |
| VAE KL divergence and VQ-VAE codebook | 2 of 5 | 6 | 2 to 4 |
| GAN training, equilibrium, and named variants | 2 of 5 | 4 | 2 |

## Generative models against discriminative models

Think of sorting apples from oranges. A discriminative model learns only the fence between the two groups: given an image $x$, it outputs the class probability $P(y \mid x)$ directly. A generative model learns what apples look like and what oranges look like, so it can judge whether a strange photo looks like neither (an outlier) and can draw new examples.

Formally, three setups appear in the papers:

- **Discriminative model** learns $P(y \mid x)$ or a direct decision boundary. It predicts labels and learns supervised features. It cannot sample new inputs $x$ or spot low-probability outliers. Examples: CNN, logistic regression, SVM.
- **Unconditional generative model** learns the data distribution $P(x)$ without labels. It can sample new data, detect outliers (low $P(x)$), and learn unsupervised features. Examples: vanilla VAE, vanilla GAN.
- **Conditional generative model** learns $P(x \mid y)$ (and via Bayes' rule, the joint $P(x, y)$). It generates samples for a chosen label $y$ and can assign labels via Bayes' rule while rejecting unlikely inputs as outliers. Examples: conditional GAN (cGAN), and generative classifiers such as Naive Bayes, Linear Discriminant Analysis (LDA), and Quadratic Discriminant Analysis (QDA).

:::trap Name trap
Quadratic Discriminant Analysis (QDA) and Linear Discriminant Analysis (LDA) are **generative** classifiers, despite the word "discriminant" in their names. Each fits a Gaussian $P(x \mid y)$ per class and a prior $P(y)$, then applies Bayes' rule.
:::

A separate one-mark fact from the September 2025 paper: a **disentangled representation** stores each underlying factor (such as pose, scale, or lighting) in its own latent coordinate. You evaluate disentanglement with the **Mutual Information Gap (MIG)**, which checks how much more strongly each factor correlates with its top latent coordinate than with its second-best coordinate. A score near $1$ means clean separation; $0$ means factors are tangled. Do not confuse MIG (an evaluation metric) with KL divergence (a VAE training penalty).

### Comparing GAN, VAE, diffusion, and autoregressive models

Recent end-term papers ask true-or-false and "select all correct" statements across generative model families. Use this table to check each option fast.

| Property | VAE | GAN | Diffusion (DDPM) | Autoregressive |
| :--- | :--- | :--- | :--- | :--- |
| Core mechanism | Encoder $q(z \mid x)$ and decoder $p(x \mid z)$ | Generator $G$ against discriminator $D$ | Fixed forward noising, learned reverse denoising | Factorises joint via chain rule $\prod_i p(x_i \mid x_{<i})$ |
| Training objective | Maximises ELBO (lower bound on $\log p(x)$) | Adversarial minimax game (two-player) | Noise prediction loss (variational bound) | Exact maximum likelihood |
| Density type | Explicit (tractable lower bound) | Implicit (no explicit $p(x)$ formula) | Explicit (iterative bound) | Explicit (exact likelihood) |
| Requires encoder | Yes | No (maps noise $z$ to $G(z)$) | No | No |
| Requires discriminator | No | Yes | No | No |
| Sample sharpness | Often blurrier (pixel-wise MSE averages outputs) | Sharp | Very sharp and diverse | Sharp, slow sampling |
| Key trade-off | Blurry reconstructions | Unstable training, mode collapse | Step count trades speed against quality | Sequential pixel generation is slow |

:::note Classifier guidance against classifier-free guidance
In conditional diffusion, **classifier guidance** uses a separate external classifier at sampling time to steer generations toward a class. **Classifier-free guidance** needs no external classifier; it combines conditional and unconditional predictions from the diffusion model itself.
:::

{{pyq:6406531862824}}

{{pyq:640653904323}}

## Maximum likelihood and KL divergence

To fit a model distribution $p_\theta(x)$ to a real data distribution $P_D(x)$, you need a score for how badly they disagree. **Maximum likelihood estimation (MLE)** chooses parameters $\theta$ that make the observed training data most probable under $p_\theta$. That is the same as minimising the **negative log-likelihood** $-\mathbb{E}_{x \sim P_D}[\log p_\theta(x)]$.

**KL divergence** (Kullback-Leibler divergence) measures how one distribution $P$ diverges from another distribution $Q$. For discrete outcomes with natural logarithm $\ln$ (units are **nats**):

$$D_{\mathrm{KL}}(P \parallel Q) = \sum_x P(x) \ln \frac{P(x)}{Q(x)}$$

- **Non-negative:** $D_{\mathrm{KL}}(P \parallel Q) \ge 0$ always (Gibbs' inequality), with equality only when $P = Q$. Individual terms inside the sum can be negative where $P(x) < Q(x)$, but the total sum is never below $0$.
- **Not a true distance metric:** $D_{\mathrm{KL}}(P \parallel Q)$ is **not equal** to $D_{\mathrm{KL}}(Q \parallel P)$ in general, because the weights outside the log switch from $P$ to $Q$.
- **Link to MLE:** Expanding the forward KL gives

$$D_{\mathrm{KL}}(P_D \parallel p_\theta) = \mathbb{E}_{x \sim P_D}[\log P_D(x)] - \mathbb{E}_{x \sim P_D}[\log p_\theta(x)]$$

The first term does not depend on $\theta$. Minimising $D_{\mathrm{KL}}(P_D \parallel p_\theta)$ is therefore identical to minimising negative log-likelihood, which is identical to maximising likelihood (MLE). One older exam prompt wrote $\mathrm{dist}(p_\theta, P_D)$ and still treated minimising KL as MLE; the official key uses the forward KL convention $D_{\mathrm{KL}}(P_D \parallel p_\theta)$. Reverse KL $D_{\mathrm{KL}}(p_\theta \parallel P_D)$ weights by $p_\theta$ instead. Minimising MSE equals MLE only under a fixed-variance Gaussian model, not in general.

**Worked example (Bernoulli KL and asymmetry).** Let $P = \text{Bernoulli}(0.7)$ and $Q = \text{Bernoulli}(0.25)$. For two outcomes ($1$ and $0$):

$$\frac{0.7}{0.25} = 2.8, \quad \ln(2.8) \approx 1.0296, \qquad \frac{0.3}{0.75} = 0.4, \quad \ln(0.4) \approx -0.9163$$

$$D_{\mathrm{KL}}(P \parallel Q) = 0.7(1.0296) + 0.3(-0.9163) = 0.7207 - 0.2749 = 0.4458\text{ nats}$$

Swapping $P$ and $Q$ flips the log signs and switches the outer weights:

$$D_{\mathrm{KL}}(Q \parallel P) = 0.25(-1.0296) + 0.75(0.9163) = -0.2574 + 0.6872 = 0.4298\text{ nats}$$

Both values are positive, and $0.4458 \ne 0.4298$, proving asymmetry. (When $q = 1 - p$, the two directions happen to match numerically, though KL is still not symmetric in general.)

## From autoencoders to VAEs

A plain **autoencoder** compresses an input image $x$ into a small vector $z$ (encoder) and rebuilds it as $\hat{x}$ (decoder), minimising reconstruction error between $x$ and $\hat{x}$. A **denoising autoencoder** adds noise to the input $x$ first and compares the reconstructed output against the **clean, noise-free** ground truth $x$.

Plain autoencoders are poor generators. Their latent space can have dead gaps between clusters of training codes, so picking a random vector $z$ often decodes to nonsense.

A **variational autoencoder (VAE)** fixes this by forcing every encoded distribution to stay near a smooth prior $p(z) = \mathcal{N}(0, I)$. For a neural network decoder $p(x \mid z)$, the true data likelihood $p(x) = \int p(x \mid z)p(z)\,dz$ and the true posterior $p(z \mid x)$ are both intractable integrals. **Variational inference** solves the intractability of $p(x)$ by introducing a tractable encoder distribution $q_\phi(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ to approximate $p(z \mid x)$, then maximising the **Evidence Lower Bound (ELBO)**:

$$\text{ELBO}(x) = \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)] - D_{\mathrm{KL}}\!\left(q_\phi(z \mid x) \parallel p(z)\right)$$

- The first term is the **reconstruction likelihood**: draw $z$ from the encoder and ask the decoder to give high probability to the original $x$.
- The second term is the **KL regulariser**: pull the encoder's Gaussian close to $\mathcal{N}(0, I)$ so the latent space has no dead gaps and you can sample $z \sim \mathcal{N}(0, I)$ at test time.
- Maximising ELBO increases a guaranteed lower bound on $\log p(x)$. Notice there is no discriminator.

Standard VAEs produce **blurrier images** than GANs because a factorised Gaussian decoder likelihood (equivalent to pixel-wise MSE) assumes pixels are conditionally independent given $z$. When several sharp reconstructions fit the same $z$, MSE outputs their average, which blurs fine edges.

<figure><svg viewBox="0 0 700 225" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="VAE encoder, reparameterisation trick, and decoder data flow"><defs><marker id="vae-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="#8b99a9"/></marker><marker id="vae-arrg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="#5cd6b8"/></marker><marker id="vae-arry" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="#f2c57c"/></marker></defs><rect x="14" y="66" width="52" height="48" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="40" y="96" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">x</text><rect x="92" y="52" width="112" height="76" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="148" y="85" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Encoder</text><text x="148" y="108" text-anchor="middle" fill="#b4c0cd" font-size="15">q(z | x)</text><rect x="234" y="40" width="52" height="38" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="260" y="65" text-anchor="middle" fill="#5cd6b8" font-size="16" font-weight="600">μ</text><rect x="234" y="102" width="52" height="38" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="260" y="127" text-anchor="middle" fill="#5cd6b8" font-size="16" font-weight="600">σ</text><text x="260" y="24" text-anchor="middle" fill="#f2c57c" font-size="15">KL to N(0, I)</text><rect x="318" y="62" width="144" height="56" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/><text x="390" y="96" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">z = μ + σ ⊙ ε</text><rect x="322" y="158" width="136" height="44" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="390" y="185" text-anchor="middle" fill="#f2c57c" font-size="15">ε ~ N(0, I)</text><text x="474" y="185" text-anchor="start" fill="#b4c0cd" font-size="15">external noise</text><rect x="492" y="52" width="110" height="76" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="547" y="85" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Decoder</text><text x="547" y="108" text-anchor="middle" fill="#b4c0cd" font-size="15">p(x | z)</text><rect x="630" y="66" width="54" height="48" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="657" y="96" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">x̂</text><text x="602" y="24" text-anchor="middle" fill="#b4c0cd" font-size="15">recon loss vs x</text><line x1="66" y1="90" x2="88" y2="90" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#vae-arr)"/><line x1="204" y1="74" x2="230" y2="60" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#vae-arr)"/><line x1="204" y1="106" x2="230" y2="120" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#vae-arr)"/><line x1="286" y1="59" x2="314" y2="78" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#vae-arrg)"/><line x1="286" y1="121" x2="314" y2="102" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#vae-arrg)"/><line x1="390" y1="158" x2="390" y2="122" stroke="#f2c57c" stroke-width="1.8" stroke-dasharray="5,4" marker-end="url(#vae-arry)"/><line x1="462" y1="90" x2="488" y2="90" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#vae-arrg)"/><line x1="602" y1="90" x2="626" y2="90" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#vae-arr)"/></svg><figcaption>Figure 1. VAE training flow. Moving randomness into the external variable $\epsilon$ keeps the path from encoder outputs $\mu$ and $\sigma$ to $z$ deterministic and differentiable.</figcaption></figure>

## The reparameterisation trick

This is the highest-mark calculation family in the recent papers. You cannot backpropagate through a node that directly draws $z \sim \mathcal{N}(\mu, \sigma^2)$, because random sampling has no derivative with respect to $\mu$ or $\sigma$. Score-function gradient estimators exist, but they suffer from high variance.

The **reparameterisation trick** moves the randomness outside the parameter path. Draw independent noise $\epsilon \sim \mathcal{N}(0, I)$, then compute $z$ deterministically:

$$z = \mu + \sigma \odot \epsilon \qquad \Longrightarrow \qquad z_i = \mu_i + \sigma_i \epsilon_i$$

Here $\mu$ is the encoder's mean vector, $\sigma$ is the encoder's **standard deviation** vector (not variance $\sigma^2$), $\epsilon$ is standard normal noise, and $\odot$ means elementwise multiplication. The random draw now sits in $\epsilon$, so gradients flow smoothly backward into both $\mu$ and $\sigma$ even with a single sample per image.

- It works for continuous **location-scale** families (Gaussian, Laplace, Logistic) where a standard distribution has location $0$ and unit scale.
- It does **not** apply directly to **discrete** distributions, because step-like samples have zero or undefined derivatives. (Discrete latents need relaxations such as Gumbel-Softmax or tricks such as VQ-VAE.)

:::key Check what the encoder outputs
If the prompt gives $\sigma$, multiply $\sigma_i \epsilon_i$ directly. Do not take a square root. Multiply before adding $\mu_i$, and line up matching indices $i$.
:::

**Worked example.** Suppose the encoder outputs $\mu = [0.6, -0.2, 0.3]$, $\sigma = [0.4, 0.5, 0.2]$, and the noise draw is $\epsilon = [0.5, -1.0, 0.8]$.

- $z_1 = 0.6 + (0.4)(0.5) = 0.6 + 0.20 = 0.80$
- $z_2 = -0.2 + (0.5)(-1.0) = -0.2 - 0.50 = -0.70$
- $z_3 = 0.3 + (0.2)(0.8) = 0.3 + 0.16 = 0.46$

So $z = [0.80, -0.70, 0.46]$. Notice that the vector length stays $3$.

{{pyq:6406531431374}}

{{pyq:640653821620}}

## The KL term to $\mathcal{N}(0, I)$ by hand

When $q(z \mid x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ and the prior is $p(z) = \mathcal{N}(0, I)$, the KL integral has a closed form. Each latent coordinate $i$ adds one independent term, using the natural logarithm $\log = \ln$:

$$D_{\mathrm{KL}}\!\left(q(z \mid x) \parallel \mathcal{N}(0, I)\right) = \frac{1}{2} \sum_{i=1}^{d} \left(\mu_i^2 + \sigma_i^2 - \log \sigma_i^2 - 1\right)$$

Here $\mu_i$ is the mean, $\sigma_i$ is the standard deviation, and $\sigma_i^2$ is the variance of coordinate $i$. Check the zero case: when $\mu_i = 0$ and $\sigma_i = 1$, $\sigma_i^2 = 1$ and $\log(1) = 0$, so the term is $0 + 1 - 0 - 1 = 0$.

Neural networks often output **log variance** $v_i = \log \sigma_i^2$ instead of $\sigma_i$, because $v_i$ can be any real number without needing positivity constraints. Then $\sigma_i^2 = e^{v_i}$, and the same formula reads:

$$D_{\mathrm{KL}} = \frac{1}{2} \sum_{i=1}^{d} \left(\mu_i^2 + e^{v_i} - v_i - 1\right)$$

**Worked example A (given $\mu$ and $\sigma$).** Let $\mu = [0.8, -0.4]$ and $\sigma = [1.5, 0.2]$. Use $\ln(2.25) = 0.8109$ and $\ln(0.04) = -3.2189$.

1. Coordinate $i = 1$: $\mu_1^2 = 0.64$, $\sigma_1^2 = 1.5^2 = 2.25$, $\ln(2.25) = 0.8109$.
   Term $1 = 0.64 + 2.25 - 0.8109 - 1 = 1.0791$.
2. Coordinate $i = 2$: $\mu_2^2 = (-0.4)^2 = 0.16$, $\sigma_2^2 = 0.2^2 = 0.04$, $\ln(0.04) = -3.2189$.
   Term $2 = 0.16 + 0.04 - (-3.2189) - 1 = 0.16 + 0.04 + 3.2189 - 1 = 2.4189$.
3. Sum and halve: $D_{\mathrm{KL}} = \frac{1}{2}(1.0791 + 2.4189) = \frac{3.4980}{2} = 1.7490 \approx 1.749$ (with unrounded intermediate values, the sum is $3.4979$, giving the same $1.749$).

Notice how subtracting a negative log becomes addition, keeping term $2$ positive.

**Worked example B (given $\mu$ and log variance $v = \log \sigma^2$).** For a single coordinate with $\mu_1 = 0.6$ and $v_1 = -0.8$:

1. $\mu_1^2 = 0.36$, and $\sigma_1^2 = e^{-0.8} \approx 0.4493$.
2. Term $1 = 0.36 + 0.4493 - (-0.8) - 1 = 0.36 + 0.4493 + 0.8 - 1 = 0.6093$.
3. Multiply by $\frac{1}{2}$: $D_{\mathrm{KL}} = \frac{0.6093}{2} \approx 0.3047 \approx 0.305$.

{{pyq:640653821618}}

{{widget:vae}}

## VQ-VAE and the codebook

A **Vector Quantized Variational Autoencoder (VQ-VAE)** replaces the continuous Gaussian latent space with a **discrete** lookup table called a **codebook**: $K$ learnable embedding vectors $\{e_1, e_2, \dots, e_K\}$.

1. The encoder maps input $x$ to a continuous latent vector $z_e(x)$.
2. **Quantisation** snaps $z_e(x)$ to its closest codebook entry using Euclidean distance:
   $$k^* = \arg\min_k \lVert z_e(x) - e_k \rVert_2, \qquad z_q(x) = e_{k^*}$$
3. Only the quantised vector $z_q(x)$ goes to the decoder to reconstruct $x$.
4. Because $\arg\min$ has zero gradient, training copies the decoder gradient straight back to the encoder (straight-through estimator), adds a **codebook loss** that pulls the chosen $e_{k^*}$ toward $z_e(x)$, and adds a **commitment loss** that keeps $z_e(x)$ close to $e_{k^*}$.

The codebook is strictly the finite dictionary between encoder and decoder. It does not decode images and does not replace the encoder.

**Worked example.** Suppose $z_e(x) = [1.2, 0.4]$ and the codebook has three vectors: $e_1 = [0.0, 0.0]$, $e_2 = [1.0, 0.5]$, $e_3 = [2.0, -0.5]$.

- $\lVert z_e - e_1 \rVert_2 = \sqrt{1.2^2 + 0.4^2} = \sqrt{1.44 + 0.16} = \sqrt{1.60} \approx 1.2649$
- $\lVert z_e - e_2 \rVert_2 = \sqrt{0.2^2 + (-0.1)^2} = \sqrt{0.04 + 0.01} = \sqrt{0.05} \approx 0.2236$
- $\lVert z_e - e_3 \rVert_2 = \sqrt{(-0.8)^2 + 0.9^2} = \sqrt{0.64 + 0.81} = \sqrt{1.45} \approx 1.2042$

The nearest entry is $e_2$, so $k^* = 2$ and $z_q(x) = [1.0, 0.5]$.

{{pyq:6406531431347}}

## The GAN game and the named variants

A **Generative Adversarial Network (GAN)** pits a **generator** $G$ (turns random noise $z$ into fake images $G(z)$) against a **discriminator** $D$ (outputs the probability in $[0, 1]$ that its input is real). It is an **implicit density model**: it learns to draw samples without ever writing down $p_\theta(x)$.

The minimax objective is:

$$\min_G \max_D \; \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

- **Alternating updates:** You do **not** update $G$ and $D$ together on the same step. You freeze $G$ and update $D$ to push $D(x) \to 1$ and $D(G(z)) \to 0$. Then you freeze $D$ and update $G$ to push $D(G(z)) \to 1$.
- **Optimal discriminator** for a fixed generator $G$ with density $p_g$:
  $$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$
- **Early in training:** $p_g$ barely overlaps $p_{\text{data}}$, so on fake samples $D(G(z)) \approx 0$. That makes $\log(1 - D(G(z)))$ flat, causing **vanishing gradients** for $G$ (in practice $G$ maximises $\log D(G(z))$ instead).
- **At equilibrium:** When $p_g(x) = p_{\text{data}}(x)$ wherever real data has density, the optimal discriminator can only flip a fair coin: $D^*(x) = D(G(z)) = \frac{1}{2} = 0.5$, **not** $1$.
- **Mode collapse:** A common failure where $G$ ignores most of the data variety and outputs only a few nearly identical realistic images that still fool $D$.

**Worked example ($D^*$ across training).** At a real data region where $p_{\text{data}}(x) = 0.6$:

- Early ($p_g = 0.02$): $D^*(x) = \dfrac{0.6}{0.6 + 0.02} = 0.9677$ (real spotted).
- Mid ($p_g = 0.30$): $D^*(x) = \dfrac{0.6}{0.6 + 0.30} = 0.6667$.
- Equilibrium ($p_g = 0.60$): $D^*(x) = \dfrac{0.6}{0.6 + 0.60} = 0.5000$.
- On a fake-only region ($p_{\text{data}} = 0.02, p_g = 0.60$): $D^*(x) = \dfrac{0.02}{0.62} = 0.0323$.

<figure><svg viewBox="0 0 700 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="GAN two-player game between generator and discriminator"><defs><marker id="gan-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="#8b99a9"/></marker><marker id="gan-arrg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="#5cd6b8"/></marker><marker id="gan-arry" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="#f2c57c"/></marker></defs><rect x="14" y="34" width="102" height="46" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="65" y="62" text-anchor="middle" fill="#f2c57c" font-size="15">z ~ N(0, I)</text><rect x="144" y="24" width="134" height="66" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.8"/><text x="211" y="52" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Generator G</text><text x="211" y="74" text-anchor="middle" fill="#b4c0cd" font-size="15">D(G(z)) → 1</text><rect x="306" y="34" width="90" height="46" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="351" y="62" text-anchor="middle" fill="#e9eef4" font-size="15">fake G(z)</text><text x="211" y="152" text-anchor="middle" fill="#b4c0cd" font-size="15">training dataset</text><rect x="306" y="124" width="90" height="46" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="351" y="152" text-anchor="middle" fill="#e9eef4" font-size="15">real x</text><rect x="424" y="66" width="146" height="72" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/><text x="497" y="96" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Discriminator D</text><text x="497" y="120" text-anchor="middle" fill="#b4c0cd" font-size="15">outputs P(real)</text><rect x="598" y="72" width="88" height="60" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="642" y="97" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">[0, 1]</text><text x="642" y="119" text-anchor="middle" fill="#5cd6b8" font-size="15">0.5 at eq.</text><text x="350" y="203" text-anchor="middle" fill="#b4c0cd" font-size="15">Alternate steps: update D (G frozen), then update G (D frozen).</text><line x1="116" y1="57" x2="140" y2="57" stroke="#f2c57c" stroke-width="1.8" marker-end="url(#gan-arry)"/><line x1="278" y1="57" x2="302" y2="57" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#gan-arrg)"/><line x1="278" y1="147" x2="302" y2="147" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#gan-arr)"/><line x1="396" y1="57" x2="420" y2="86" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#gan-arr)"/><line x1="396" y1="147" x2="420" y2="118" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#gan-arr)"/><line x1="570" y1="102" x2="594" y2="102" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#gan-arr)"/></svg><figcaption>Figure 2. Alternating GAN training. At global equilibrium, generated and real distributions match and the optimal discriminator outputs 0.5 everywhere.</figcaption></figure>

### Named GAN variants and evaluation in the papers

- **Progressive GAN (ProGAN):** Starts both $G$ and $D$ at low resolution ($4 \times 4$) and gradually adds layers to double resolution ($8 \times 8, 16 \times 16, \dots, 1024 \times 1024$), smoothly fading new layers in while keeping earlier layers trainable. This learns coarse global structure before fine detail and stabilises high-resolution training.
- **Minibatch Standard Deviation (ProGAN):** A **parameter-free** layer added near the end of $D$. It computes feature standard deviation across the minibatch, averages to one scalar, and appends it as an extra channel. If $G$ suffers mode collapse and produces low diversity, $D$ spots the drop and penalises it.
- **StyleGAN:** Uses an 8-layer fully connected **mapping network** that turns $z \in \mathbb{R}^{512}$ into an intermediate style vector $w \in \mathbb{R}^{512}$. It changes the **distribution** (to disentangle factors of variation), **not** the vector dimension.
- **Conditional GAN (cGAN):** Feeds a label $y$ into $G$ (and $D$) to model $p(x \mid y)$. A vanilla GAN models only $p(x)$.
- **Fréchet Inception Distance (FID):** Evaluates generated images by comparing the mean and covariance of Inception-v3 features between real and fake sets. Two known limitations: it may miss domain features (only ImageNet features and two Gaussian moments), and it is slow and needs a **large** sample size (not a small one) to estimate $2048 \times 2048$ covariance accurately.

{{pyq:6406531431357}}

{{pyq:640653821617}}

## Do not lose marks here

- **Wrong:** $D(G(z)) \approx 1$ at GAN equilibrium. **Right:** $D(G(z)) = 0.5$ at equilibrium (and $\approx 0$ early in training).
- **Wrong:** GANs perform explicit maximum likelihood estimation or require an encoder. **Right:** GANs are implicit density models trained with an adversarial game and need no encoder.
- **Wrong:** StyleGAN's mapping network changes the dimension of $z$. **Right:** It keeps the dimension at $512$ and transforms the distribution instead. (The May 2025 morning key marked this statement false alongside D; actually only D is false.)
- **Wrong:** $G$ and $D$ are updated simultaneously in the same step. **Right:** They are updated sequentially, alternating with the other frozen.
- **Wrong:** Taking $\sqrt{\sigma_i}$ in $z = \mu + \sigma \odot \epsilon$, or taking a dot product. **Right:** $\sigma_i$ is already standard deviation, and $\odot$ is elementwise.
- **Wrong:** Using $\sigma_i$ instead of $\sigma_i^2$ in the VAE KL formula, or dropping the minus sign in $-\log \sigma_i^2$. **Right:** Use variance $\sigma_i^2$, and subtracting a negative log becomes addition.
- **Wrong:** Reparameterisation works directly on discrete distributions. **Right:** It requires continuous, differentiable location-scale maps.
- **Wrong:** KL divergence is symmetric, or can be negative. **Right:** $D_{\mathrm{KL}}(P \parallel Q) \ne D_{\mathrm{KL}}(Q \parallel P)$ in general, and $D_{\mathrm{KL}} \ge 0$ always.
- **Wrong:** Classifier-free guidance needs an external classifier at sampling time. **Right:** That is classifier guidance; classifier-free guidance uses no external classifier.
- **Wrong:** FID needs a small sample size. **Right:** FID needs a large sample size to avoid biased covariance estimates.

## Two-minute recap

- Discriminative models learn $P(y \mid x)$; unconditional generative models learn $P(x)$; conditional generative models learn $P(x \mid y)$. Naive Bayes, LDA, and QDA are generative.
- Minimising forward KL $D_{\mathrm{KL}}(P_D \parallel p_\theta)$ equals minimising negative log-likelihood (MLE); KL is always $\ge 0$ and asymmetric in general.
- VAEs solve intractable $p(x)$ via variational inference, maximising ELBO (reconstruction minus KL to $\mathcal{N}(0, I)$), which tends to produce blurrier images than GANs.
- Reparameterisation writes $z_i = \mu_i + \sigma_i \epsilon_i$ with $\epsilon \sim \mathcal{N}(0, I)$ so gradients pass through continuous sampling.
- Closed-form Gaussian KL is $\frac{1}{2}\sum_i(\mu_i^2 + \sigma_i^2 - \log \sigma_i^2 - 1)$, or with log variance $v_i = \log \sigma_i^2$: $\frac{1}{2}\sum_i(\mu_i^2 + e^{v_i} - v_i - 1)$.
- VQ-VAE snaps each continuous encoder output to its nearest vector in a finite learnable codebook, quantising the latent space.
- GANs alternate updates of $D$ and $G$; optimal discriminator is $D^*(x) = p_{\text{data}}(x)/(p_{\text{data}}(x)+p_g(x))$, giving $0.5$ at equilibrium.
- ProGAN grows resolution coarse-to-fine and adds parameter-free Minibatch Standard Deviation against mode collapse; StyleGAN's mapping network keeps dimension $512$.

## Key terms

- **Discriminative model**: A model that learns the class posterior $P(y \mid x)$ or a direct decision boundary without modelling data density.
- **Generative model**: A model that learns the data distribution $P(x)$ (or $P(x \mid y)$) so it can sample new data and detect outliers.
- **KL divergence**: A non-negative, asymmetric measure of how one probability distribution diverges from another, equal to $0$ only when they match.
- **Maximum likelihood estimation**: Choosing model parameters that maximise the probability of the observed data, equivalent to minimising forward KL divergence.
- **Evidence Lower Bound**: The VAE training objective combining expected reconstruction log-likelihood minus the KL divergence from the approximate posterior to the prior.
- **Variational inference**: Approximating an intractable true posterior $p(z \mid x)$ with a tractable encoder family $q_\phi(z \mid x)$ to make learning possible.
- **Reparameterisation trick**: Rewriting a random sample as $z = \mu + \sigma \odot \epsilon$ with external noise $\epsilon \sim \mathcal{N}(0, I)$ so gradients flow through $\mu$ and $\sigma$.
- **Log variance**: The quantity $v = \log \sigma^2$ predicted by some VAE encoders so variance $\sigma^2 = e^v$ stays positive without constraints.
- **Denoising autoencoder**: An autoencoder given corrupted input and trained to reconstruct the original noise-free target.
- **VQ-VAE codebook**: A finite lookup table of learnable embedding vectors that quantises each continuous encoder output to its nearest neighbour.
- **Implicit density model**: A generative model such as a GAN that learns to produce samples without defining an explicit probability density formula.
- **Mode collapse**: A GAN failure where the generator produces only a small set of similar outputs instead of covering the full data diversity.
- **Progressive growing**: Training a GAN from low resolution upward by gradually adding and fading in layers so coarse structure forms before fine detail.
- **Minibatch standard deviation**: A parameter-free ProGAN discriminator layer that passes batch feature spread to penalise low sample diversity.
- **StyleGAN mapping network**: An 8-layer fully connected network that transforms latent noise $z$ into a disentangled style vector $w$ of the same dimension.
- **Mutual Information Gap**: A metric that evaluates disentanglement by comparing the top two mutual information scores between each factor and the latent coordinates.
- **Fréchet Inception Distance**: A sample-quality metric comparing mean and covariance of Inception-v3 features between real and generated image sets.
