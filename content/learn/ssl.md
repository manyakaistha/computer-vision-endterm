Self-supervised and contrastive learning teach representations without hand-labeled classes by pulling matching pairs closer and pushing non-matching pairs apart. Vision-language models like CLIP and BLIP apply this idea across images and captions for zero-shot classification, retrieval, matching, and captioning. The exam asks you to compute InfoNCE, CLIPScore, triplet loss, and FGSM by hand, compare self-supervised methods, and label BLIP.

:::pre You need
- Dot products, matrix multiplication, $\exp$, $\ln$, and softmax from [the maths page](learn-foundations.html).
- Self-attention, causal masking, and cross-attention from [the attention lesson](learn-attention.html).
- $L_2$ norm: $\lVert v \rVert_2 = \sqrt{v_1^2 + \dots + v_d^2}$; a unit vector has $\lVert v \rVert_2 = 1$.
- Natural log: $\ln(\exp(x)) = x$. In formulas containing $\exp$, $\log$ means $\ln$, not $\log_{10}$.
:::

## What gets asked

Counts cover the 5 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Total marks | Per part |
| :--- | :--- | :--- | :--- |
| BLIP architecture (`blip-architecture`) | 2 of 5 | 12 | 0.5 to 1 |
| InfoNCE and contrastive (`contrastive-and-infonce`) | 2 of 5 | 7 | 3 to 4 |
| CLIP and V&L tasks (`clip-and-vlm-tasks`) | 3 of 5 | 7 | 1 to 2 |

Two older families appeared only in 2024: Siamese, triplet loss, and few-shot (1 paper, 4 marks, plus 4 quiz questions), and adversarial attacks (2 papers, 4 marks). Both get brief sections at the end.

## Learning without labels: positives, negatives, and views

Imagine tearing a photo into two crops: one shows a dog's face, the other its paws. Without any human label, you know both crops come from one image, while a street crop comes from another. Self-supervised learning (SSL) turns such free signals into pretext tasks: rotation prediction, masked patch inpainting, video frame-order checks, or matching simultaneous camera views.

A method is **not** self-supervised if it uses human class labels. A class-conditional Variational Autoencoder (CVAE) takes ground-truth class labels during training, so it is not SSL.

In contrastive SSL, an encoder $f_\theta$ maps each image to an embedding vector:

- **Positive pair**: two augmented views of the same unlabeled image (crop, flip, color jitter).
- **Negative pair**: views from two different images.

Training pulls positive pairs close and pushes negatives apart. Positive pairs never come from two unrelated images sharing a predicted class.

### Cosine similarity and dot product

Cosine similarity measures directional agreement from $-1$ (opposite) to $+1$ (identical):

$$\cos(u, v) = \frac{u \cdot v}{\lVert u \rVert_2 \,\lVert v \rVert_2}$$

When both vectors have unit length ($\lVert u \rVert_2 = \lVert v \rVert_2 = 1$), $\cos(u, v) = u \cdot v$. Check with $u = [3, 4]$ and $v = [4, 3]$: dot product is $3(4) + 4(3) = 24$, both norms are $\sqrt{9 + 16} = 5$, and $\cos(u, v) = 24 / (5 \times 5) = 0.96$.

{{pyq:640653904335}}

## InfoNCE loss and temperature worked by hand

Given one positive similarity $s^+$ and $K$ negative similarities $s_1^-, \dots, s_K^-$, InfoNCE applies softmax and takes the negative natural log of the positive probability:

$$\mathcal{L}_{\text{InfoNCE}} = -\ln \left( \frac{\exp(s^+ / \tau)}{\exp(s^+ / \tau) + \sum_{j=1}^{K} \exp(s_j^- / \tau)} \right)$$

- $s^+$ and $s_j^-$: similarity scores for the positive pair and $j$-th negative pair.
- $K$: number of negatives.
- $\tau > 0$: temperature dividing every score before $\exp$ (defaults to $\tau = 1$ when omitted).
- $\ln$: natural logarithm (base $e$).

InfoNCE is cross-entropy where the positive pair is the correct class among $1 + K$ candidates.

### Worked example with temperature

Let $s^+ = 1.2$, $s_1^- = 0.6$, $s_2^- = 0.0$, and $\tau = 0.5$.

1. Divide by $\tau = 0.5$: logits are $2.4$, $1.2$, and $0.0$.
2. Exponentiate: $\exp(2.4) \approx 11.0232$, $\exp(1.2) \approx 3.3201$, $\exp(0.0) = 1.0000$.
3. Sum: $11.0232 + 3.3201 + 1.0000 = 15.3433$.
4. Positive probability: $p^+ = 11.0232 / 15.3433 \approx 0.7184$.
5. Loss: $-\ln(0.7184) \approx 0.3307$.

Mistakenly using $-\log_{10}(0.7184)$ gives $0.1436$ (wrong). Rounding exponentials to two decimals first ($11.02, 3.32, 1.00$; sum $15.34$) still gives $0.3308$.

### Effect of temperature

Take $s^+ = 0.8$ and a hard negative (a close rival) $s^- = 0.6$, raw gap $0.2$:

- At $\tau = 1.0$: logit gap is $0.2 / 1.0 = 0.2$, giving $p^+ \approx 0.5498$, $p^- \approx 0.4502$, loss $\approx 0.5981$.
- At $\tau = 0.2$: logit gap is $0.2 / 0.2 = 1.0$, giving $p^+ \approx 0.7311$, $p^- \approx 0.2689$, loss $\approx 0.3133$.

:::key Temperature rule
Decreasing $\tau$ **sharpens** the softmax and concentrates gradients on **hard negatives** (close rivals). Increasing $\tau$ flattens the distribution toward uniform.
:::

{{widget:infonce}}

{{pyq:6406532136835}}

## SimCLR, MoCo, and BYOL-style methods

Exams test which family each method belongs to and how it prevents collapse:

| Method | Type | Positive pair | Negatives / collapse prevention |
| :--- | :--- | :--- | :--- |
| **SimCLR** | Contrastive SSL | Two augmented views of one image | Other views in the same batch (needs large batches) |
| **MoCo** | Contrastive SSL | Query and key views of one image | Queue of past keys from a momentum encoder (decoupled from batch size) |
| **BYOL** | Non-contrastive SSL | Two augmented views of one image | No negatives; momentum target, asymmetric predictor, stop-gradient (no backprop into target) |

All three pair two views of the same unlabeled image. SimCLR and MoCo are contrastive (InfoNCE with negatives); BYOL drops negatives and avoids collapse via an asymmetric predictor and stopped target gradients.

## CLIP: training matrix, zero-shot use, and CLIPScore

CLIP (Contrastive Language-Image Pre-training) aligns an image encoder and a text encoder in one shared space using web image-caption pairs. For a batch of $N$ matched pairs, it L2-normalizes embeddings $I_1, \dots, I_N$ and $T_1, \dots, T_N$, then forms an $N \times N$ scaled cosine similarity matrix.

<figure><svg viewBox="0 0 700 300" role="img" aria-label="CLIP N by N image-text similarity matrix">
<text x="330" y="30" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="middle">Text embeddings (T₁, T₂, T₃)</text>
<text x="38" y="168" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="middle" transform="rotate(-90 38 168)">Image embeddings</text>
<text x="200" y="66" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="middle">T₁</text>
<text x="330" y="66" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="middle">T₂</text>
<text x="460" y="66" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="middle">T₃</text>
<text x="108" y="114" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="end">I₁</text>
<text x="108" y="174" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="end">I₂</text>
<text x="108" y="234" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600" text-anchor="end">I₃</text>
<rect x="138" y="82" width="124" height="52" rx="6" fill="#173832" stroke="#5cd6b8" stroke-width="2"/>
<text x="200" y="114" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" text-anchor="middle">I₁ · T₁ (+)</text>
<rect x="268" y="82" width="124" height="52" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="330" y="114" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">I₁ · T₂ (-)</text>
<rect x="398" y="82" width="124" height="52" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="460" y="114" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">I₁ · T₃ (-)</text>
<rect x="138" y="142" width="124" height="52" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="200" y="174" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">I₂ · T₁ (-)</text>
<rect x="268" y="142" width="124" height="52" rx="6" fill="#173832" stroke="#5cd6b8" stroke-width="2"/>
<text x="330" y="174" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" text-anchor="middle">I₂ · T₂ (+)</text>
<rect x="398" y="142" width="124" height="52" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="460" y="174" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">I₂ · T₃ (-)</text>
<rect x="138" y="202" width="124" height="52" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="200" y="234" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">I₃ · T₁ (-)</text>
<rect x="268" y="202" width="124" height="52" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="330" y="234" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">I₃ · T₂ (-)</text>
<rect x="398" y="202" width="124" height="52" rx="6" fill="#173832" stroke="#5cd6b8" stroke-width="2"/>
<text x="460" y="234" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" text-anchor="middle">I₃ · T₃ (+)</text>
<line x1="534" y1="108" x2="562" y2="108" stroke="#f2c57c" stroke-width="2"/>
<line x1="534" y1="168" x2="562" y2="168" stroke="#f2c57c" stroke-width="2"/>
<line x1="534" y1="228" x2="562" y2="228" stroke="#f2c57c" stroke-width="2"/>
<text x="572" y="158" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">Row softmax</text>
<text x="572" y="179" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">image-to-text</text>
<text x="572" y="199" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">loss (divide by τ)</text>
<text x="330" y="283" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Column softmax: text-to-image loss (average with row loss)</text>
</svg><figcaption>Figure 1. CLIP training matrix for $N = 3$ image-text pairs. Diagonal entries (+) are matched positives; off-diagonal entries (-) are negatives. CLIP averages row-wise and column-wise cross-entropy (symmetric InfoNCE).</figcaption></figure>

CLIP averages row-wise (image-to-text) and column-wise (text-to-image) cross-entropy (symmetric InfoNCE) over this matrix, maximizing cosine similarity along the $N$ diagonal positives and minimizing the $N^2 - N$ negatives. It needs neither fixed class labels nor rotation/inpainting pretext tasks.

For **zero-shot classification**, embed prompts like `"a photo of a {class}"` for each unseen class, encode the image, and pick the highest cosine similarity. No target-task fine-tuning is needed. Other vision-language (V&L) tasks include text-to-image retrieval, grounded object detection from image and text, and visual question answering (VQA).

### CLIPScore worked by hand

Hessel et al. (2021) define reference-free CLIPScore with $w = 2.5$:

$$\text{CLIPScore}(I, T) = w \cdot \max\bigl(\cos(I, T),\, 0\bigr)$$

- **Positive match**: unit vectors $I_1 = [0.6, 0.8, 0.0]$ and $T_1 = [0.8, 0.6, 0.0]$ give dot product $0.48 + 0.48 = 0.96$, so $\text{CLIPScore} = 2.5 \times 0.96 = 2.40$.
- **Negative match**: unit vectors $I_2 = [0.6, -0.8, 0.0]$ and $T_2 = [-0.8, 0.6, 0.0]$ give dot product $-0.96$; clamping at $0$ gives `0` (`0%`).

:::note Exam convention for CLIPScore
DA5006 MCQs call printed vectors "normalized" and list percentages such as `69%` or `0%`, omitting $w = 2.5$. Their keys compute $\max(I \cdot T, 0) \times 100\%$ directly from the raw dot product even when norms are not `1`. If vector lengths differ, pad the shorter vector with `0`; negative similarity always clamps to `0%`.
:::

{{pyq:6406531862819}}

{{pyq:6406531422553}}

## BLIP architecture: four stacks, three prompts, three losses

BLIP (Bootstrapping Language-Image Pre-training) uses a Multimodal Mixture of Encoder-Decoder (MED) with four Transformer stacks (a ViT Vision Transformer image encoder and three BERT-based bidirectional/causal text stacks) sharing most text weights. May 2025 papers ask you to match names to labels `1` through `11`.

<figure><svg viewBox="0 0 700 426" role="img" aria-label="BLIP four-stack architecture labeled 1 to 11 and LM">
<defs>
<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/>
</marker>
<marker id="arrY" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M 0 1 L 10 5 L 0 9 z" fill="#f2c57c"/>
</marker>
</defs>
<rect x="114" y="16" width="112" height="42" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/>
<text x="170" y="43" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" text-anchor="middle">10: ITC</text>
<rect x="374" y="16" width="116" height="42" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/>
<text x="432" y="43" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" text-anchor="middle">11: ITM</text>
<rect x="556" y="16" width="106" height="42" rx="8" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/>
<text x="609" y="43" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="700" text-anchor="middle">LM</text>
<line x1="86" y1="92" x2="144" y2="60" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="255" y1="92" x2="196" y2="60" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="432" y1="92" x2="432" y2="60" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="609" y1="92" x2="609" y2="60" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<text x="86" y="110" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Image Enc</text>
<text x="255" y="110" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Text Enc</text>
<text x="432" y="110" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Grounded Enc</text>
<text x="609" y="110" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Grounded Dec</text>
<line x1="86" y1="162" x2="86" y2="146" stroke="#f2c57c" stroke-width="2"/>
<line x1="86" y1="146" x2="522" y2="146" stroke="#f2c57c" stroke-width="2"/>
<text x="342" y="138" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">image features</text>
<line x1="342" y1="146" x2="342" y2="248" stroke="#f2c57c" stroke-width="2"/>
<line x1="342" y1="248" x2="365" y2="248" stroke="#f2c57c" stroke-width="2" marker-end="url(#arrY)"/>
<line x1="522" y1="146" x2="522" y2="248" stroke="#f2c57c" stroke-width="2"/>
<line x1="522" y1="248" x2="545" y2="248" stroke="#f2c57c" stroke-width="2" marker-end="url(#arrY)"/>
<rect x="16" y="162" width="140" height="176" rx="8" fill="#18202a" stroke="#425164" stroke-width="1.5"/>
<rect x="184" y="162" width="142" height="176" rx="8" fill="#18202a" stroke="#425164" stroke-width="1.5"/>
<rect x="358" y="162" width="148" height="176" rx="8" fill="#18202a" stroke="#425164" stroke-width="1.5"/>
<rect x="538" y="162" width="142" height="176" rx="8" fill="#18202a" stroke="#425164" stroke-width="1.5"/>
<rect x="26" y="174" width="120" height="38" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="86" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">Feed Forward</text>
<rect x="194" y="174" width="122" height="38" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="255" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">Feed Forward</text>
<rect x="368" y="174" width="128" height="38" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="432" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">Feed Forward</text>
<rect x="548" y="174" width="122" height="38" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="609" y="198" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">Feed Forward</text>
<rect x="194" y="228" width="122" height="40" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5" stroke-dasharray="5,4"/>
<text x="255" y="253" fill="#8b99a9" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">skipped</text>
<rect x="368" y="228" width="128" height="40" rx="6" fill="#2a241a" stroke="#f2c57c" stroke-width="2"/>
<text x="432" y="253" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">4: Cross-Att</text>
<rect x="548" y="228" width="122" height="40" rx="6" fill="#2a241a" stroke="#f2c57c" stroke-width="2"/>
<text x="609" y="253" fill="#f2c57c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">6: Cross-Att</text>
<rect x="26" y="284" width="120" height="42" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="2"/>
<text x="86" y="310" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">1: Self-Att</text>
<rect x="194" y="284" width="122" height="42" rx="6" fill="#1e2732" stroke="#8b99a9" stroke-width="2"/>
<text x="255" y="310" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">5: Bi Self-Att</text>
<rect x="368" y="284" width="128" height="42" rx="6" fill="#1e2732" stroke="#8b99a9" stroke-width="2"/>
<text x="432" y="310" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">7: Bi Self-Att</text>
<rect x="548" y="284" width="122" height="42" rx="6" fill="#173832" stroke="#5cd6b8" stroke-width="2"/>
<text x="609" y="310" fill="#5cd6b8" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">3: Causal SA</text>
<line x1="86" y1="284" x2="86" y2="214" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="255" y1="284" x2="255" y2="270" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="255" y1="228" x2="255" y2="214" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arr)"/>
<line x1="432" y1="284" x2="432" y2="270" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="432" y1="228" x2="432" y2="214" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arr)"/>
<line x1="609" y1="284" x2="609" y2="270" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="609" y1="228" x2="609" y2="214" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arr)"/>
<line x1="86" y1="364" x2="86" y2="340" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="255" y1="364" x2="255" y2="340" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="432" y1="364" x2="432" y2="340" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<line x1="609" y1="364" x2="609" y2="340" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/>
<rect x="20" y="366" width="132" height="42" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="86" y="392" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" text-anchor="middle">Image patches</text>
<rect x="188" y="366" width="134" height="42" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="255" y="392" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">8: &lt;CLS&gt;</text>
<rect x="364" y="366" width="136" height="42" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="432" y="392" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">2: &lt;Encode&gt;</text>
<rect x="542" y="366" width="134" height="42" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="609" y="392" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="700" text-anchor="middle">9: &lt;Decode&gt;</text>
</svg><figcaption>Figure 2. BLIP four-stack architecture using the May 2025 exam labels (1 to 11 and LM): ViT encoder, unimodal BERT encoder, image-grounded encoder, and causal image-grounded decoder.</figcaption></figure>

| Label | Stack | Part | Role |
| :--- | :--- | :--- | :--- |
| `1` | ViT Image Enc | Self-Attention | Mixes image patches |
| `8` | Text Enc (BERT) | `<CLS>` prompt | Selects text-only mode |
| `5` | Text Enc (BERT) | Bi Self-Attention | Bidirectional text; cross-attention skipped |
| `10` | Stacks 1 + 2 | ITC ($L_{\text{ITC}}$) | Contrastive loss on unimodal vectors |
| `2` | Grounded Enc | `<Encode>` prompt | Selects multimodal matching mode |
| `7` | Grounded Enc | Bi Self-Attention | Bidirectional text before fusion |
| `4` | Grounded Enc | Cross-Attention | Injects image features into encoder |
| `11` | Above stack 3 | ITM ($L_{\text{ITM}}$) | Binary match loss on fused features |
| `9` | Grounded Dec | `<Decode>` prompt | Selects caption-generation mode |
| `3` | Grounded Dec | Causal Self-Att | Masks future tokens for generation |
| `6` | Grounded Dec | Cross-Attention | Injects image features into decoder |
| `LM` | Above stack 4 | LM loss | Autoregressive next-word loss |

ITC (`10`) aligns separate unimodal vectors; ITM (`11`) classifies jointly fused features from cross-attention (`4`).

{{pyq:6406531422582}}

{{pyq:6406531422588}}

## Siamese networks, triplet loss, and few-shot learning

Appeared only in 2024 papers. A **Siamese network** feeds two (or three) inputs into identical copies of one encoder $f_\theta$ with **shared weights**, so $73{,}286$ parameters per branch means $73{,}286$ total trainable parameters (never multiply by 2 or 3). Its distinct challenge is learning a similarity metric with specialized losses and pair mining. **Face verification** is binary (same person); **face identification** is multi-class (which of $K$ people).

### Triplet loss worked by hand

Given anchor $a$, positive $p$, negative $n$, and positive margin $\alpha > 0$:

$$\mathcal{L}_{\text{triplet}} = \max\bigl(0,\; d(a, p) - d(a, n) + \alpha\bigr)$$

Using squared Euclidean distance $d(u, v) = \lVert u - v \rVert_2^2$, take $a = [1, 2, 0]$, $p = [3, 3, 2]$, $\alpha = 4$. First $\lVert a - p \rVert_2^2 = 4 + 1 + 4 = 9$.

- **Violated margin** ($n_1 = [2, 1, 2]$): $\lVert a - n_1 \rVert_2^2 = 1 + 1 + 4 = 6$. Loss $= \max(0, 9 - 6 + 4) = 7$.
- **Satisfied margin** ($n_2 = [5, 4, 2]$): $\lVert a - n_2 \rVert_2^2 = 16 + 4 + 4 = 24$. Loss $= \max(0, 9 - 24 + 4) = \max(0, -11) = 0$.

More broadly, ranking losses order relative distances between inputs, whereas standard classifier hinge loss scores one example and label via $\max(0, 1 - y\hat{y})$.

### Few-shot terminology

Few-shot learning trains on **base classes** with many labeled samples, then adapts to **unseen classes** with a small labeled **support set**. An **$N$-way $K$-shot** task has $N$ unseen classes and $K$ labeled examples each ($N \times K$ support images; e.g., 5-way 1-shot has 5 support images). Zero-shot has $K = 0$.

{{pyq:640653821619}}

## Adversarial attacks in brief (2024 only)

Not in the 2025 to 2026 window. Adversarial attacks add small perturbations to fool a classifier:

- **White-box** (uses weights and gradients): **FGSM**, **PGD**, **C&W**.
- **Black-box** (queries outputs or labels only; no model gradients, even when named "optimization"): **ZOO**, **Opt-Attack**.
- **Defense** (not an attack): **Random Input Transformation**.

FGSM adds a step of $\pm\epsilon$ (or $0$ if the gradient is $0$) using only the **sign** of the input gradient:

$$x^* = x + \epsilon\,\operatorname{sign}\bigl(\nabla_x L(x, y_{\text{true}})\bigr)$$

For $x = [2, 4, 6]^\top$, $\nabla_x L = [0.8, -0.2, 0.0]^\top$, and $\epsilon = 0.05$: signs are $[+1, -1, 0]$, so $x^* = [2.05, 3.95, 6.00]^\top$. Raw gradient magnitude is discarded.

{{pyq:640653904322}}

## Do not lose marks here

- **InfoNCE log**: use $-\ln(p^+)$ ($0.3307$), not $-\log_{10}(p^+)$ ($0.1436$).
- **Temperature**: smaller $\tau$ **sharpens** softmax; it does not flatten it.
- **SimCLR positives**: two augmented views of one image, not two unrelated images sharing a predicted class.
- **CLIP claims**: trained with contrastive cross-entropy on captions and works zero-shot; no fixed class labels, no rotation/inpainting pretext tasks. (The May 2025 afternoon key marked only cosine similarity C and omitted cross-entropy A; actually both A and C are true.)
- **BLIP labels**: `<CLS>` (`8`) with `5` and ITC (`10`); `<Encode>` (`2`) with `7`, `4`, and ITM (`11`); `<Decode>` (`9`) with `3`, `6`, and `LM`.
- **Triplet loss**: add $+\alpha$ and clamp to `0` (`-11` is wrong, `0` is right); $d(a, n)$ must be at least $\alpha$ **greater** than $d(a, p)$.
- **Siamese weights**: count shared parameters once, not multiplied by branch count.
- **FGSM**: add $+\epsilon\,\operatorname{sign}(\nabla_x L)$; do not subtract or multiply by raw gradient magnitude.

## Two-minute recap

- SSL creates targets from raw data without human labels; a class-conditional VAE is not SSL.
- InfoNCE is $-\ln$ of the temperature-scaled softmax probability of the positive pair; smaller $\tau$ emphasizes hard negatives.
- SimCLR uses in-batch negatives; MoCo uses a momentum queue; BYOL drops negatives with stop-gradient.
- CLIP trains image and text encoders via symmetric cross-entropy on an $N \times N$ similarity matrix for zero-shot prompting.
- CLIPScore clamps negative cosine similarity to `0`; Hessel et al. multiply by `2.5`, while DA5006 MCQs report percentage dot products.
- BLIP has four stacks: ViT (`1`), BERT (`8`, `5`, ITC `10`), grounded encoder (`2`, `7`, `4`, ITM `11`), and causal decoder (`9`, `3`, `6`, `LM`).
- Siamese encoders share weights; triplet loss enforces $d(a, n) \ge d(a, p) + \alpha$.
- $N$-way $K$-shot uses $N$ unseen classes with $K$ support examples each; zero-shot has $K = 0$.
- White-box attacks (FGSM, PGD, C&W) use gradients; black-box attacks (ZOO, Opt-Attack) do not.

## Key terms

- **Self-supervised learning**: Learning representations from unlabeled data using targets derived from the data itself.
- **Pretext task**: A synthetic prediction task, such as frame order or augmentation matching, built without human labels.
- **Positive pair**: Two augmented views of one image or a matched image-caption pair pulled together in embedding space.
- **Negative pair**: Different images or mismatched image-caption pairs pushed apart by a contrastive loss.
- **Cosine similarity**: Dot product divided by the product of $L_2$ norms, ranging from $-1$ to $+1$.
- **InfoNCE**: Negative natural log of the positive pair's temperature-scaled softmax probability.
- **Temperature parameter**: Positive scalar dividing logits before softmax; smaller values sharpen the distribution.
- **SimCLR**: Contrastive SSL using two augmented views per image and in-batch negatives.
- **MoCo**: Contrastive SSL storing negative keys in a queue updated by a momentum encoder.
- **BYOL**: Non-contrastive SSL predicting a momentum target representation without negative pairs.
- **CLIP**: Vision-language model aligning image and text embeddings via symmetric cross-entropy for zero-shot tasks.
- **CLIPScore**: Reference-free similarity metric equal to non-negative clamped cosine similarity (scaled by 2.5 in Hessel et al.).
- **BLIP**: Four-stack multimodal encoder-decoder combining ViT, unimodal text encoder, grounded encoder, and causal decoder.
- **Siamese network**: Weight-sharing network applying identical encoder copies to multiple inputs for metric learning.
- **Triplet loss**: Hinge loss forcing anchor-negative distance past anchor-positive distance by margin $\alpha$.
- **Few-shot learning**: Generalizing to unseen classes from a small support set of $K$ labeled examples per class.
