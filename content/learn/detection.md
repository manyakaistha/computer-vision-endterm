Object detection finds what objects appear in an image and where each one sits, returning a class label, a confidence score, and a bounding box. On the DA5006 end term, it appears in every recent sitting, testing detector comparisons (R-CNN, YOLO, SSD, RetinaNet, FPN, DETR) and hand calculations for IoU, NMS, anchors, regression losses, focal loss, and mAP.

:::pre You need
- Box geometry: rectangle area is width times height; $(x_1, y_1)$ is top-left, $(x_2, y_2)$ is bottom-right.
- Logs and powers: $-\log(p)$ grows as $p \to 0$ and equals $0$ at $p = 1$. See [the maths page](learn-foundations.html) for logs, softmax, layers, and parameters.
- Stride and feature maps: see [the CNN sizing page](learn-cnnsize.html).
- Self-attention for DETR: see [the attention page](learn-attention.html).
:::

## What gets asked

Counts cover the 5 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Total marks | Typical marks | Task |
| :--- | :---: | :---: | :---: | :--- |
| Detector paradigms (`detector-paradigms`) | 4 of 5 | 11 | 2 to 3 | Two-stage vs one-stage, match detectors to ideas, RPN outputs |
| FPN and DETR (`fpn-and-detr`) | 3 of 5 | 5 | 1 to 2 | FPN top-down/lateral fusion; why DETR misses small objects |
| IoU and NMS (`iou-and-nms`) | 1 of 5 | 4 | 4 | Compute IoU by hand; spot NMS limits |

Two older end-term families also recur in quizzes through May 2026: RPN anchors and losses (`rpn-anchors-and-losses`) and 11-point AP/mAP (`map-and-precision-recall`). Both are covered below.

## What a detector outputs and the R-CNN family

Image classification outputs one label per image. Semantic segmentation assigns a class to every pixel (a dense grid of class scores and labels). Detection sits between them: it outputs discrete objects, each with four box coordinates, a class label, and a confidence score. Detection and segmentation do not share identical output representations; even instance segmentation (Mask R-CNN) adds pixel masks on top of boxes.

Supervised detectors such as Faster R-CNN and YOLO require ground-truth bounding boxes during training. Without labeled boxes, box-regression loss cannot be computed.

Both detector families normally use a CNN backbone (ResNet, VGG, Darknet):

- **Two-stage detectors** generate candidate regions first, then extract features per candidate to classify and refine boxes.
- **One-stage detectors** skip proposal generation and RoI pooling, predicting classes and box offsets directly on dense grid cells or feature maps.

### R-CNN to Fast R-CNN to Faster R-CNN

Each step removed the slowest part of the last while keeping the two-stage design:

1. **R-CNN (2014):** runs external **Selective Search** (~2,000 proposals), warps each crop in pixel space, runs the CNN 2,000 separate times, then classifies with SVMs and regresses boxes. Very slow.
2. **Fast R-CNN (2015):** runs **one shared CNN pass per image** and adds **RoI Pooling** to map each variable-size proposal into a fixed grid (e.g. $7 \times 7$) for class and box heads. Still uses external Selective Search.
3. **Faster R-CNN (2015):** shares Fast R-CNN's backbone, RoI Pooling, and stage-2 head, but replaces Selective Search with a learned **Region Proposal Network (RPN)** on the shared feature map. The RPN outputs class-agnostic **objectness scores** (object vs background) and box proposals, not specific classes or pixel masks.

<figure><svg viewBox="0 0 700 366" role="img" aria-label="Pipeline comparison of R-CNN, Fast R-CNN, and Faster R-CNN"><defs><marker id="arw1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#8b99a9"/></marker></defs><text x="12" y="24" fill="#e9eef4" font-size="15" font-weight="bold">R-CNN (2014)</text><rect x="12" y="34" width="84" height="48" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="54" y="63" text-anchor="middle" fill="#e9eef4" font-size="15">Image</text><line x1="96" y1="58" x2="122" y2="58" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="126" y="34" width="156" height="48" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="204" y="63" text-anchor="middle" fill="#f2c57c" font-size="15">Selective Search</text><line x1="282" y1="58" x2="308" y2="58" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="312" y="34" width="166" height="48" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="395" y="63" text-anchor="middle" fill="#f2c57c" font-size="15">CNN ×2000 crops</text><line x1="478" y1="58" x2="504" y2="58" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="508" y="34" width="178" height="48" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="597" y="63" text-anchor="middle" fill="#e9eef4" font-size="15">SVM + Box reg</text><text x="12" y="118" fill="#e9eef4" font-size="15" font-weight="bold">Fast R-CNN (2015)</text><rect x="12" y="128" width="84" height="48" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="54" y="157" text-anchor="middle" fill="#e9eef4" font-size="15">Image</text><line x1="96" y1="152" x2="122" y2="152" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="126" y="128" width="156" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="204" y="157" text-anchor="middle" fill="#5cd6b8" font-size="15">Shared CNN (1×)</text><line x1="282" y1="152" x2="308" y2="152" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="312" y="128" width="166" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="395" y="157" text-anchor="middle" fill="#5cd6b8" font-size="15">RoI Pool</text><line x1="478" y1="152" x2="504" y2="152" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="508" y="128" width="178" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="597" y="157" text-anchor="middle" fill="#e9eef4" font-size="15">Cls + Box head</text><rect x="317" y="196" width="156" height="34" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="395" y="218" text-anchor="middle" fill="#f2c57c" font-size="15">Selective Search</text><line x1="395" y1="196" x2="395" y2="180" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><text x="12" y="260" fill="#e9eef4" font-size="15" font-weight="bold">Faster R-CNN (2015)</text><rect x="12" y="270" width="84" height="48" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="54" y="299" text-anchor="middle" fill="#e9eef4" font-size="15">Image</text><line x1="96" y1="294" x2="122" y2="294" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="126" y="270" width="156" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="204" y="299" text-anchor="middle" fill="#5cd6b8" font-size="15">Shared CNN (1×)</text><line x1="282" y1="294" x2="308" y2="294" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="312" y="270" width="166" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="395" y="299" text-anchor="middle" fill="#5cd6b8" font-size="15">RPN + RoI Pool</text><line x1="478" y1="294" x2="504" y2="294" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw1)"/><rect x="508" y="270" width="178" height="48" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="597" y="299" text-anchor="middle" fill="#e9eef4" font-size="15">Cls + Box head</text><text x="350" y="352" text-anchor="middle" fill="#b4c0cd" font-size="15">Teal: shared or learned in-network · Amber: external or repeated work</text></svg><figcaption>Evolution of the R-CNN family. Fast R-CNN shares the CNN pass and adds RoI Pool; Faster R-CNN replaces external Selective Search with the learned RPN.</figcaption></figure>

Faster R-CNN trains end-to-end, yet it remains **two-stage** because the RPN proposes regions before the RoI head classifies them.

{{pyq:6406532136828}}

## IoU and non-maximum suppression

**Intersection over Union (IoU)** scores overlap between boxes $A$ and $B$ from $0$ (disjoint) to $1$ (identical):

$$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A) + \text{Area}(B) - \text{Area}(A \cap B)}$$

For top-left/bottom-right corners $A=(x_{A1}, y_{A1}, x_{A2}, y_{A2})$ and $B=(x_{B1}, y_{B1}, x_{B2}, y_{B2})$:

$$x_1 = \max(x_{A1}, x_{B1}),\; y_1 = \max(y_{A1}, y_{B1}),\; x_2 = \min(x_{A2}, x_{B2}),\; y_2 = \min(y_{A2}, y_{B2})$$

$$\text{Area}(A \cap B) = \max(0,\, x_2 - x_1) \times \max(0,\, y_2 - y_1)$$

:::note Width convention used by the official keys
Official keys use **continuous (exclusive)** side lengths $x_2 - x_1$ and $y_2 - y_1$. Discrete inclusive pixel counts ($x_2 - x_1 + 1$) add $1$ to each side and give a slightly higher IoU.
:::

**Overlapping example.** $A = (1, 2, 9, 10)$ and $B = (5, 4, 13, 12)$.

- Areas: $(9-1)(10-2)=64$ and $(13-5)(12-4)=64$.
- Overlap: $(x_1, y_1, x_2, y_2) = (5, 4, 9, 10)$, so area $= 4 \times 6 = 24$.
- Union $= 64 + 64 - 24 = 104$, giving $\text{IoU} = 24/104 \approx 0.231$. (Inclusive pixel counts give $35/127 \approx 0.276$.)

**Non-overlapping example.** $C = (0, 0, 4, 4)$ and $D = (6, 5, 10, 9)$.

- Raw differences: $x_2 - x_1 = 4 - 6 = -2$ and $y_2 - y_1 = 4 - 5 = -1$.
- Without clamping, $(-2)(-1) = +2$ gives a false positive IoU. Clamping to $\ge 0$ gives intersection $0$, so $\text{IoU} = 0$.

{{widget:iou}}

{{pyq:6406531046070}}

### Non-maximum suppression (NMS) step by step

**NMS** deletes duplicate boxes for the same class using a fixed IoU threshold $\tau$:

1. Sort candidate boxes by confidence, highest first.
2. Keep the top box and remove it from candidates.
3. Delete every remaining candidate with $\text{IoU} > \tau$ against the kept box.
4. Repeat until no candidates remain.

**Worked example** ($\tau = 0.50$, same class):

| Box | Score | Corners | IoU with $B_1$ | Round 1 |
| :--- | :---: | :--- | :---: | :--- |
| $B_1$ | $0.92$ | $(0, 0, 10, 10)$ | n/a | Keep |
| $B_2$ | $0.85$ | $(1, 1, 11, 11)$ | $81/119 \approx 0.681$ | Suppress |
| $B_3$ | $0.78$ | $(2, 0, 12, 10)$ | $80/120 \approx 0.667$ | Suppress |
| $B_4$ | $0.65$ | $(8, 0, 18, 10)$ | $20/180 \approx 0.111$ | Retain |

Round 2 keeps $B_4$. Output: $\{B_1, B_4\}$.

NMS never moves box coordinates (regression does) and ignores lighting or viewpoint. Its weakness is **cluttered scenes with overlapping objects**: one fixed $\tau$ either leaves duplicates (too high) or deletes a true neighbor (too low).

{{pyq:640653821600}}

## Precision, recall, and mAP

Match each prediction (same class) to a ground-truth box using an IoU threshold (typically $0.5$):

- **TP:** correct class, IoU $\ge 0.5$, first match to that ground truth.
- **FP:** IoU $< 0.5$, wrong class, or duplicate detection of a matched ground truth.
- **FN:** unmatched ground-truth box.

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

**Example.** Three ground-truth dogs and five ranked predictions (TP, FP, TP, FP, TP):

- Top 1: $\text{TP}=1, \text{FP}=0, \text{FN}=2 \implies P=1.00,\; R=1/3 \approx 0.33$.
- Top 2: $\text{TP}=1, \text{FP}=1, \text{FN}=2 \implies P=0.50,\; R=1/3 \approx 0.33$.
- Top 3: $\text{TP}=2, \text{FP}=1, \text{FN}=1 \implies P=2/3 \approx 0.67,\; R=2/3 \approx 0.67$.
- Top 4: $\text{TP}=2, \text{FP}=2, \text{FN}=1 \implies P=2/4=0.50,\; R=2/3 \approx 0.67$.
- Top 5: $\text{TP}=3, \text{FP}=2, \text{FN}=0 \implies P=3/5=0.60,\; R=1.00$.

### 11-point interpolated AP and mAP

**11-point AP** averages interpolated precision across $r \in \{0.0, 0.1, \dots, 1.0\}$. At each $r$, take the maximum precision at any recall $\tilde{r} \ge r$. **mAP** averages AP over all $C$ classes:

$$P_{\text{interp}}(r) = \max_{\tilde{r} \ge r} P(\tilde{r}), \quad \text{AP} = \frac{1}{11}\sum_{r} P_{\text{interp}}(r), \quad \text{mAP} = \frac{1}{C}\sum_{c=1}^{C}\text{AP}_c$$

**Example.** Class 1 precision at $r = 0.0, 0.1, \dots, 1.0$: `1.00, 1.00, 0.90, 0.80, 0.55, 0.65, 0.60, 0.50, 0.45, 0.40, 0.30`.

At $r=0.4$, precision rises to $0.65$ at $r=0.5$, so $P_{\text{interp}}(0.4) = 0.65$. Summing all 11 interpolated values ($1.00, 1.00, 0.90, 0.80, 0.65, 0.65, 0.60, 0.50, 0.45, 0.40, 0.30$) gives $7.25$, so $\text{AP}_1 = 7.25/11 \approx 0.6591$ (dropping $r=0.0$ and dividing by $10$ wrongly gives $0.625$). With $\text{AP}_2 = 0.82$ and $\text{AP}_3 = 0.64$, $\text{mAP} = (0.6591 + 0.82 + 0.64)/3 \approx 0.706$.

{{pyq:6406531046074}}

## RPN, anchor counts, and which boxes enter each loss

At every cell on a feature map, the **RPN** places $k$ fixed reference boxes called **anchors** (typically $k = 3\text{ scales} \times 3\text{ aspect ratios} = 9$). Its two sibling heads output:

- **Objectness branch:** $2k$ scores (object vs background per anchor; $18$ for $k=9$).
- **Regression branch:** $4k$ offsets $(\Delta x, \Delta y, \Delta w, \Delta h)$ refining each anchor ($36$ for $k=9$).

Across FPN pyramid levels (multi-scale feature maps explained below), total anchors equal summed spatial cells times $k$:

$$\text{Total anchors} = \left(\sum_{\ell} H_\ell W_\ell\right) \times k$$

**Example.** $P_3 = 64 \times 64$, $P_4 = 32 \times 32$, $P_5 = 16 \times 16$, with $9$ anchors per cell: $(4096 + 1024 + 256) \times 9 = 5376 \times 9 = 48{,}384$ anchors. Do not multiply by $3 \times 3$ again after using $9$.

### Multi-task loss and foreground-only regression

Both stage 1 (RPN) and stage 2 (RoI head) minimize classification plus box-regression loss:

$$L(\{p_i\}, \{t_i\}) = \frac{1}{N_{\text{cls}}}\sum_i L_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{reg}}}\sum_i p_i^*\,L_{\text{reg}}(t_i, t_i^*)$$

Here $p_i^* = 1$ for foreground proposals and $p_i^* = 0$ for background.

- **$L_{\text{cls}}$** runs on **both** foreground and background proposals (using **Binary Cross-Entropy**, $-[y\log\hat{p}+(1-y)\log(1-\hat{p})]$, for binary objectness).
- **$L_{\text{reg}}$** runs **only on foreground proposals** ($p_i^*=1$). Background has no ground-truth box, so $p_i^*=0$ zeroes out its regression loss. Typical choices are **Smooth L1 (Huber)** (quadratic near zero, linear for outliers) or **IoU-based losses** ($1-\text{IoU}$, GIoU, DIoU, CIoU).

**Example.** Mini-batch of $2$ images, $256$ proposals each ($512$ total), with $18$ and $14$ foreground proposals. Classification runs on $512$; regression runs only $18 + 14 = 32$ times (the $480$ background boxes contribute zero).

{{pyq:640653904332}}

## One-stage detectors and focal loss

- **YOLO:** OverFeat lineage (an early sliding-window CNN detector); single regression on an $S \times S$ grid predicting $B$ boxes, confidences, and $C$ class probabilities.
- **SSD:** attaches **intermediate classifiers** and box heads to multiple backbone feature maps at different scales.
- **RetinaNet:** pairs FPN with **Focal Loss** to solve extreme foreground/background imbalance across tens of thousands of dense anchors.

For matching questions, **SegNet** is a symmetric **encoder-decoder** segmentation network (upsampling with pooling indices), not a detector.

### Focal loss

Standard cross-entropy $\text{CE}(p_t) = -\log(p_t)$ lets thousands of easy background anchors swamp rare foreground objects. **Focal loss** multiplies by $(1 - p_t)^\gamma$ ($\gamma > 0$, typically $2$) and optional balance factor $\alpha_t$:

$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

It dynamically down-weights easy examples and keeps hard examples strong. It is a classification loss, not a box-coordinate loss.

**Example** ($\gamma = 2$, $\alpha_t = 1$):

- Easy ($p_t = 0.95$): $\text{CE} \approx 0.0513$; factor $(0.05)^2 = 0.0025$; $\text{FL} \approx 0.00013$ ($400\times$ smaller).
- Hard ($p_t = 0.10$): $\text{CE} \approx 2.3026$; factor $(0.90)^2 = 0.81$; $\text{FL} \approx 1.8651$ (most weight kept).

{{pyq:640653821601}}

### Comparing the detectors

| Model | Type | Proposals / anchors | Key signature | Trade-off |
| :--- | :--- | :--- | :--- | :--- |
| R-CNN | Two-stage | Selective Search | CNN per warped crop ($\sim 2{,}000\times$) | Very slow |
| Fast R-CNN | Two-stage | Selective Search | Shared CNN + RoI Pooling | External SS bottleneck |
| Faster R-CNN | Two-stage | Learned RPN + anchors | Shared backbone + RPN + RoI head | Accurate, slower |
| YOLO | One-stage | $S \times S$ grid | OverFeat lineage; direct regression | Very fast |
| SSD | One-stage | Multi-scale boxes | Intermediate classifiers on backbone | Fast multi-scale |
| RetinaNet | One-stage | FPN + anchors | Focal loss fixes imbalance | Fast and accurate |
| DETR | Transformer | Object queries | Direct set prediction; no NMS | Weak on small objects |

{{pyq:6406531422547}}

## Feature pyramid networks and DETR

### Feature Pyramid Network (FPN)

Shallow CNN maps ($C_2$) keep high spatial resolution but weak semantics; deep maps ($C_5$) hold strong semantics at coarse resolution. **FPN** merges both:

1. **Bottom-up:** standard CNN maps $C_2, C_3, C_4, C_5$ (fine to coarse).
2. **Top-down:** upsamples coarse maps by $2\times$.
3. **Lateral connections:** $1 \times 1$ conv aligns channels of $C_i$, then adds element-wise to the upsampled map above.

Output maps $P_2$ to $P_5$ carry high precision and strong semantics at every scale. FPN is a feature neck, not a post-processing filter like NMS.

<figure><svg viewBox="0 0 700 322" role="img" aria-label="Feature Pyramid Network bottom-up pathway, 1x1 lateral connections, top-down upsampling, and merged pyramid outputs"><defs><marker id="arw2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#8b99a9"/></marker><marker id="arwt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#5cd6b8"/></marker></defs><text x="115" y="26" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="bold">Bottom-up (CNN)</text><text x="295" y="26" text-anchor="middle" fill="#5cd6b8" font-size="15" font-weight="bold">1×1 lateral</text><text x="415" y="26" text-anchor="middle" fill="#5cd6b8" font-size="15" font-weight="bold">Top-down</text><text x="580" y="26" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="bold">Pyramid out</text><rect x="73" y="54" width="84" height="36" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="115" y="77" text-anchor="middle" fill="#e9eef4" font-size="15">C5</text><rect x="59" y="118" width="112" height="36" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="115" y="141" text-anchor="middle" fill="#e9eef4" font-size="15">C4</text><rect x="45" y="182" width="140" height="36" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="115" y="205" text-anchor="middle" fill="#e9eef4" font-size="15">C3</text><rect x="31" y="246" width="168" height="36" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="115" y="269" text-anchor="middle" fill="#e9eef4" font-size="15">C2</text><line x1="115" y1="246" x2="115" y2="222" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="115" y1="182" x2="115" y2="158" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="115" y1="118" x2="115" y2="94" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="157" y1="72" x2="267" y2="72" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="171" y1="136" x2="267" y2="136" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="185" y1="200" x2="267" y2="200" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="199" y1="264" x2="267" y2="264" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><rect x="271" y="54" width="48" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="295" y="77" text-anchor="middle" fill="#5cd6b8" font-size="15">1×1</text><rect x="271" y="118" width="48" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="295" y="141" text-anchor="middle" fill="#5cd6b8" font-size="15">1×1</text><rect x="271" y="182" width="48" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="295" y="205" text-anchor="middle" fill="#5cd6b8" font-size="15">1×1</text><rect x="271" y="246" width="48" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="295" y="269" text-anchor="middle" fill="#5cd6b8" font-size="15">1×1</text><line x1="319" y1="72" x2="405" y2="72" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="319" y1="136" x2="395" y2="136" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="319" y1="200" x2="395" y2="200" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="319" y1="264" x2="395" y2="264" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><circle cx="415" cy="72" r="6" fill="#5cd6b8"/><circle cx="415" cy="136" r="16" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="415" y="141" text-anchor="middle" fill="#5cd6b8" font-size="16" font-weight="bold">+</text><circle cx="415" cy="200" r="16" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="415" y="205" text-anchor="middle" fill="#5cd6b8" font-size="16" font-weight="bold">+</text><circle cx="415" cy="264" r="16" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="415" y="269" text-anchor="middle" fill="#5cd6b8" font-size="16" font-weight="bold">+</text><line x1="415" y1="78" x2="415" y2="116" stroke="#5cd6b8" stroke-width="1.5" marker-end="url(#arwt)"/><text x="441" y="106" fill="#f2c57c" font-size="15">×2</text><line x1="415" y1="152" x2="415" y2="180" stroke="#5cd6b8" stroke-width="1.5" marker-end="url(#arwt)"/><text x="441" y="173" fill="#f2c57c" font-size="15">×2</text><line x1="415" y1="216" x2="415" y2="244" stroke="#5cd6b8" stroke-width="1.5" marker-end="url(#arwt)"/><text x="441" y="237" fill="#f2c57c" font-size="15">×2</text><line x1="421" y1="72" x2="534" y2="72" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="431" y1="136" x2="520" y2="136" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="431" y1="200" x2="506" y2="200" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><line x1="431" y1="264" x2="492" y2="264" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arw2)"/><rect x="538" y="54" width="84" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="580" y="77" text-anchor="middle" fill="#e9eef4" font-size="15">P5</text><rect x="524" y="118" width="112" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="580" y="141" text-anchor="middle" fill="#e9eef4" font-size="15">P4</text><rect x="510" y="182" width="140" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="580" y="205" text-anchor="middle" fill="#e9eef4" font-size="15">P3</text><rect x="496" y="246" width="168" height="36" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.5"/><text x="580" y="269" text-anchor="middle" fill="#e9eef4" font-size="15">P2</text><text x="350" y="310" text-anchor="middle" fill="#b4c0cd" font-size="15">Top-down ×2 upsampling carries deep semantics down to fine high-resolution maps</text></svg><figcaption>Feature Pyramid Network. Each lateral $1 \times 1$ convolution aligns channels from the bottom-up backbone and adds them to the $2\times$ upsampled map above.</figcaption></figure>

{{pyq:6406531862820}}

### DETR (Detection Transformer)

**DETR** frames detection as direct **set prediction**. A CNN backbone emits one low-resolution feature map (typically stride 32), a Transformer encoder applies **global self-attention** over all tokens, and a decoder uses learned **object queries** to predict final boxes and classes directly (no anchors, no NMS).

Vanilla DETR performs poorly on small objects because quadratic attention cost ($O(N^2)$ in token count $N$) forces a single low-resolution feature map instead of an FPN pyramid. Softmax global self-attention **dilutes weak small-object cues across all image locations**. It has no hard pixel-size cutoff.

{{pyq:6406531422550}}

## Do not lose marks here

- **IoU union:** subtract intersection ($A + B - I$), never divide by $A + B$ alone.
- **IoU convention:** use $x_2 - x_1$ (not $x_2 - x_1 + 1$), and clamp differences to $0$ so disjoint boxes yield $0$.
- **Fast vs Faster R-CNN:** Fast introduced RoI Pooling; Faster added the RPN to replace Selective Search.
- **RPN output:** objectness scores ($2k$) plus box offsets ($4k$), not object classes or masks.
- **Regression loss count:** count foreground proposals only ($p_i^* = 1$), not total proposals like 512.
- **11-point AP:** include recall $0.0$ (precision $1.0$), divide by **11** (not 10), then average all classes for mAP.
- **Anchor count:** $9$ already equals $3 \times 3$; do not multiply by 3 again.
- **Focal vs IoU loss:** focal loss is classification (imbalance); IoU loss ($1 - \text{IoU}$) is a valid regression loss.
- **Detection vs segmentation:** boxes and labels versus dense pixel masks; SegNet is segmentation.

## Two-minute recap

- Two-stage detectors propose regions then classify/refine; one-stage detectors predict boxes and classes directly.
- R-CNN (SS + per-crop CNN) $\to$ Fast R-CNN (SS + shared CNN + RoI Pool) $\to$ Faster R-CNN (RPN + shared CNN + RoI Pool).
- $\text{IoU} = I / (A + B - I)$ with continuous widths $x_2 - x_1$; clamp overlap width and height to $\ge 0$.
- NMS keeps the top box and drops same-class overlaps with $\text{IoU} > \tau$; struggles in crowded scenes.
- 11-point AP averages $\max_{\tilde{r} \ge r} P(\tilde{r})$ over $r \in \{0.0, \dots, 1.0\}$ (divide by 11); mAP averages classes.
- RPN outputs $2k$ objectness scores and $4k$ offsets; $L_{\text{reg}}$ runs only on foreground ($p_i^* = 1$).
- YOLO (OverFeat grid regression), SSD (multi-scale intermediate classifiers), RetinaNet (FPN + Focal Loss).
- FPN sends deep semantics downward via $2\times$ upsampling and $1 \times 1$ lateral sums; DETR dilutes small objects under global self-attention.

## Key terms

- **Object detection**: Predicting a class label, confidence score, and bounding box for every object instance in an image.
- **Two-stage detector**: A detector that proposes candidate regions first, then classifies and refines each region.
- **One-stage detector**: A detector that predicts classes and boxes directly on dense grid cells or anchors without a proposal stage.
- **Selective Search**: An external CPU proposal generator used by R-CNN and Fast R-CNN.
- **RoI Pooling**: A Fast R-CNN layer mapping variable-size proposals on a shared feature map into fixed-size grids.
- **Region Proposal Network (RPN)**: A convolutional stage-1 network in Faster R-CNN emitting objectness scores and box offsets.
- **Anchor box**: A fixed reference box of chosen scale and aspect ratio placed at every feature-map cell.
- **Intersection over Union (IoU)**: Intersection area divided by union area, from 0 (disjoint) to 1 (identical).
- **Non-Maximum Suppression (NMS)**: Post-processing keeping the highest-scoring box and removing duplicates above an IoU threshold.
- **Precision**: Correct detections divided by all predicted detections (TP over TP plus FP).
- **Recall**: Correct detections divided by all ground-truth objects (TP over TP plus FN).
- **Mean Average Precision (mAP)**: Average of per-class Average Precision scores across all classes.
- **Smooth L1 loss**: Huber-style box regression loss that is quadratic near zero and linear for large errors.
- **Focal loss**: Cross-entropy multiplied by $(1 - p_t)^\gamma$ to down-weight easy background examples.
- **Feature Pyramid Network (FPN)**: Neck combining bottom-up maps and $2\times$ upsampled top-down maps with $1 \times 1$ lateral sums.
- **DETR**: Detection Transformer performing direct set prediction with global self-attention and object queries.
