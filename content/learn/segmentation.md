Segmentation assigns a label to every pixel in an image so you know exact object boundaries, not only bounding boxes. In DA5006 end-term papers, this topic tests task output shapes, SegNet max-unpooling indices, and why the Segment Anything Model (SAM) generalizes zero-shot.

:::pre You need
- Core maths (matrices, coordinates, sets, and fractions): see [the maths page](learn-foundations.html).
- Convolution output sizing and stride/padding notation: see [CNN sizing](learn-cnnsize.html).
- Bounding boxes, Region Proposal Networks, and IoU basics: see [object detection](learn-detection.html).
- Binary `(row, col)` indexing: inside a $2 \times 2$ block, row comes first and column comes second, so top-left is `00`, top-right is `01`, bottom-left is `10`, and bottom-right is `11`.
:::

## What gets asked

These counts cover the 5 end-term papers from May 2025 to May 2026.

| Question pattern | Frequency | Marks per part |
| :--- | :--- | :--- |
| Task matching and segmentation output shapes | 2 of 5 papers (4 marks total) | 2 marks |
| SAM promptable segmentation and zero-shot ability | 2 of 5 papers (6 marks total) | 2 marks |
| SegNet max-unpooling indices | 1 of 5 papers (2 marks total) | 2 marks |

## Semantic, instance, and panoptic outputs

Computer vision tasks differ by how much spatial detail and object separation they output. Consider a street image containing four parked cars and a road behind them:

| Task | What it outputs | On four cars and a road |
| :--- | :--- | :--- |
| Classification | One class vector `[C]` for the whole image | "There is a car in the image." |
| Object detection | Bounding boxes with class scores and counts | Four car boxes (no pixel shapes). |
| Semantic segmentation | Spatial grid `(C, H, W)` before `argmax`; `(H, W)` class map after | All car pixels share one `car` label; road pixels share `road`. |
| Instance segmentation | One binary mask, class, and score per detected object | Four separate masks (`car_1` to `car_4`); ignores background road. |
| Panoptic segmentation | Class label for "stuff" plus class and instance ID for each "thing" at every pixel | Separates `car_1` to `car_4` ("things") and labels all `road` pixels ("stuff"). |

Notice the tensor shape for semantic segmentation with $C$ classes. Before taking `argmax` (the index of the largest score) to pick one winning class per pixel, the network keeps the spatial height $H$ and width $W$ and outputs $C$ raw scores (logits) at every location, giving a 3-D tensor of shape `(C, H, W)` (or `(H, W, C)`). Taking `argmax` across the $C$ scores yields the final `(H, W)` segmentation map.

Standard semantic segmentation does not separate two objects of the same class; instance segmentation aims to give each detected object its own mask ("same class, different ID").

{{pyq:6406532136829}}

{{pyq:640653904331}}

## Upsampling, FCN, and transposed convolution size

Encoders shrink spatial dimensions through pooling or strided convolutions to gather global context. To label every pixel, the decoder must grow those coarse feature maps back to full resolution.

A **Fully Convolutional Network (FCN)** turns a classifier into a semantic segmentation model by replacing fully connected layers with $1 \times 1$ convolutions. That preserves spatial coordinates `(H, W)` and produces coarse class-score maps, which are then upsampled back to input size (often fused with finer intermediate maps).

You can upsample in two main ways:

- **Fixed interpolation** (nearest-neighbour or bilinear): fills pixels using fixed rules with zero learned parameters.
- **Transposed convolution**: spreads each input across a $K \times K$ learned kernel spaced by stride $S$, summing overlaps.

For a square input of side $H_{\text{in}}$, kernel $K$, stride $S$, padding $P$, and optional `output_padding` $O_P$ (an extra adjustment added to one side when $S > 1$, usually $0$), the output side is:

$$H_{\text{out}} = (H_{\text{in}} - 1)S - 2P + K + O_P$$

Check three common configurations:

| $H_{\text{in}}$ | $S$ | $P$ | $K$ | $O_P$ | Calculation | $H_{\text{out}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $4$ | $2$ | $0$ | $2$ | $0$ | $(4 - 1)(2) - 0 + 2 + 0$ | $8$ |
| $5$ | $2$ | $1$ | $3$ | $0$ | $(5 - 1)(2) - 2 + 3 + 0$ | $9$ |
| $5$ | $2$ | $1$ | $3$ | $1$ | $(5 - 1)(2) - 2 + 3 + 1$ | $10$ |

When $S = 2$, $K = 3$, and $P = 1$, doubling an input of size $5$ yields $9$ rather than $10$; setting $O_P = 1$ restores the even size $10$.

## SegNet unpooling with saved indices

SegNet is an encoder-decoder model for semantic segmentation that saves memory by avoiding copying full feature maps from encoder to decoder. Instead, every $2 \times 2$ max-pooling layer in the encoder records a 2-bit index showing which of the four positions held the maximum value, using `(row, col)` order: `00` (top-left), `01` (top-right), `10` (bottom-left), `11` (bottom-right).

In the decoder, **max-unpooling** reads each saved 2-bit index, places the incoming decoder value at that exact slot in the $2 \times 2$ block, and fills the other three slots with `0`. Because the resulting feature map is sparse, SegNet follows unpooling with trainable convolution filters to densify it.

<figure><svg viewBox="0 0 700 205" role="img" aria-label="SegNet max pooling saves 2-bit row-column indices and max unpooling restores decoder values into a sparse 4x4 grid"><defs><marker id="sarr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker><marker id="sarrH" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#5cd6b8"/></marker></defs><rect x="20" y="36" width="128" height="128" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><line x1="84" y1="36" x2="84" y2="164" stroke="#5cd6b8" stroke-width="1.5" stroke-dasharray="4,3"/><line x1="20" y1="100" x2="148" y2="100" stroke="#5cd6b8" stroke-width="1.5" stroke-dasharray="4,3"/><text x="36" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">1</text><text x="68" y="61" text-anchor="middle" fill="#5cd6b8" font-size="15" font-weight="bold" font-family="monospace">7</text><text x="100" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">2</text><text x="132" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">3</text><text x="36" y="88" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">4</text><text x="68" y="88" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">2</text><text x="100" y="88" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="132" y="88" text-anchor="middle" fill="#5cd6b8" font-size="15" font-weight="bold" font-family="monospace">8</text><text x="36" y="123" text-anchor="middle" fill="#5cd6b8" font-size="15" font-weight="bold" font-family="monospace">9</text><text x="68" y="123" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">5</text><text x="100" y="123" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">1</text><text x="132" y="123" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">2</text><text x="36" y="150" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">3</text><text x="68" y="150" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">1</text><text x="100" y="150" text-anchor="middle" fill="#5cd6b8" font-size="15" font-weight="bold" font-family="monospace">6</text><text x="132" y="150" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">4</text><text x="84" y="188" text-anchor="middle" fill="#e9eef4" font-size="15" font-family="sans-serif">encoder 4×4</text><line x1="152" y1="100" x2="206" y2="100" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#sarr)"/><text x="179" y="89" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">pool</text><rect x="212" y="54" width="90" height="72" rx="6" fill="#1e2732" stroke="#5cd6b8" stroke-width="1.6"/><text x="236" y="82" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="monospace">01</text><text x="278" y="82" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="monospace">11</text><text x="236" y="112" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="monospace">00</text><text x="278" y="112" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="monospace">10</text><text x="257" y="150" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">saved indices</text><text x="257" y="170" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="sans-serif">(row, col)</text><rect x="366" y="54" width="84" height="72" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.6"/><text x="388" y="82" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="monospace">5</text><text x="428" y="82" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="monospace">2</text><text x="388" y="112" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="monospace">9</text><text x="428" y="112" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="monospace">4</text><text x="408" y="150" text-anchor="middle" fill="#f2c57c" font-size="15" font-family="sans-serif">decoder 2×2</text><line x1="454" y1="100" x2="538" y2="100" stroke="#5cd6b8" stroke-width="1.8" marker-end="url(#sarrH)"/><text x="496" y="89" text-anchor="middle" fill="#5cd6b8" font-size="15" font-family="sans-serif">unpool</text><path d="M 257 52 Q 395 6 538 78" fill="none" stroke="#5cd6b8" stroke-width="1.6" stroke-dasharray="5,4" marker-end="url(#sarrH)"/><rect x="544" y="36" width="128" height="128" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><line x1="608" y1="36" x2="608" y2="164" stroke="#5cd6b8" stroke-width="1.5" stroke-dasharray="4,3"/><line x1="544" y1="100" x2="672" y2="100" stroke="#5cd6b8" stroke-width="1.5" stroke-dasharray="4,3"/><text x="560" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="592" y="61" text-anchor="middle" fill="#f2c57c" font-size="15" font-weight="bold" font-family="monospace">5</text><text x="624" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="656" y="61" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="560" y="88" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="592" y="88" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="624" y="88" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="656" y="88" text-anchor="middle" fill="#f2c57c" font-size="15" font-weight="bold" font-family="monospace">2</text><text x="560" y="123" text-anchor="middle" fill="#f2c57c" font-size="15" font-weight="bold" font-family="monospace">9</text><text x="592" y="123" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="624" y="123" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="656" y="123" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="560" y="150" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="592" y="150" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="624" y="150" text-anchor="middle" fill="#f2c57c" font-size="15" font-weight="bold" font-family="monospace">4</text><text x="656" y="150" text-anchor="middle" fill="#b4c0cd" font-size="15" font-family="monospace">0</text><text x="608" y="188" text-anchor="middle" fill="#e9eef4" font-size="15" font-family="sans-serif">sparse 4×4</text></svg><figcaption>SegNet records the 2-bit row-column location of each maximum during $2 \times 2$ pooling and reuses those saved positions to scatter decoder values into a sparse $4 \times 4$ grid before convolution.</figcaption></figure>

To read saved indices backward from any sparse $4 \times 4$ matrix, split it into four $2 \times 2$ blocks and find the non-zero entry in each block. In the diagram above, `5` sits at `(row 0, col 1)` giving `01`, `2` sits at `(1, 1)` giving `11`, `9` sits at `(0, 0)` giving `00`, and `4` sits at `(1, 0)` giving `10`.

{{pyq:6406531422543}}

## U-Net skip connections, Mask R-CNN, and mask metrics

**U-Net** is a symmetric encoder-decoder for dense segmentation. Unlike SegNet, which transfers 2-bit pooling indices, U-Net **concatenates** full high-resolution encoder feature maps onto matching upsampled decoder maps along the channel axis. That preserves fine boundaries alongside context, using more memory than SegNet indices.

**Mask R-CNN** does instance segmentation by adding a parallel mask branch (a small FCN predicting a binary mask per object) to Faster R-CNN's class and box branches. It replaces `RoIPool` with **`RoIAlign`**, using bilinear interpolation without integer rounding so masks align accurately with pixels.

Recent segmentation papers here do not calculate Dice or pixel IoU, but overlap is scored from foreground true positive (`TP`), false positive (`FP`), and false negative (`FN`) pixels:

$$\text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}, \qquad \text{Dice} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}} = \frac{2\,\text{IoU}}{1 + \text{IoU}}$$

For a $3 \times 3$ prediction with $\text{TP} = 3$, $\text{FP} = 1$, and $\text{FN} = 1$, $\text{IoU} = 3/5 = 0.60$ and $\text{Dice} = 6/8 = 0.75$ (matching $2(0.60)/(1 + 0.60)$).

## Segment Anything Model (SAM)

The **Segment Anything Model (SAM)** is a promptable foundation model for segmentation trained on **SA-1B** (over 1 billion masks across 11 million diverse images). Rather than memorizing a fixed list of object classes, SAM learns to carve out whatever object a user indicates.

It has three components:

- **Image encoder:** a heavy Vision Transformer (ViT) running once per image to produce dense embeddings.
- **Prompt encoder:** encodes sparse prompts (points, bounding boxes, text) and dense prompts (coarse masks).
- **Mask decoder:** a lightweight network combining both embeddings to output object masks and confidence scores.

:::key Why SAM matters for annotation
Because SAM trained on a massive, diverse mask dataset with prompt-based segmentation, it shows strong **zero-shot generalization** to unseen objects and domains without retraining. However, it uses heavy compute for its ViT encoder, it is not perfectly accurate, and its masks are **class-agnostic**: SAM draws the boundary, not the semantic class name (even in automatic grid-prompt mode, it relies on prompts and does not output class labels).
:::

{{pyq:6406531422548}}

{{pyq:6406531422549}}

## Do not lose marks here

- **Swapping `(row, col)` in SegNet indices:** bottom-left is `10` (row 1, col 0) and top-right is `01` (row 0, col 1), never reversed.
- **Confusing semantic and instance segmentation:** semantic merges two cars into one `car` mask; instance produces separate masks `car_1` and `car_2`.
- **Dropping spatial dimensions for semantic logits:** before `argmax`, the output is `(C, H, W)` (or `(H, W, C)`), not a single vector of length `C`.
- **Assuming SAM classifies objects or needs no compute:** SAM returns class-agnostic masks guided by prompts and relies on a heavy ViT image encoder.
- **Stopping early on assertion-reason questions:** verify both statements individually and check whether Statement 2 actually causes Statement 1.
- **Confusing Dice and pixel IoU denominators:** IoU counts overlaps once ($\text{TP} + \text{FP} + \text{FN}$); Dice counts overlaps twice ($2\,\text{TP} + \text{FP} + \text{FN}$), so Dice is always at least IoU.

## Two-minute recap

- Semantic segmentation outputs `(C, H, W)` logits before `argmax` and merges same-class objects; instance segmentation separates individual objects; panoptic labels both "things" and "stuff".
- FCN replaces dense layers with $1 \times 1$ convolutions to preserve spatial grids before upsampling.
- Transposed convolution size is $(H_{\text{in}} - 1)S - 2P + K + O_P$.
- SegNet saves 2-bit `(row, col)` max-pool indices and places decoder values back into sparse blocks before convolution.
- U-Net concatenates full high-resolution encoder feature maps to decoder maps along the channel axis; Mask R-CNN adds a parallel mask FCN branch and uses `RoIAlign`.
- Pixel IoU is $\text{TP} / (\text{TP} + \text{FP} + \text{FN})$ and Dice is $2\,\text{TP} / (2\,\text{TP} + \text{FP} + \text{FN})$.
- SAM uses an image encoder, a prompt encoder (points, boxes, masks, text), and a mask decoder; SA-1B prompt-based training gives it zero-shot, class-agnostic segmentation.

## Key terms

- **Semantic segmentation**: Predicting one class label for every pixel without separating individual object instances of the same class.
- **Instance segmentation**: Detecting each individual countable object and predicting a separate pixel mask for it.
- **Panoptic segmentation**: Unifying semantic segmentation of background "stuff" with instance segmentation of countable "things" at every pixel.
- **Fully Convolutional Network (FCN)**: A segmentation network that replaces fully connected layers with convolutions to produce dense spatial predictions.
- **Transposed convolution**: A learnable upsampling layer whose output size is $(H_{\text{in}} - 1)S - 2P + K + O_P$.
- **Max-unpooling**: Placing pooled decoder values back at saved encoder max-pool indices and filling remaining positions with zero.
- **SegNet**: An encoder-decoder segmentation architecture that transfers compact 2-bit max-pool indices instead of full feature maps.
- **U-Net**: A symmetric encoder-decoder network that concatenates encoder feature maps with upsampled decoder maps via skip connections.
- **Mask R-CNN**: An instance segmentation model that adds a parallel mask branch and `RoIAlign` to Faster R-CNN.
- **Dice score**: A mask overlap metric equal to $2\,\text{TP} / (2\,\text{TP} + \text{FP} + \text{FN})$.
- **Segment Anything Model (SAM)**: A promptable foundation model trained on SA-1B for zero-shot, class-agnostic image segmentation.
- **Zero-shot generalization**: Performing well on object categories or visual domains not explicitly seen during task-specific training.
