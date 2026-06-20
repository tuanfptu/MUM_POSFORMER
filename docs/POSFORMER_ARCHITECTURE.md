# PosFormer Baseline Model Architecture

This document describes the detailed architecture, tensor shapes, and layer configurations of the baseline **PosFormer** model used in this Capstone project. You can use these specifications and diagrams directly in your report and slides.

---

## 1. High-Level Pipeline

```mermaid
graph TD
    Input["Input Image [B, 1, H, W]"] --> Encoder["DenseNet Encoder"]
    Encoder --> VisionFeatures["Visual Features [B, H_feat * W_feat, 256]"]
    
    VisionFeatures --> DecoderL2R["LaTeX Decoder"]
    TargetTokens["LaTeX Targets [2B, L]"] --> DecoderL2R
    DecoderL2R --> LaTeXPredictions["LaTeX Predictions [2B, L, 113]"]
    
    VisionFeatures --> PosDecoder["PosDecoder (Multi-task Head)"]
    PosTargets["Position Targets [2B, L, 5]"] --> PosDecoder
    PosDecoder --> LayerPredictions["Layer predictions [2B, L, 5]"]
    PosDecoder --> RelationPredictions["Relation predictions [2B, L, 6]"]
```

---

## 2. Encoder Specification

The encoder uses a modified **DenseNet-B** backbone to extract visual features, projects them to `d_model` dimensions, and adds 2D normalized sinusoidal positional encodings.

### Block-by-Block Architecture

| Stage | Layer / Block Type | Kernel / Stride | Output Shape (channels, height, width) | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | Image Input | - | `[B, 1, H, W]` | Grayscale formula image |
| **Stem** | Conv2d | `7x7`, stride 2, pad 3 | `[B, 48, H/2, W/2]` | Initial convolution (`2 * growth_rate`) |
| | BatchNorm2d + ReLU | - | `[B, 48, H/2, W/2]` | Normalization & Activation |
| | MaxPool2d | `2x2`, stride 2 | `[B, 48, H/4, W/4]` | Downsampling |
| **Block 1** | DenseBlock 1 | 16 Bottlenecks | `[B, 432, H/4, W/4]` | Concatenates outputs: $48 + 16 \times 24 = 432$ channels |
| | Transition 1 | `1x1` Conv, `2x2` AvgPool | `[B, 216, H/8, W/8]` | Channel reduction ($432 \times 0.5 = 216$) & Downsampling |
| **Block 2** | DenseBlock 2 | 16 Bottlenecks | `[B, 600, H/8, W/8]` | Concatenates outputs: $216 + 16 \times 24 = 600$ channels |
| | Transition 2 | `1x1` Conv, `2x2` AvgPool | `[B, 300, H/16, W/16]` | Channel reduction ($600 \times 0.5 = 300$) & Downsampling |
| **Block 3** | DenseBlock 3 | 16 Bottlenecks | `[B, 684, H/16, W/16]` | Concatenates outputs: $300 + 16 \times 24 = 684$ channels |
| | BatchNorm2d + ReLU | - | `[B, 684, H/16, W/16]` | Final backbone normalization |
| **Proj** | Conv2d (1x1) | `1x1` | `[B, 256, H/16, W/16]` | Projects backbone channels to `d_model` (256) |
| **PosEnc** | ImgPosEnc (2D) | Sinusoidal 2D | `[B, 256, H/16, W/16]` | Normalized 2D position embeddings |
| **Output** | LayerNorm & Flat | - | `[B, (H/16) * (W/16), 256]` | Flattened spatial dimensions for Transformer |

*Note: `growth_rate` is set to `24`, and `num_layers` (number of bottleneck blocks per DenseBlock) is set to `16`.*

---

## 3. Decoder Specification (LaTeX Generation)

The decoder is a **Transformer Decoder** augmented with an **Attention Refinement Module (ARM)** which maintains cross-coverage and self-coverage vectors to eliminate duplicate and skipped LaTeX tokens.

* **Vocabulary Size**: 113 tokens (includes special tokens `<pad>`, `<sos>`, `<eos>`).
* **Sequence Length ($L$)**: Up to 200 tokens.

### Decoder Internal Flow

1. **Embedding Layer**:
   - `nn.Embedding(113, 256)` -> transforms target token indices `[2B, L]` into embedding vectors `[2B, L, 256]`.
   - `nn.LayerNorm(256)` applied on embeddings.
2. **WordPosEnc**:
   - Sinusoidal 1D positional encoding added to word embeddings -> `[2B, L, 256]`.
3. **Transformer Decoder** (3 layers):
   - **Self-Attention**: Uses causal mask (triangular upper mask) to ensure token at $t$ only attends to tokens $0 \dots t-1$.
   - **Cross-Attention with ARM**:
     - Attends to visual features of shape `[(H/16)*(W/16), 2B, 256]`.
     - **ARM Coverage**: Uses coverage histories to compute self-coverage (penalizes attending to already-attended decoder steps) and cross-coverage (penalizes attending to already-translated image regions).
   - **Feedforward Network**: Linear projection to $1024$ dimensions, ReLU, and project back to $256$.
4. **Projection Layer**:
   - `nn.Linear(256, 113)` projects back to vocabulary distribution -> `[2B, L, 113]`.

---

## 4. PosDecoder Specification (Tree Structure Supervision)

To enforce structural awareness (subscripts, superscripts, fractions, square roots), PosFormer runs a parallel decoder named **PosDecoder** during training. It does not predict text tokens; instead, it predicts **nesting depths** and **structural layout positions**.

### Target Labels
For a LaTeX sequence, the multi-label builder generates two types of structural targets:
- **Layer Number (`layer_num`)**: The nesting depth of the symbol (e.g., $0$ for baseline, $1$ for subscript, $2$ for subscript-of-subscript). Maximum class value is $5$.
- **Final Position (`final_pos`)**: The layout role of the symbol ($0$: Pad, $1$: SOS, $2$: EOS, $3$: Normal, $4$: Superscript/Numerator, $5$: Subscript/Denominator). Maximum class value is $6$.

### PosDecoder Architecture

1. **Position Embedding**:
   - Takes multi-label matrix `pos_tgt` of shape `[2B, L, 5]`.
   - Projects to `d_model` via a Linear layer: `nn.Linear(5, 256) -> nn.GELU() -> nn.LayerNorm(256)`.
2. **WordPosEnc**:
   - Adds sinusoidal 1D position encodings -> `[2B, L, 256]`.
3. **Transformer Decoder** (3 layers):
   - Decodes structural layouts using visual features.
4. **Output Heads**:
   - **Layer Number Head**: `nn.Linear(256, 128) -> nn.ReLU() -> nn.Linear(128, 5)` -> outputs `[2B, L, 5]`.
   - **Final Position Head**: `nn.Linear(256, 128) -> nn.ReLU() -> nn.Linear(128, 6)` -> outputs `[2B, L, 6]`.
