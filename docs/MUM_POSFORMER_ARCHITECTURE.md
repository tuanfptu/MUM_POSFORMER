# Upgraded MuM-PosFormer Architecture (Multi-task Training)

This document specifies the architecture of the proposed **MuM-PosFormer** model, showing how the auxiliary tasks are connected during training, and how they are handled during inference.

---

## 1. Multi-Task Training Architecture (Huấn luyện Đa nhiệm)

During training, the model uses a shared backbone and branches out into four objective heads:
1. **Main LaTeX Decoder**: Autoregressively predicts standard LaTeX sequences.
2. **Masked Token Head (MLM)**: Reconstructs randomly masked LaTeX input tokens.
3. **Symbol-Count Heads**: Predicts symbol count statistics directly from pooled visual features.
4. **PosDecoder**: Predicts LaTeX syntax tree depth and positioning layouts.

```mermaid
graph TD
    InputImage["Input Image [B, 1, H, W]"] --> Encoder["DenseNet Visual Encoder"]
    Encoder --> VisionFeatures["Visual Features [2B, H_feat * W_feat, 256]"]
    
    %% Target path with MLM masking
    TargetTokens["LaTeX Targets [2B, L]"] --> Masking["MLM Masking (15%)"]
    Masking --> Embeddings["Token Embeddings + Mask Embeddings [2B, L, 256]"]
    
    %% Heads
    VisionFeatures --> MainDecoder["Main LaTeX Decoder"]
    Embeddings --> MainDecoder
    
    MainDecoder --> L_latex["Main Loss (L_latex)"]
    MainDecoder --> L_mask["Masked Token Loss (L_mask)"]
    
    VisionFeatures --> GlobalPooling["Global Avg Pooling [2B, 256]"]
    GlobalPooling --> SymbolCountHead["Symbol Frequency Head (MLP)"]
    GlobalPooling --> TotalLengthHead["Total Length Head (MLP)"]
    SymbolCountHead --> L_count["Symbol Count Loss (L_count)"]
    TotalLengthHead --> L_count
    
    VisionFeatures --> PosDecoder["PosDecoder (Multi-task Head)"]
    PosTargets["Position Targets [2B, L, 5]"] --> PosDecoder
    PosDecoder --> L_tree["Tree/Structure Loss (L_tree)"]
    
    %% Total Loss Combined
    L_latex --> TotalLoss["Total Loss: L = L_latex + lambda_mask*L_mask + lambda_count*L_count + lambda_tree*L_tree"]
    L_mask --> TotalLoss
    L_count --> TotalLoss
    L_tree --> TotalLoss
```

---

## 2. Inference Architecture (Chạy dự đoán thực tế)

During inference (test time), all auxiliary heads and masking layers are **pruned (loại bỏ hoàn toàn)**. The model reverts back to a standard Encoder-Decoder pipeline. 

```mermaid
graph TD
    InputImage["Input Image [1, 1, H, W]"] --> Encoder["DenseNet Visual Encoder"]
    Encoder --> VisionFeatures["Visual Features [1, H_feat * W_feat, 256]"]
    VisionFeatures --> Decoder["Main LaTeX Decoder"]
    Decoder --> PredictedLaTeX["Predicted LaTeX String"]
```

### Why this is a major strength for your Capstone defense:
- **Zero Latency Overhead**: Since the auxiliary heads (MLM, Symbol Count, Tree) are only used during training, the model does not become larger or slower at test time.
- **Improved Representations**: The encoder and decoder learn richer, structurally aware features *during training* due to the auxiliary gradients, leading to a higher ExpRate during inference using the exact same baseline computation footprint.
- **Error-Driven Training**: The Error-Weighted loss ensures the model focuses on historically difficult samples during training without adding any parameters or modifications to the model architecture.
