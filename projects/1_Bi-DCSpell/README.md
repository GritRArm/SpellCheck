# Bi-DCSpell — Bi-directional Detector-Corrector Interactive Framework for Chinese Spelling Check

Wu, Zhang, Xuan, Song — Findings of EMNLP 2024, pp. 3974–3984
- ACL Anthology: https://aclanthology.org/2024.findings-emnlp.229/
- arXiv: https://arxiv.org/abs/2406.01879
- Official code: https://github.com/haiming-wu/bi-spell. **The repo is EMPTY**: 1 commit (2024-09-24) with only a README.
  No third-party implementation found on GitHub (checked 2026-11-30), so this folder has the paper and notes only.

## Architecture (paper §3.2, Fig. 2, p. 3977)
Input x (Chinese characters) → shared Word + Position Embedding → X

### 1. Encoder module: two separate encoders
- Detection encoder  H_r^D = Encoder_D(X)  → 2 transformer layers, initialised from the **bottom 2 layers** of the PLM
- Correction encoder H_r^C = Encoder_C(X)  → full 12-layer BERT (Chinese-BERT-wwm or ChineseBERT), hidden 768, 12 heads
- Both outputs have size n × d_h

### 2. Interactive learning module: N stacked bi-directional interaction layers (Transformer-like)
Each layer i takes H_{i-1}^D, H_{i-1}^C (H_0 = H_r) and has:
- **Detection cross-attention** (eq. 5): Q from H_{i-1}^D; K, V from H_{i-1}^C
  H̃_is^D = softmax(Q^D K^Dᵀ / √d_K) V^D        → detection learns from correction features
- **Correction cross-attention** (eq. 6): Q from H_{i-1}^C; K, V from H_{i-1}^D
  H̃_is^C = softmax(Q^C K^Cᵀ / √d_K) V^C        → correction learns error positions from detection features
- **Learnable control gates** (eq. 7), which control how much interaction to allow for each example:
  α = σ(W^D [H̃_is^D, H_{i-1}^D] + b^D);  H_is^D' = LN(α ⊙ H̃_is^D + (1−α) ⊙ H_{i-1}^D)
  β = σ(W^C [H̃_is^C, H_{i-1}^C] + b^C);  H_is^C' = LN(β ⊙ H̃_is^C + (1−β) ⊙ H_{i-1}^C)
- **Shared feed-forward network** (eq. 8): H^DC = H_is^D' ⊕ H_is^C' (concatenation)
  H^DC' = W2 · ReLU(W1 · H^DC + b1) + b2
- **Residual + norm** (eq. 9): H_i^D = LN(H_is^D' + H^DC'),  H_i^C = LN(H_is^C' + H^DC')
The paper tests N from 1 to 8 (Fig. 4); the F1 scores fluctuate as N changes.

### 3. Classifier layer (eq. 10)
- Detection:  ŷ^D = softmax(W_D h^D + b_D)   → binary, 0 = correct / 1 = misspelled
- Correction: ŷ^C = softmax(W_C h^C + b_C)   → over the vocabulary V

### 4. Training (eq. 11)
L = λ·L_C + (1−λ)·L_D (cross-entropy for both). **λ = 0.8** is best (Fig. 5).

## Setup (§4–5)
- Train: SIGHAN13/14/15 train (~10k samples) + Wang271K synthetic set (271,009 samples, Wang et al. 2018)
- Test: SIGHAN13, 14, 15. Traditional → Simplified Chinese with OpenCC
- Metrics: sentence-level P / R / F1 for detection and correction
- AdamW, lr 5e-5, batch 32, max 20 epochs, ~10 h on 1× RTX A6000 (48 GB)
- Gains: +3.0% correction F1 vs interaction-free (C-only), +1.8% vs one-directional (D2C)
