# Soft-Masked BERT — Spelling Error Correction with Soft-Masked BERT

Zhang, Huang, Liu, Li (ByteDance AI Lab) — ACL 2020, pp. 882–890
- ACL Anthology: https://aclanthology.org/2020.acl-main.82/
- arXiv: https://arxiv.org/abs/2005.07421
- **The authors never released official code.** `code/` holds the community implementations listed below.

## Architecture
x → embeddings e_i (word + position + segment)

1. **Detection network:** a Bi-GRU (hidden size 256) over the embeddings
   p_i = σ(W·h_i^d + b), the probability that character i is wrong
2. **Soft masking**, the key idea:
   e'_i = p_i · e_mask + (1 − p_i) · e_i
   This is a weighted mix of the [MASK] embedding and the real embedding.
   Unlike a hard 0/1 mask, it is differentiable, so the detector and corrector train end to end.
3. **Correction network:** BERT (12 layers) over e'_i
   - Residual connection: h'_i = h_i^c + e_i
   - softmax over the vocabulary for each position
4. **Loss:** L = λ·L_c + (1 − λ)·L_d. Best λ = **0.8**, the same weighting later reused by Bi-DCSpell.

## Training data: corpus noising strategy (relevant to `3_noising_corpus`)
- About 5M news titles crawled from a Chinese news app
- **15% of characters replaced**: 80% with a **homophone** from a confusion table, 20% with a **random character**
  - Reason: about 80% of real Chinese spelling errors are homophones, because people type with Pinyin
- On SIGHAN: fine-tune on the 5M synthetic set first, then on SIGHAN train
- Settings: Adam, lr 2e-5 (constant), batch 320

## Results (sentence level, Table 2)
| Test set | Detection F1 | Correction F1 | vs BERT-Finetune (corr. F1) |
|---|---|---|---|
| SIGHAN15 | 73.5 | **66.4** | 64.9 |
| News Title (new, 15,730 texts) | 64.8 | **55.2** | 53.8 |
More synthetic data helps steadily: correction F1 rises from 37.6 (500k examples) to 55.2 (5M) (Table 3).

## Code (`code/`): unofficial, downloaded but NOT run
| Folder | Repo | License | Notes |
|---|---|---|---|
| BertBasedCorrectionModels | gitabtion/BertBasedCorrectionModels (276★, updated 2025-02) | Apache-2.0 | **Recommended.** Maintained successor of SoftMaskedBert-PyTorch. Also includes BERT4CSC and MacBERT4CSC. Config `configs/csc/train_SoftMaskedBert.yml`, run with `python tools/train_csc.py --config_file csc/train_SoftMaskedBert.yml`. Model code: `bbcm/modeling/csc/modeling_soft_masked_bert.py` (checked: Bi-GRU detector, soft mask, residual, BCE+CE). The README reports SIGHAN15 correction F1 0.906, but that figure isn't comparable with the paper's 66.4. Pretrained checkpoints are only on Baidu Pan. |
| SoftMaskedBert-PyTorch | gitabtion/SoftMaskedBert-PyTorch (94★) | MIT | Older version of the repo above |
| *(not included)* | [hiyoung123/SoftMaskedBert](https://github.com/hiyoung123/SoftMaskedBert) (254★, 2020) | none | Most-starred early reproduction. It has no license, so it is linked here rather than copied. |
Each folder in `code/` is a snapshot of the upstream repo (latest commit, 2026-11-30), with its LICENSE kept.
A packaged option is `shibing624/pycorrector` (Apache-2.0, 6.5k★), a big Chinese correction toolkit that includes MacBERT/Soft-Masked-style models.

## Running BertBasedCorrectionModels (Windows or Linux)
- Its `requirements.txt` pins **old versions**: torch 1.7.0, pytorch-lightning 1.1.2, transformers 4.1.1, tokenizers 0.9.4. torch 1.7.0 only has wheels for **Python 3.6–3.8**, so make a Python 3.8 env (e.g. `conda create -n smb python=3.8`).
  Installing it on a new Python version fails.
- Training realistically needs an **NVIDIA GPU + CUDA**. On CPU it is very slow.
- `configs/csc/train_SoftMaskedBert.yml` sets `GPU_IDS: [1]`, meaning the *second* GPU. With one GPU, change it to `[0]`.
- `tools/train_csc.sh` is a bash script. On Windows, run the Python line inside it directly:
  `python tools/train_csc.py --config_file csc/train_SoftMaskedBert.yml`
- OpenCC is only used to prepare the data (Traditional → Simplified Chinese).
