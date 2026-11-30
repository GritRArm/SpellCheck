# SpellCheck

Research collection for **spelling correction / autocorrect**: papers on the main approaches, plus three reference projects. One of them is a working pipeline that builds a synthetic training corpus.

## Contents
```
SpellCheck/
├── papers/                        20 papers, indexed in papers/README.md
│   ├── 1_rule_based/              rule-based & noisy-channel spelling correction
│   ├── 2_minimal_edit/            minimal-edit spelling / grammatical error correction
│   └── 3_noising_corpus/          algorithms for noising a clean corpus (synthetic data)
└── projects/
    ├── 1_Bi-DCSpell/              detector + corrector with bi-directional interaction (paper + notes)
    ├── 2_Soft-Masked_BERT/        detector → soft-masking → BERT corrector (paper + notes + code)
    └── 3_NeuSpell_noising/        RANDOM / WORD / PROB corpus noising (working pipeline)
```

## Projects at a glance
| Project | Idea | Code | Runs on |
|---|---|---|---|
| [Bi-DCSpell](projects/1_Bi-DCSpell/) (EMNLP Findings 2024) | Separate **detection encoder** and **BERT correction encoder**, joined by an **interactive learning module** (two-way cross-attention + learnable gates + shared FFN). Loss 0.8·L_corr + 0.2·L_det | None: the authors' repo is empty. The README has every equation and setting needed to implement it. | — |
| [Soft-Masked BERT](projects/2_Soft-Masked_BERT/) (ACL 2020) | Bi-GRU detector gives p(error), then input = p·[MASK] + (1−p)·embedding, then BERT corrector + residual. Loss 0.8·L_corr + 0.2·L_det | Unofficial implementations: `BertBasedCorrectionModels` (Apache-2.0, recommended) and `SoftMaskedBert-PyTorch` (MIT) | Python 3.8 + torch 1.7, NVIDIA GPU (Windows or Linux) |
| [NeuSpell noising](projects/3_NeuSpell_noising/) (EMNLP 2020) | Make noisy→clean pairs: **RANDOM** char edits, **WORD** real-misspelling lookup, **PROB** context-aware confusion stats, **PROB+WORD** | NeuSpell (MIT) + `make_noisy_corpus.py` runner, tested | Python 3.10+, numpy + tqdm, any OS, no GPU |

## Quick start: build a noisy training corpus
```bash
cd projects/3_NeuSpell_noising
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -I make_noisy_corpus.py --input sample/clean.txt --out_dir corpus_out
```

## Licences
- Third-party code keeps its own licence: `projects/2_Soft-Masked_BERT/code/*/LICENSE` and `projects/3_NeuSpell_noising/code/neuspell/LICENSE`.
- Papers are copyright of their authors and publishers. They are included here as open-access copies for study.
