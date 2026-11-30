# Papers

All PDFs are open-access copies (arXiv, ACL Anthology, author site), downloaded 2026-11-30. Copyright stays with the authors and publishers.

## 1_rule_based: rule-based spelling correction
| File | Paper | Why it's here |
|---|---|---|
| Flores_Radev_2022_… | *Look Ma, Only 400 Samples!* N-Gram Rule Generation for Spelling Normalization (SustaiNLP 2022), [arXiv 2210.02675](https://arxiv.org/abs/2210.02675) | Automatic rule extraction + Damerau-Levenshtein; revisits Mangu & Brill (1997) rule learning |
| Brill_Moore_2000_… | *An Improved Error Model for Noisy Channel Spelling Correction* (ACL 2000), [P00-1037](https://aclanthology.org/P00-1037/) | Learns string-to-string edit rules (α→β), e.g. "ant"→"ent" |
| Kernighan_Church_Gale_1990_… | *A Spelling Correction Program Based on a Noisy Channel Model* (COLING 1990), [C90-2036](https://aclanthology.org/C90-2036/) | Classic baseline: single-edit candidates + confusion matrices |
| Cucerzan_Brill_2004_… | *Spelling Correction as an Iterative Process…* (EMNLP 2004), [W04-3238](https://aclanthology.org/W04-3238/) | Query-log based iterative correction |
| Soo_JASIST_… | *On Searching Misspelled Collections* (Soo, Georgetown) | Shows simple unsupervised rule-based correction works well |

Not included (no legal free PDF): Mangu & Brill 1997 *Automatic Rule Acquisition for Spelling Correction* (ICML), Damerau 1964, Kukich 1992 survey.

## 2_minimal_edit: minimal-edit spelling / error correction
| File | Paper |
|---|---|
| Staruch_2025_… | *Adapting LLMs for Minimal-edit Grammatical Error Correction* (BEA 2025), [arXiv 2506.13148](https://arxiv.org/abs/2506.13148) |
| 2026_Larger_Context_… | *Larger Context Window, Fewer Overcorrections: Prompts & Batching for Minimal-Edit GEC*, [arXiv 2609.10810](https://arxiv.org/abs/2609.10810) |
| Sakaguchi_2016_… | *Reassessing the Goals of GEC: Fluency Instead of Grammaticality* (TACL 2016), defines minimal vs fluency edits |
| Flor_2019_… | *A Benchmark Corpus of English Misspellings and a Minimally-supervised Model for Spelling Correction* (BEA 2019) |
| 2020_Context_Aware_… | *Context-aware Stand-alone Neural Spelling Correction*, [arXiv 2011.06642](https://arxiv.org/abs/2011.06642) (token-level, no insert/delete) |
| 2021_Misspelling_… | *Misspelling Correction with Pre-trained Contextual LM*, [arXiv 2101.03204](https://arxiv.org/abs/2101.03204) (BERT + edit distance) |
| 2024_Misspelling_… | *A Comprehensive Approach to Misspelling Correction with BERT and Levenshtein Distance*, [arXiv 2407.17383](https://arxiv.org/abs/2407.17383) |

## 3_noising_corpus: strategies for noising a clean corpus (synthetic training data)
| File | Paper | Noising strategy |
|---|---|---|
| Jayanthi_2020_NeuSpell | *NeuSpell* (EMNLP 2020 demo), [arXiv 2010.11085](https://arxiv.org/abs/2010.11085) | RANDOM / WORD / PROB (runnable in [`projects/3_NeuSpell_noising`](../projects/3_NeuSpell_noising/)) |
| Martynov_2023_SAGE | *Generative Spelling Correction via Natural Errors Emulation*, [arXiv 2308.09435](https://arxiv.org/abs/2308.09435) | Statistic-based corruption: learn the error distribution from real text, reapply it |
| 2021_Spelling_Correction_Denoising_Transformer | Kuznetsov, [arXiv 2105.05977](https://arxiv.org/abs/2105.05977) | Artificial typos that mimic human error patterns |
| Xie_2018_Noising_Denoising | *Noising and Denoising Natural Language* (NAACL 2018) | Back-translation noising with beam-search variants |
| Grundkiewicz_2019_… | *Neural GEC with Unsupervised Pre-training on Synthetic Data* (BEA 2019) | Spellchecker (Aspell) confusion sets to corrupt text |
| Stahlberg_Kumar_2021_… | *Synthetic Data Generation with Tagged Corruption Models* (BEA 2021) | Error-type-tagged corruption model |
| Htut_Tetreault_2019_… | *The Unbearable Weight of Generating Artificial Errors for GEC*, [arXiv 1907.08889](https://arxiv.org/abs/1907.08889) | Comparison of artificial-error methods |
| Karpukhin_2019_… | *Training on Synthetic Noise Improves Robustness to Natural Noise in MT*, [arXiv 1902.01509](https://arxiv.org/abs/1902.01509) | Char insert/delete/swap/keyboard noise; deletions most useful |

Soft-Masked BERT (in `projects/2_Soft-Masked_BERT`) also describes a noising recipe for Chinese: replace 15% of characters, 80% with homophones and 20% with random characters.
