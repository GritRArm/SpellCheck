# NeuSpell corpus noising: RANDOM / WORD / PROB / PROB+WORD

Builds **noisy → clean sentence pairs** for training an autocorrect / spelling-correction model from any clean text.

- Method: NeuSpell (Jayanthi, Pruthi & Neubig, EMNLP 2020 demo), §3 "Synthetic Training Datasets". Paper: [`papers/3_noising_corpus/Jayanthi_2020_NeuSpell_Toolkit_Noising_Strategies.pdf`](../../papers/3_noising_corpus/Jayanthi_2020_NeuSpell_Toolkit_Noising_Strategies.pdf)
- Code: snapshot of [neuspell/neuspell](https://github.com/neuspell/neuspell) (MIT) in `code/neuspell/`
  - Noising algorithms: `code/neuspell/neuspell/noising/`
  - Resource files, already included: `code/neuspell/data/noising_resources/`
- `make_noisy_corpus.py` is a small runner that loads only the 3 noising modules, so you don't need torch or transformers.
- In the paper: 1.6M sentences from the One Billion Word benchmark, with **~20% of tokens noised**.

## Quick start (Linux / macOS / Windows, Python 3.10+)
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate     Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -I make_noisy_corpus.py --input sample/clean.txt --out_dir corpus_out
# options: --methods random word prob prob+word   --word_prob 0.2   --seed 11690
```
- **Input:** one sentence per line, with punctuation as its own token (`rain .`, not `rain.`)
- **Output:** `corpus_out/<method>.noisy.txt` (model input) and `<method>.clean.txt` (target), aligned line by line
- **First run:** unpacks the PROB statistics from `.json.gz` (6 MB) to `.json` (76 MB). This file is git-ignored.
- **Windows:** the runner forces UTF-8 when NeuSpell reads its tables. NeuSpell's own code uses the OS default, which on Windows (cp1252) breaks on the WORD table's non-ASCII lines. If you call `neuspell.noising` directly instead, set `PYTHONUTF8=1`.
- **Example:** `sample/clean.txt` → `sample/out/` (each method noised 19–23% of tokens)

## The algorithms
| Strategy | Code | How it works | Resources |
|---|---|---|---|
| **RANDOM** | `crn_utils.py` | For each word, pick one of: swap two neighbouring chars / drop a char / add a random letter / replace with a **QWERTY keyboard neighbour** (p = 0.1 each), or leave it unchanged (p = 0.6). Only internal characters change; the first and last letters stay. | none |
| **WORD** | `wrn_utils.py` | A lookup table of **109K real misspellings for ~17–18K common words** (Wikipedia, Birkbeck, Norvig, EFCamDat). A word in the table is replaced by a random one of its misspellings. The replacement probability is auto-scaled so about `word_prob` (20%) of *all* tokens get noised. | `en-word-replacement-noise/` (2 MB) |
| **PROB** | `pcrn_utils.py` | Character confusion statistics from **20M real (correct, misspelt) word pairs from search-engine logs** (Piktus et al. 2019). Each character's replacement is sampled given 0–3 chars of left context, with back-off weights 0.025 / 0.05 / 0.2 / 0.7. Chars per word changed: ≤3 letters → 0–1, 4–6 → 0–2, 7+ → 0–4. Also a **10% chance of a homophone swap** (their ↔ there). | `en-probchar-replacement-noise/` (6 MB gz + homophones.txt) |
| **PROB+WORD** | — | The PROB set and the WORD set concatenated (2× the pairs). This was NeuSpell's best training data. | both |

### Where the code differs from the paper text
- RANDOM: the paper says "replace with a random letter", but the code uses a **keyboard neighbour**. The minimum length also varies by edit (swap > 3, drop ≥ 5, add/key ≥ 3 chars).
- WORD: the paper says p = 0.3 per word in the table, but the code sets p automatically to reach 20% of all tokens.

### Language
WORD and PROB are **English only**, because their tables are English. RANDOM works for any Latin-alphabet language.

## Example (`sample/out`)
```
clean : The government should guarantee that every student receives a good education .
RANDOM: The governmehnt snould guarantee that eery student receives a good educagion .
WORD  : The govermennt should guarantee that everrt student receives a good education .
PROB  : The gooernmet hould guarantee that every student recuives a gtod edaction .
```
