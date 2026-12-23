# MLSP: Text Reuse Detection in Historical Newspapers

Noah Gounet & Noan Kercoff. This project compares Word TF-IDF, Character TF-IDF and a multilingual Sentence Transformer for detecting text reuse in Swiss and Luxembourg newspapers from the [Impresso](https://impresso-project.ch) corpus.

## The notebooks

Run them in this order. Each notebook reads the files saved by the previous ones, so you can start at any notebook as long as its inputs are in the project folder.

| # | Notebook | What it does | Needs | Produces |
|---|---|---|---|---|
| 01 | `01_data_retrieval.ipynb` | Downloads French text-reuse clusters from Impresso and builds 282 anchor/positive/negative triplets from 96 clusters | Impresso token | `baseline_triplets.csv` |
| 02 | `02_baseline_evaluation.ipynb` | Evaluates the 3 methods with random negatives | 01 | `baseline_results.csv` |
| 03 | `03_hard_negatives.ipynb` | Adds hard negatives chosen with Character TF-IDF, evaluates the methods on them, analyses errors and compares with the baseline | 01, 02 | `candidate_passage_pool.csv`, `hard_negative_*.csv`, comparison files |
| 04 | `04_fair_evaluation.ipynb` | Fair evaluation: neutral negative selectors, false-negative review, retrieval metrics (Recall@k, MRR, MAP) and classification metrics (PR-AUC, ROC-AUC, F1) | 01, 03 (Impresso token optional) | `impresso_fair_evaluation/` |
| 05 | `05_ocr_robustness.ipynb` | OCR-noise robustness: adds synthetic OCR errors (6 types, 0–30 % of characters) to the queries, searches the clean pool, and measures MAP, Recall@k, PR-AUC and threshold drift per method; also compares methods by real OCR quality | 03, 04 (Impresso token optional) | `impresso_ocr_robustness/` |
| 06 | `06_multilingual.ipynb` | Multilingual evaluation (based on Noan's `05_multilingual_ocr`): detects the language of each passage, evaluates the full pool by query group (fr, de, cross-lingual), cross-lingual retrieval fr↔de in the full pool, a digit ablation, a manual review sheet for the historical fr–de pairs, and a controlled French→German machine-translation test | 03, 04 (no Impresso token; internet for the translation model) | `impresso_multilingual/` |
| 07 | `07_prototype_evaluation.ipynb` | Detection prototype on 89 complete articles never used before: 65-word windows, article ranking, thresholds chosen on validation articles, test on 46 held-out articles, localisation of the reused passage, error analysis | 01–04 outputs (Impresso token only if `impresso_prototype/fresh_v1/` is missing) | `impresso_prototype/` |
| 08 | `08_feedback_analyses.ipynb` | Answers to the presentation feedback: paired significance test char vs word, real OCR noise measured on aligned copies and a noise generator calibrated on it, inspection of Sentence Transformer false positives and Passim-missed reuse, German vs French profile, historically adapted Impresso model (histlux), sliding windows, and fine-tuning MiniLM on Impresso pairs (2-fold, with OCR-noise augmentation) | 04, 06 (optional) | `impresso_feedback/` |

## Quick start

All input data is already in this repository, so **no Impresso account is needed** and you can start at any notebook from 02 to 08.

**On your computer**

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                                     # start it from the repository folder
```

Keep the notebooks next to the `impresso_*` folders: outside Colab they look for the data in the current directory. The models are downloaded from Hugging Face on the first run. A GPU is useful for 05, 06 and 08.

**On Google Colab**

1. Copy the content of this repository to **`MyDrive/projet_MLSP`** in your Google Drive.
2. Open a notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all* and allow access to Google Drive.

## Which notebook gives which result of the report

| Report | Notebook |
|---|---|
| Triplet accuracy with random and hard negatives (Sec. 4.2) | 02, 03 |
| Table 1, fair benchmark | 04 |
| Figure 1, OCR noise | 05 (fine-tuned MiniLM and histlux: 08) |
| Table 2, real OCR noise; label check (Sec. 4.2) | 08 |
| Table 3, cross-lingual | 06 |
| Table 4, domain adaptation and fine-tuning | 08 |
| Table 5, prototype on complete articles | 07 |

## Folder layout

```
├── 01_data_retrieval.ipynb … 08_feedback_analyses.ipynb
├── requirements.txt
├── impresso_experiment_results/     # data and outputs of 01–03
│   ├── baseline_triplets.csv        # needed by 02, 03, 04
│   ├── baseline_results.csv         # needed by 03
│   ├── candidate_passage_pool.csv   # needed by 04–08
│   └── ...
├── impresso_fair_evaluation/        # data and outputs of 04
│   ├── extra_passage_pool.csv       # needed by 04–08
│   └── ...
├── impresso_multilingual/           # outputs of 06
│   └── translation_cache.csv        # OPUS-MT translations, reused on re-runs
├── impresso_prototype/fresh_v1/     # the 89 articles and annotations used by 07
├── report/                          # LaTeX source and PDF
└── presentation/                    # slides
```

Notebooks 05, 06, 07 and 08 write their results to `impresso_ocr_robustness/`, `impresso_multilingual/`, `impresso_prototype/` and `impresso_feedback/`. To use another location, change `PROJECT_DIR` in the **0. Setup** cell.

## Impresso access

Only notebook 01, Section 2 of notebook 04 (the extra distractor passages), a new sample in notebook 07 and, optionally, Section 8 of notebook 05 (OCR quality scores) call the Impresso API. The newspaper texts come from [Impresso](https://impresso-project.ch) and remain subject to its terms of use.

- `connect()` asks for your token, which you can get at <https://impresso-project.ch/datalab/token>. **Never paste the token into a cell.** It would be saved inside the notebook and shared with it.
- In notebook 05, `RUN_IMPRESSO_OCR_QUALITY` is `False` by default. Set it to `True` to fetch the Impresso OCR quality score of each article for Section 8 (about 15–20 minutes, resumable). Without it, a lexical proxy is used.
- In notebook 04, `RUN_IMPRESSO_FETCH` is `False` by default, so the notebook runs on the original 262 passages. Set it to `True` to download about 300 extra clusters from 1890–1899. This takes about 30 minutes. Progress is saved after each cluster, so you can re-run the cell after a disconnect and it continues where it stopped.

## Manual review of the cross-lingual pairs (notebook 06)

Notebook 06 writes `impresso_multilingual/crosslingual_review.csv`, with the 44 French/German passage pairs that Impresso puts in the same cluster. Open it (Google Sheets works), read both texts, and fill `manual_label` with `reuse`, `partial`, `not_reuse` or `uncertain`. Then re-run notebook 06: it reads the labels (it never overwrites a labelled file) and adds the reviewed cross-lingual results.

## Notebook 08 and the feedback

Notebook 08 needs internet for two Hugging Face models (`impresso-project/histlux-paraphrase-multilingual-mpnet-base-v2` and `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`). Set `RUN_FINETUNE = False` to skip the fine-tuning (about 5 minutes on a T4). It writes `impresso_feedback/st_false_positive_review.csv`, a sheet of the 60 highest-scoring Sentence Transformer false positives to label by hand.
