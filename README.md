# Sentiment Analysis for Roman Urdu

Roman Urdu (Urdu written in the Latin alphabet) is how millions of people in Pakistan write on social media, yet it is a **low-resource language** with **no standard spelling**: the same word can appear as *acha*, *achha*, *achaa* or *achhaaa*. This project studies how well classical text classifiers handle that variation, and sets up a fair comparison with multilingual transformers.

## Research questions

1. Do **character n-grams** handle spelling variation better than word n-grams?
2. Does a simple **spelling normalisation** step (collapsing repeated letters) help?
3. Where do models fail, and why?
4. *(In progress)* How much does a multilingual transformer (XLM-RoBERTa) improve over the strongest classical baseline?

## Dataset

[Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set) from the UCI Machine Learning Repository (Sharf, 2017, [doi:10.24432/C58325](https://doi.org/10.24432/C58325)), downloaded automatically by `src/data.py`.

| Step | Rows |
|---|---|
| Raw file | 20,229 |
| After fixing label typos, dropping empty / duplicate rows and 25 texts with conflicting labels | **19,563** |
| Label distribution | neutral 8,500 · positive 5,827 · negative 5,236 |

All experiments use one fixed **stratified 80/20 split** (seed 42): 15,650 training and 3,913 test sentences. The test split is used **once**, only for the final model.

## Method

- **Preprocessing:** `basic` (lowercase, remove URLs, mentions, digits, punctuation) vs. `normalized` (basic + collapse repeated letters, e.g. *achhaaa → acha*).
- **Features:** TF-IDF word 1–2-grams, TF-IDF character 2–5-grams, and both combined.
- **Classifiers:** Logistic Regression, Linear SVM, Complement Naive Bayes.
- **Model selection:** stratified 5-fold cross-validation on the training split, scored by **macro-F1** (the classes are imbalanced).

18 configurations in total. Full table: [`results/RESULTS.md`](results/RESULTS.md).

## Results

### Cross-validation (macro-F1, mean over 5 folds)

| Features | Logistic Regression | Linear SVM | Complement NB |
|---|---|---|---|
| Word 1–2-grams | 0.631 | 0.635 | 0.617 |
| Char 2–5-grams | 0.646 | 0.652 | 0.617 |
| **Word + char** | 0.652 | **0.654** | 0.633 |

*(values with `normalized` preprocessing; std ≈ 0.01)*

### Held-out test set — best configuration (normalized + word+char + Linear SVM)

| Metric | Score |
|---|---|
| Accuracy | **0.658** |
| Macro-F1 | **0.650** |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.615 | 0.601 | 0.608 |
| Neutral | 0.689 | 0.701 | 0.695 |
| Positive | 0.649 | 0.645 | 0.647 |

<p align="center">
  <img src="results/confusion_matrix.png" width="420" alt="Confusion matrix">
  <img src="results/normalisation_ablation.png" width="480" alt="Normalisation ablation">
</p>

## Findings

1. **Character n-grams beat word n-grams** for every linear model (about +1.5 to +2 macro-F1 points), which fits the idea that sub-word features are robust to inconsistent spelling. Combining word and character features is best overall.
2. **Spelling normalisation helps only slightly.** It improved the score in 8 of 9 feature/model pairs (and tied in the other), but every gain is ≤ 0.005, smaller than the fold-to-fold standard deviation (≈ 0.01). So the effect is consistent but **not clearly significant**; character n-grams already capture most of the spelling variation.
3. **Most errors push polar sentences towards *neutral*.** 26% of negative and 22% of positive test sentences are predicted as neutral, while negative and positive are rarely confused with each other (13%).
4. **Label noise is part of the problem.** Inspecting [`results/error_samples.csv`](results/error_samples.csv) shows questionable gold labels: *"Mashallah"* is labelled *neutral* (the model says positive) and *"Chl jhoti"* ("go away, liar") is labelled *neutral* (the model says negative). This suggests a ceiling on what any model can reach on this dataset and motivates clearer annotation guidelines for Roman Urdu.
5. **Emoticons and emojis carry sentiment that the current cleaning throws away.** Several misclassified sentences contain `:D`, `:p` or 😂, which `basic_clean` removes along with other punctuation.

## Next steps

- [ ] Fine-tune **XLM-RoBERTa** and **mBERT** on the same split (`src/finetune_transformer.py`, GPU / Google Colab) and compare with the 0.650 macro-F1 baseline.
- [ ] Manually annotate a sample of errors to estimate how many are label noise vs. genuine model mistakes.
- [ ] Keep emoticons / emojis as tokens instead of deleting them, and measure the effect.
- [ ] Try learned spelling normalisation (clustering spelling variants) instead of the rule-based one.

## How to run

```bash
pip install -r requirements.txt
python -m src.train_baselines          # downloads data, runs all 18 configs (~ a few minutes on CPU)
```

Transformer fine-tuning (needs a GPU, e.g. Google Colab with a T4):

```bash
pip install torch transformers
python -m src.finetune_transformer --model xlm-roberta-base
```

## Project structure

```
src/data.py                  download, clean, fixed train/test split
src/preprocess.py            basic cleaning and spelling normalisation
src/train_baselines.py       18-config grid, CV, final test evaluation, plots
src/finetune_transformer.py  XLM-R / mBERT fine-tuning on the same split
results/                     generated tables, metrics and figures
```

## Citation for the data

Sharf, Z. (2017). *Roman Urdu Data Set*. UCI Machine Learning Repository. https://doi.org/10.24432/C58325

## Author

**Zukhruf Fatima** — BS Computer Science, COMSATS University Islamabad (Lahore Campus)
