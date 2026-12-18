# Sentiment Analysis for Roman Urdu

Roman Urdu (Urdu written in the Latin alphabet) is how millions of people in Pakistan write on social media, yet it is a **low-resource language** with **no standard spelling**: the same word can appear as *acha*, *achha*, *achaa* or *achhaaa*. This project studies how well classical text classifiers handle that variation, and compares them fairly with a fine-tuned multilingual transformer (XLM-RoBERTa).

## Research questions

1. Do **character n-grams** handle spelling variation better than word n-grams?
2. Does a simple **spelling normalisation** step (collapsing repeated letters) help?
3. Where do models fail, and why?
4. How much does a multilingual transformer (XLM-RoBERTa) improve over the strongest classical baseline?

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

- **Transformer:** `xlm-roberta-base` fine-tuned on the same training split (`basic` cleaning, learning rate 2e-5, batch size 32, max length 128, linear schedule with 10% warmup). 10% of the training split is held out as a validation set, and the epoch with the best validation macro-F1 is kept. The test split is still used only once. Trained on a Google Colab T4 GPU.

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

### Classical baseline vs. transformer (held-out test set)

| Model | Epochs | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|---|
| **Linear SVM** (word+char TF-IDF) | – | **0.658** | **0.650** | 0.608 | 0.695 | 0.647 |
| XLM-RoBERTa base | 3 | 0.594 | 0.579 | 0.505 | 0.657 | 0.575 |
| XLM-RoBERTa base | 6 | 0.656 | 0.648 | 0.609 | 0.695 | 0.641 |

Both transformer runs are reported. The 3-epoch run was still improving when it stopped (validation macro-F1 rose every epoch), so it was re-run for 6 epochs. Raw outputs: [`results/transformer_xlm-roberta-base.json`](results/transformer_xlm-roberta-base.json) (6 epochs) and [`results/transformer_xlm-roberta-base_3ep.json`](results/transformer_xlm-roberta-base_3ep.json) (3 epochs).

Validation macro-F1 per epoch (6-epoch run): 0.560 → 0.625 → 0.659 → 0.660 → 0.660 → 0.663, while training loss kept falling (1.05 → 0.60).

## Findings

1. **Character n-grams beat word n-grams** for every linear model (about +1.5 to +2 macro-F1 points), which fits the idea that sub-word features are robust to inconsistent spelling. Combining word and character features is best overall.
2. **Spelling normalisation helps only slightly.** It improved the score in 8 of 9 feature/model pairs (and tied in the other), but every gain is ≤ 0.005, smaller than the fold-to-fold standard deviation (≈ 0.01). So the effect is consistent but **not clearly significant**; character n-grams already capture most of the spelling variation.
3. **Most errors push polar sentences towards *neutral*.** 26% of negative and 22% of positive test sentences are predicted as neutral, while negative and positive are rarely confused with each other (13%).
4. **Label noise is part of the problem.** Inspecting [`results/error_samples.csv`](results/error_samples.csv) shows questionable gold labels: *"Mashallah"* is labelled *neutral* (the model says positive) and *"Chl jhoti"* ("go away, liar") is labelled *neutral* (the model says negative). This suggests a ceiling on what any model can reach on this dataset and motivates clearer annotation guidelines for Roman Urdu.
5. **Emoticons and emojis carry sentiment that the current cleaning throws away.** Several misclassified sentences contain `:D`, `:p` or 😂, which `basic_clean` removes along with other punctuation.
6. **A large multilingual transformer does not beat the classical baseline here.** Fine-tuned XLM-RoBERTa (278M parameters, needs a GPU) reaches 0.648 macro-F1, statistically indistinguishable from TF-IDF + Linear SVM (0.650), which trains in seconds on a CPU. Per-class scores are almost identical too. Likely reasons: XLM-R saw Urdu mostly in Urdu script during pre-training, not in Latin letters; the dataset is small and informal; and label noise (finding 4) may cap what any model can reach.
7. **The transformer is sensitive to training length.** With 3 epochs it scored only 0.579; most of the gain came by epoch 3 of the 6-epoch run, after which validation macro-F1 flattened (0.659 → 0.663) while training loss kept falling, an early sign of overfitting. The two runs also differ at epoch 1 (0.43 vs 0.56) because the learning-rate warmup and decay are stretched over the total number of steps.

## Next steps

- [x] Fine-tune **XLM-RoBERTa** on the same split and compare with the 0.650 macro-F1 baseline (done: 0.648, see above).
- [ ] Try **mBERT** and a model pre-trained on Roman Urdu / Hinglish-style code-mixed text, and repeat the transformer run with several seeds to measure variance.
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
python -m src.finetune_transformer --model xlm-roberta-base --epochs 6
```

On a Colab T4 the 6-epoch run takes roughly 25–35 minutes.

## Interactive demo

`app.py` is a small [Gradio](https://www.gradio.app/) web page: type a Roman Urdu sentence and see the predicted sentiment, the score for each class and the text after cleaning. It uses the best classical model (it matches the transformer and runs on a CPU), trained on the same training split as the reported results.

```bash
pip install -r requirements.txt
python app.py        # open http://127.0.0.1:7860
```

The same `app.py` runs unchanged as a free [Hugging Face Space](https://huggingface.co/spaces) (SDK: Gradio): upload `app.py`, `requirements.txt` and the `src/` folder.

## Project structure

```
src/data.py                  download, clean, fixed train/test split
src/preprocess.py            basic cleaning and spelling normalisation
src/train_baselines.py       18-config grid, CV, final test evaluation, plots
src/finetune_transformer.py  XLM-R / mBERT fine-tuning on the same split
app.py                       Gradio demo (local or Hugging Face Space)
results/                     generated tables, metrics and figures
```

## Citation for the data

Sharf, Z. (2017). *Roman Urdu Data Set*. UCI Machine Learning Repository. https://doi.org/10.24432/C58325

## Author

**Zukhruf Fatima** — BS Computer Science, COMSATS University Islamabad (Lahore Campus)
