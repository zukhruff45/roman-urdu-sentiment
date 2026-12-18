"""Interactive demo: Roman Urdu sentiment with the best classical model.

Trains the best configuration from the experiments (normalized text +
word+char TF-IDF + Linear SVM) on the same training split that produced
the reported 0.650 test macro-F1, then serves a small Gradio web page.

Run locally:
    pip install -r requirements.txt
    python app.py            # then open http://127.0.0.1:7860

The same file works as a Hugging Face Space (SDK: Gradio).
"""
from __future__ import annotations

import time

import gradio as gr
import numpy as np
from sklearn.pipeline import Pipeline

from src.data import load, split
from src.preprocess import normalize
from src.train_baselines import make_features, make_model


def train_model() -> Pipeline:
    t0 = time.time()
    train, _ = split(load())
    pipe = Pipeline([("features", make_features("word+char")),
                     ("clf", make_model("LinearSVC"))])
    pipe.fit(train["text"].map(normalize), train["label"])
    print(f"Model trained on {len(train)} sentences in {time.time() - t0:.1f}s")
    return pipe


MODEL = train_model()
CLASSES = list(MODEL.classes_)


def predict(text: str):
    text = (text or "").strip()
    if not text:
        return {}, ""
    cleaned = normalize(text)
    if not cleaned:
        return {}, "(nothing left after cleaning: the model only reads letters)"
    margins = MODEL.decision_function([cleaned])[0]
    # Softmax over SVM margins: a relative score, not a calibrated probability.
    scores = np.exp(margins - margins.max())
    scores /= scores.sum()
    return {c: float(s) for c, s in zip(CLASSES, scores)}, cleaned


EXAMPLES = [
    "Ye phone bohat acha hai, battery bhi zabardast hai",
    "Bakwas service, paisay zaya ho gaye",
    "Kal meeting 3 bajay hai",
    "Yaar kya kamaal ka match thaaaa",
    "Is restaurant ka khana bilkul thanda aur be-maza tha",
    "Main kal Lahore ja raha hoon",
]

DESCRIPTION = """
Type a sentence in **Roman Urdu** (Urdu written in English letters) and the model
predicts whether it is **positive**, **negative** or **neutral**.

Model: TF-IDF word + character n-grams with a Linear SVM, trained on the
[UCI Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set).
Test macro-F1 **0.650**, the same as a fine-tuned XLM-RoBERTa (0.648).
Bars show a relative score (softmax of the SVM margins), not a calibrated probability.
The model is wrong about 1 time in 3, mostly by calling emotional sentences *neutral*.

Code and full results: [github.com/zukhruff45/roman-urdu-sentiment](https://github.com/zukhruff45/roman-urdu-sentiment)
"""

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="Roman Urdu sentence", lines=2,
                      placeholder="e.g. ye movie bohat achi thi"),
    outputs=[gr.Label(label="Prediction", num_top_classes=3),
             gr.Textbox(label="What the model sees after cleaning")],
    examples=EXAMPLES,
    title="Roman Urdu Sentiment Analysis",
    description=DESCRIPTION,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
