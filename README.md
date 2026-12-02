# Emotion Detection — SVM and DistilBERT

Text emotion detection, comparing a classic TF-IDF + SVM baseline with a DistilBERT transformer model.

## What was done

- Loaded and explored two emotion datasets and merged them: the Text Emotion dataset (`final_dataset.csv`) and the Emotions Dataset for NLP (`train.txt` / `val.txt` / `test.txt`).
- Labelled and merged the data, then did NLP preprocessing and TF-IDF vectorisation.
- **Baseline: Linear SVC** (Support Vector Classifier) on TF-IDF features, with a confusion matrix.
- **Transformer: DistilBERT** — label encoding, tokenisation, and training, with a decoder from numbers back to emotion words.

Emotions covered: anger, fear, joy, love, sadness, surprise.

## Results

| Model | Test accuracy | Test set |
| --- | --- | --- |
| Linear SVC + TF-IDF | 48% | 2,000 examples |
| DistilBERT | 84% | 2,000 examples |

The transformer model is the clear winner here — 84% vs 48% for the SVM baseline on the same test set.

## Datasets

- Text Emotion dataset (`prajwalnayakat/text-emotion`)
- Emotions Dataset for NLP (`praveengovi/emotions-dataset-for-nlp`)

The datasets are not included in this repo — the notebook points to them at `/kaggle/input/datasets/prajwalnayakat/text-emotion` and `/kaggle/input/datasets/praveengovi/emotions-dataset-for-nlp`.

Kaggle profile: https://www.kaggle.com/asad36302

## How to run

1. Open the notebook on Kaggle, or in Jupyter.
2. Add the two emotion datasets as inputs.
3. Run the cells in order — SVM first, then DistilBERT.

The notebook was written for the Kaggle Python environment (Pandas, NumPy, scikit-learn, Transformers / DistilBERT).

## Author

Malik Muhammad Asad Rafiq — BSIT, Emerson University Multan (2022–2026).
