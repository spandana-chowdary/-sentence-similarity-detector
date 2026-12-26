# Sentence Similarity Detector

A desktop app that compares two sentences using cosine similarity.

- **Mathematical mode:** binary bag of words (word overlap)
- **AI Semantic mode:** sentence embeddings (all-MiniLM-L6-v2)

Formula: (A · B) / (||A|| × ||B||)

## Run it

```bash
pip install -r requirements.txt
python app.py
```

The first AI comparison downloads the model, so it needs internet and takes longer.

## Dataset

Quora Question Pairs (Kaggle): https://www.kaggle.com/c/quora-question-pairs/data

Used to evaluate both similarity methods, not to train a model.
Download `train.csv`, place it in this folder and run `python evaluate.py`.
