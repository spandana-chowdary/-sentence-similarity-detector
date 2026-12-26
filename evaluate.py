"""Test both similarity methods on Kaggle's Quora Question Pairs (train.csv)."""
import csv
import random

import numpy as np

from similarity import get_model, lexical_similarity, tokenize

SAMPLE = 2000

with open("train.csv", encoding="utf-8", newline="") as file:
    rows = [r for r in csv.DictReader(file)
            if tokenize(r["question1"]) and tokenize(r["question2"])]

print("Usable question pairs in dataset:", len(rows))
rows = random.Random(42).sample(rows, min(SAMPLE, len(rows)))
labels = np.array([int(r["is_duplicate"]) for r in rows])
q1 = [r["question1"] for r in rows]
q2 = [r["question2"] for r in rows]

math_scores = np.array([lexical_similarity(a, b)["similarity"] for a, b in zip(q1, q2)])

model = get_model()
v1 = model.encode(q1, normalize_embeddings=True, show_progress_bar=True)
v2 = model.encode(q2, normalize_embeddings=True, show_progress_bar=True)
ai_scores = np.sum(v1 * v2, axis=1)

# Choose the threshold on the first half, measure accuracy on the second half
half = len(rows) // 2
for name, scores in [("Mathematical", math_scores), ("AI Semantic", ai_scores)]:
    best = max(np.arange(0, 1.01, 0.01),
               key=lambda t: np.mean((scores[:half] >= t) == labels[:half]))
    accuracy = np.mean((scores[half:] >= best) == labels[half:])
    print(f"{name}: threshold {best:.2f}, accuracy {accuracy * 100:.2f}%")

baseline = np.mean(labels[half:] == 0)
print(f"Baseline (always answer 'not duplicate'): {baseline * 100:.2f}%")

print("\nExamples for your slide:")
for label in (1, 0):
    for i in [i for i in range(len(rows)) if labels[i] == label][:2]:
        print(f"\nLabel {label} | Math {math_scores[i] * 100:.2f}% | AI {ai_scores[i] * 100:.2f}%")
        print(" Q1:", q1[i])
        print(" Q2:", q2[i])
