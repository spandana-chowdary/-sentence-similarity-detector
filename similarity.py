import re
import threading
import numpy as np

# AI model settings
MODEL_NAME = "all-MiniLM-L6-v2"
_model = None
_model_lock = threading.Lock()


# ==========================================
# 1. TEXT PREPROCESSING
# ==========================================

def tokenize(sentence):
    """
    Convert text into lowercase words.
    Ignore punctuation and extra spaces.
    """
    return re.findall(
        r"[^\W_]+(?:['’][^\W_]+)*",
        sentence.lower()
    )


# ==========================================
# 2. MATHEMATICAL SIMILARITY
# Binary Bag of Words + Dot Product
# ==========================================

def lexical_similarity(sentence1, sentence2):

    words1 = tokenize(sentence1)
    words2 = tokenize(sentence2)

    if not words1 or not words2:
        raise ValueError(
            "Both sentences must contain at least one word."
        )

    # Create common vocabulary
    vocabulary = sorted(set(words1 + words2))

    # Create binary vectors
    vector1 = np.array([
        1 if word in words1 else 0
        for word in vocabulary
    ], dtype=float)

    vector2 = np.array([
        1 if word in words2 else 0
        for word in vocabulary
    ], dtype=float)

    # Dot product
    dot_product = np.dot(vector1, vector2)

    # Vector magnitudes
    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    # Cosine similarity
    similarity = dot_product / (
        magnitude1 * magnitude2
    )

    similarity = float(np.clip(similarity, 0, 1))

    # Word analysis
    shared_words = sorted(set(words1) & set(words2))

    only_sentence1 = sorted(
        set(words1) - set(words2)
    )

    only_sentence2 = sorted(
        set(words2) - set(words1)
    )

    return {
        "mode": "Mathematical Similarity",
        "method": "Binary Bag of Words",
        "sentence1": sentence1,
        "sentence2": sentence2,
        "words1": words1,
        "words2": words2,
        "vocabulary": vocabulary,
        "vector1": vector1.astype(int).tolist(),
        "vector2": vector2.astype(int).tolist(),
        "dot_product": float(dot_product),
        "magnitude1": float(magnitude1),
        "magnitude2": float(magnitude2),
        "similarity": similarity,
        "percentage": similarity * 100,
        "dimensions": len(vocabulary),
        "shared_words": shared_words,
        "only_sentence1": only_sentence1,
        "only_sentence2": only_sentence2
    }


# ==========================================
# 3. LOAD AI EMBEDDING MODEL
# ==========================================

def get_model():

    global _model

    with _model_lock:

        if _model is None:

            try:
                from sentence_transformers import (
                    SentenceTransformer
                )

            except ImportError:
                raise ImportError(
                    "Install sentence-transformers first."
                )

            _model = SentenceTransformer(
                MODEL_NAME
            )

    return _model


# ==========================================
# 4. AI SEMANTIC SIMILARITY
# Sentence Embeddings + Dot Product
# ==========================================

def semantic_similarity(sentence1, sentence2):

    if not sentence1.strip() or not sentence2.strip():
        raise ValueError(
            "Please enter both sentences."
        )

    # Load pretrained AI model
    model = get_model()

    # Convert sentences into dense vectors
    embeddings = model.encode(
        [sentence1, sentence2],
        convert_to_numpy=True,
        normalize_embeddings=False
    )

    vector1 = np.asarray(
        embeddings[0],
        dtype=float
    )

    vector2 = np.asarray(
        embeddings[1],
        dtype=float
    )

    # Same mathematical dot product
    dot_product = np.dot(
        vector1,
        vector2
    )

    # Calculate magnitudes
    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        raise ValueError(
            "Unable to calculate similarity."
        )

    # Same cosine similarity formula
    similarity = dot_product / (
        magnitude1 * magnitude2
    )

    similarity = float(
        np.clip(similarity, -1, 1)
    )

    return {
        "mode": "AI Semantic Similarity",
        "method": "Sentence Embeddings",
        "model": MODEL_NAME,
        "sentence1": sentence1,
        "sentence2": sentence2,
        "words1": tokenize(sentence1),
        "words2": tokenize(sentence2),
        "vector1": vector1.tolist(),
        "vector2": vector2.tolist(),
        "dot_product": float(dot_product),
        "magnitude1": float(magnitude1),
        "magnitude2": float(magnitude2),
        "similarity": similarity,
        "percentage": similarity * 100,
        "dimensions": len(vector1)
    }


# ==========================================
# 5. MAIN FUNCTION FOR UI
# ==========================================

def compare_sentences(
    sentence1,
    sentence2,
    mode="mathematical"
):

    if mode == "mathematical":

        return lexical_similarity(
            sentence1,
            sentence2
        )

    elif mode == "ai":

        return semantic_similarity(
            sentence1,
            sentence2
        )

    else:
        raise ValueError(
            "Invalid comparison mode."
        )


# ==========================================
# 6. INDEPENDENT TERMINAL TESTING
# ==========================================

if __name__ == "__main__":

    sentence1 = input("Enter Sentence 1: ")
    sentence2 = input("Enter Sentence 2: ")

    print("\nSelect Mode")
    print("1. Mathematical")
    print("2. AI Semantic")

    choice = input("Enter choice: ")

    mode = "ai" if choice == "2" else "mathematical"

    try:

        result = compare_sentences(
            sentence1,
            sentence2,
            mode
        )

        print("\n----- SIMILARITY RESULT -----")

        print("Method:", result["method"])

        print(
            "Dot Product:",
            result["dot_product"]
        )

        print(
            "Magnitude A:",
            result["magnitude1"]
        )

        print(
            "Magnitude B:",
            result["magnitude2"]
        )

        print(
            "Similarity:",
            round(result["percentage"], 2),
            "%"
        )

    except Exception as error:

        print("Error:", error)