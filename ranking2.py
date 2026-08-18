import os
import math
import re
from collections import Counter

# ============================================================
# INFORMATION RETRIEVAL SYSTEM
# TF-IDF + COSINE SIMILARITY DOCUMENT RANKING
# ============================================================

FOLDER = "documents"
MIN_WORDS = 100

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "this", "to", "was", "were", "will", "with", "can",
    "also", "been", "being", "but", "into", "may", "more", "such", "than",
    "these", "those", "through", "using", "used", "use", "which", "while",
    "where", "when", "how", "about", "over", "under", "between", "during",
    "after", "before", "both", "each", "other", "should", "would", "could",
    "very", "only", "them", "they", "we", "you", "your", "our", "he",
    "she", "his", "her", "not", "no", "do", "does", "did"
}


def preprocess(text):
    """Convert text to normalized tokens."""
    words = re.findall(r"[a-z]+", text.lower())
    return [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]


def get_document_number(filename):
    """Extract document number from filenames such as D1_...txt."""
    match = re.search(r"^D(\d+)", filename, re.IGNORECASE)
    return int(match.group(1)) if match else 999


def load_documents():
    """Load exactly 10 text documents and check the word requirement."""
    if not os.path.isdir(FOLDER):
        raise FileNotFoundError(
            f'\nERROR: "{FOLDER}" folder was not found.\n'
            f'Create a folder named "{FOLDER}" in the same location as ranking.py.'
        )

    files = [
        file for file in os.listdir(FOLDER)
        if file.lower().endswith(".txt")
    ]
    files.sort(key=get_document_number)

    if len(files) != 10:
        raise ValueError(
            f"\nERROR: Expected exactly 10 .txt documents, but found {len(files)}."
        )

    documents = []

    print("\nChecking documents...")
    print("-" * 75)

    for file in files:
        path = os.path.join(FOLDER, file)

        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        word_count = len(re.findall(r"\b[a-zA-Z]+\b", text))

        if word_count < MIN_WORDS:
            raise ValueError(
                f'ERROR: "{file}" contains only {word_count} words. '
                f"Every document must contain at least {MIN_WORDS} words."
            )

        tokens = preprocess(text)

        if not tokens:
            raise ValueError(f'ERROR: "{file}" contains no usable words.')

        documents.append({
            "name": file,
            "tokens": tokens
        })

        print(f"{file:<55} {word_count:>4} words")

    print("-" * 75)
    print("All 10 documents passed the minimum 100-word requirement.")

    return documents


def calculate_idf(documents):
    """Calculate smoothed inverse document frequency."""
    total_documents = len(documents)
    document_frequency = Counter()

    for document in documents:
        for term in set(document["tokens"]):
            document_frequency[term] += 1

    return {
        term: math.log((total_documents + 1) / (df + 1)) + 1
        for term, df in document_frequency.items()
    }


def calculate_tf(tokens):
    """Calculate normalized term frequency."""
    counts = Counter(tokens)
    total_terms = len(tokens)

    if total_terms == 0:
        return {}

    return {
        term: count / total_terms
        for term, count in counts.items()
    }


def calculate_tfidf(tokens, idf):
    """Create a TF-IDF vector."""
    tf = calculate_tf(tokens)

    return {
        term: tf_value * idf.get(term, 0.0)
        for term, tf_value in tf.items()
    }


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two vectors."""
    common_terms = set(vector_a) & set(vector_b)

    dot_product = sum(
        vector_a[term] * vector_b[term]
        for term in common_terms
    )

    magnitude_a = math.sqrt(
        sum(value ** 2 for value in vector_a.values())
    )
    magnitude_b = math.sqrt(
        sum(value ** 2 for value in vector_b.values())
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def rank_documents(query, documents, idf):
    """Rank all documents according to query similarity."""
    query_tokens = preprocess(query)

    if not query_tokens:
        return [], query_tokens

    query_vector = calculate_tfidf(query_tokens, idf)
    results = []

    for index, document in enumerate(documents):
        document_vector = calculate_tfidf(document["tokens"], idf)
        score = cosine_similarity(query_vector, document_vector)

        results.append({
            "rank": 0,
            "document": document["name"],
            "score": score,
            "index": index
        })

    results.sort(key=lambda result: (-result["score"], result["index"]))

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return results, query_tokens


def display_results(query, query_tokens, results):
    """Display ranked search results."""
    print("\n" + "=" * 85)
    print("                   INFORMATION RETRIEVAL SYSTEM")
    print("=" * 85)

    print(f"\nQuery: {query}")
    print(f"Processed Query: {' '.join(query_tokens)}")

    print("\n" + "-" * 85)
    print(
        f"{'RANK':<8}"
        f"{'DOCUMENT':<57}"
        f"{'COSINE SIMILARITY':>20}"
    )
    print("-" * 85)

    for result in results:
        print(
            f"{result['rank']:<8}"
            f"{result['document']:<57}"
            f"{result['score']:>20.6f}"
        )

    print("-" * 85)

    if results:
        best = results[0]
        print(f"\nTop Result: {best['document']}")
        print(f"Score: {best['score']:.6f}")

    print("=" * 85)


def main():
    print("\n" + "=" * 85)
    print("                 TF-IDF DOCUMENT RANKING SYSTEM")
    print("=" * 85)

    try:
        documents = load_documents()
        idf = calculate_idf(documents)

        print("\nSystem ready!")
        print("Enter a search query related to any document topic.")
        print('Type "exit" to close the program.')

        while True:
            query = input("\nEnter search query: ").strip()

            if query.lower() == "exit":
                print("\nIR system closed.")
                break

            if not query:
                print("Please enter a search query.")
                continue

            results, query_tokens = rank_documents(query, documents, idf)

            if not query_tokens:
                print(
                    "The query contains only common/stop words. "
                    "Please enter meaningful search terms."
                )
                continue

            display_results(query, query_tokens, results)

    except (FileNotFoundError, ValueError) as error:
        print(error)


if __name__ == "__main__":
    main()
