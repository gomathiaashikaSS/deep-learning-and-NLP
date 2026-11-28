
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from gensim import downloader as api


# ==========================================
# 1. CREATE PROJECT FOLDERS
# ==========================================

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

RANDOM_STATE = 42

print("CLASSICAL NLP BASELINE AND EMBEDDINGS")


# ==========================================
# 2. CREATE LABELED TEXT DATASET
# ==========================================

products = [
    "product", "service", "application", "website",
    "delivery", "customer support", "mobile app",
    "purchase", "experience", "order",
    "software", "package", "platform", "system",
    "customer experience"
]

positive_templates = [
    "I love this {item} because it is excellent",
    "This {item} is amazing and wonderful",
    "I am very happy with this {item}",
    "The {item} is fantastic and impressive",
    "I really enjoyed this {item}",
    "This {item} works perfectly",
    "Absolutely great {item} and excellent quality",
    "The {item} exceeded my expectations",
    "I highly recommend this {item}",
    "This is a brilliant {item}",
    "Very satisfied with this {item}",
    "The {item} is reliable and useful",
    "I had a pleasant experience with this {item}",
    "Outstanding {item} with great quality",
    "The {item} is worth every penny",
    "Really good {item} and fast service",
    "I appreciate this wonderful {item}",
    "This {item} made my day better",
    "Excellent experience and great {item}",
    "I am impressed by this {item}"
]

negative_templates = [
    "I hate this {item} because it is terrible",
    "This {item} is awful and disappointing",
    "I am very unhappy with this {item}",
    "The {item} is horrible and frustrating",
    "I really disliked this {item}",
    "This {item} does not work properly",
    "Absolutely bad {item} and poor quality",
    "The {item} failed my expectations",
    "I would never recommend this {item}",
    "This is a terrible {item}",
    "Very dissatisfied with this {item}",
    "The {item} is unreliable and useless",
    "I had a horrible experience with this {item}",
    "Poor {item} with terrible quality",
    "The {item} is not worth the money",
    "Really bad {item} and slow service",
    "I regret choosing this {item}",
    "This {item} made my day worse",
    "Disappointing experience and poor {item}",
    "I am frustrated by this {item}"
]

texts = []
labels = []

# 20 templates x 15 products = 300 positive
for template in positive_templates:
    for item in products:
        texts.append(template.format(item=item))
        labels.append(1)

# 20 templates x 15 products = 300 negative
for template in negative_templates:
    for item in products:
        texts.append(template.format(item=item))
        labels.append(0)

df = pd.DataFrame({
    "text": texts,
    "sentiment": labels
})

print("\nDATASET CREATED")

print("Total records:", len(df))
print("Positive records:", (df["sentiment"] == 1).sum())
print("Negative records:", (df["sentiment"] == 0).sum())


# ==========================================
# 3. TEXT CLEANING AND TOKENIZATION
# ==========================================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_text"] = df["text"].apply(clean_text)

# Tokenization
df["tokens"] = df["clean_text"].apply(
    lambda text: text.split()
)

print("\nTEXT PREPROCESSING")

print("Original:", df["text"].iloc[0])
print("Cleaned:", df["clean_text"].iloc[0])
print("Tokens:", df["tokens"].iloc[0])

# Save dataset
df.to_csv("data/customer_reviews.csv", index=False)

print("\nDataset saved to data/customer_reviews.csv")


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTRAIN TEST SPLIT")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. TF-IDF + LOGISTIC REGRESSION
# ==========================================

print("\nTRAINING TF-IDF MODEL")

tfidf_model = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=1
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

])

tfidf_model.fit(X_train, y_train)

tfidf_predictions = tfidf_model.predict(X_test)


# ==========================================
# 6. EVALUATE TF-IDF MODEL
# ==========================================

tfidf_accuracy = accuracy_score(
    y_test,
    tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)

tfidf_cm = confusion_matrix(
    y_test,
    tfidf_predictions
)

print("\nTF-IDF BASELINE RESULTS")

print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1:", round(tfidf_f1, 4))

print("\nConfusion Matrix:")
print(tfidf_cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        tfidf_predictions,
        target_names=["Negative", "Positive"]
    )
)


# ==========================================
# 7. PLOT CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(6, 5))

display = ConfusionMatrixDisplay(
    confusion_matrix=tfidf_cm,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("TF-IDF Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# 8. PRINT 10 IMPORTANT WORDS PER CLASS
# ==========================================

print("\nIMPORTANT WORDS FOR EACH CLASS")

vectorizer = tfidf_model.named_steps["tfidf"]

classifier = tfidf_model.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

# Binary Logistic Regression:
# Negative class = 0
# Positive class = 1
coefficients = classifier.coef_[0]

# Most important positive words
positive_indices = np.argsort(coefficients)[-10:][::-1]

# Most important negative words
negative_indices = np.argsort(coefficients)[:10]

print("\nTOP 10 POSITIVE WORDS")

for index in positive_indices:
    print(
        feature_names[index],
        round(coefficients[index], 4)
    )

print("\nTOP 10 NEGATIVE WORDS")

for index in negative_indices:
    print(
        feature_names[index],
        round(coefficients[index], 4)
    )


# ==========================================
# 9. LOAD PRETRAINED GLOVE EMBEDDINGS
# ==========================================

print("\nLOADING GLOVE WORD EMBEDDINGS")

print("Downloading glove-wiki-gigaword-50 if not cached...")

try:

    glove = api.load("glove-wiki-gigaword-50")

    print("GloVe embeddings loaded successfully!")

except Exception as e:

    print("\nGloVe loading failed.")
    print("Error:", e)

    print(
        "\nCheck your internet connection and Gensim installation."
    )

    raise


# ==========================================
# 10. FIND 5 NEAREST WORDS
# ==========================================

print("\nFIVE NEAREST WORDS")

chosen_words = ["computer", "happy"]

for word in chosen_words:

    print(f"\nNearest words to '{word}':")

    similar_words = glove.most_similar(
        word,
        topn=5
    )

    for similar_word, similarity in similar_words:

        print(
            similar_word,
            "Similarity:",
            round(similarity, 4)
        )


# ==========================================
# 11. WORD ANALOGY
# KING - MAN + WOMAN = QUEEN
# ==========================================

print("\nWORD ANALOGY")

analogy = glove.most_similar(

    positive=["king", "woman"],
    negative=["man"],
    topn=5

)

print("king - man + woman")

for word, score in analogy:

    print(word, round(score, 4))


# ==========================================
# 12. CREATE AVERAGE SENTENCE VECTORS
# ==========================================

def sentence_vector(sentence):

    words = sentence.split()

    vectors = []

    for word in words:

        if word in glove.key_to_index:

            vectors.append(glove[word])

    # If no words exist in GloVe vocabulary
    if len(vectors) == 0:

        return np.zeros(50)

    # Average all word vectors
    return np.mean(vectors, axis=0)


print("\nSENTENCE VECTOR EXAMPLE")

sample_sentence = "this product is amazing and wonderful"

sample_vector = sentence_vector(sample_sentence)

print("Sentence:", sample_sentence)

print("Vector shape:", sample_vector.shape)

print("First 10 vector values:", sample_vector[:10])


# ==========================================
# 13. CREATE TRAIN AND TEST EMBEDDING FEATURES
# ==========================================

X_train_vectors = np.array([
    sentence_vector(text)
    for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text)
    for text in X_test
])

print("\nEMBEDDING DATA SHAPES")

print("Train vectors:", X_train_vectors.shape)
print("Test vectors:", X_test_vectors.shape)


# ==========================================
# 14. TRAIN LOGISTIC REGRESSION ON GLOVE
# ==========================================

print("\nTRAINING GLOVE CLASSIFIER")

glove_model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE
)

glove_model.fit(
    X_train_vectors,
    y_train
)

glove_predictions = glove_model.predict(
    X_test_vectors
)


# ==========================================
# 15. EVALUATE GLOVE MODEL
# ==========================================

glove_accuracy = accuracy_score(
    y_test,
    glove_predictions
)

glove_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro"
)

print("\nGLOVE RESULTS")

print("Accuracy:", round(glove_accuracy, 4))

print("Macro F1:", round(glove_f1, 4))


# ==========================================
# 16. COMPARE TF-IDF AND GLOVE
# ==========================================

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "GloVe Average + Logistic Regression"
    ],

    "Accuracy": [
        tfidf_accuracy,
        glove_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        glove_f1
    ]

})

print("\nFINAL MODEL COMPARISON")

print(comparison.to_string(index=False))


# ==========================================
# 17. PLOT MODEL COMPARISON
# ==========================================

comparison.set_index("Model")[
    ["Accuracy", "Macro F1"]
].plot(
    kind="bar",
    figsize=(9, 5),
    ylim=(0, 1)
)

plt.title("TF-IDF vs GloVe Performance")

plt.ylabel("Score")

plt.xlabel("Model")

plt.xticks(rotation=15, ha="right")

plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "outputs/model_comparison.png",
    dpi=300
)

plt.show()


# ==========================================
# 18. FINAL SUMMARY
# ==========================================

print("\nTASK 3 COMPLETED")

print("Total dataset records:", len(df))

print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))

print("TF-IDF Macro F1:", round(tfidf_f1, 4))

print("GloVe Accuracy:", round(glove_accuracy, 4))

print("GloVe Macro F1:", round(glove_f1, 4))

print("\nGenerated files:")
print("data/customer_reviews.csv")
print("outputs/confusion_matrix.png")
print("outputs/model_comparison.png")
