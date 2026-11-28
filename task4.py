
import os
import time
import random
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    pipeline
)

from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


# ==========================================
# 1. SETUP
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_NAME = "distilbert-base-uncased"

os.makedirs("outputs", exist_ok=True)
os.makedirs("saved_model", exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv("data/customer_reviews.csv")

df = df.dropna(subset=["clean_text", "sentiment"])

df["clean_text"] = df["clean_text"].astype(str).str.strip()

df = df[df["clean_text"] != ""]

X = df["clean_text"].tolist()
y = df["sentiment"].astype(int).tolist()

print("\nDATASET INFORMATION")
print("Total samples:", len(df))
print(df["sentiment"].value_counts())


# ==========================================
# 3. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. DISTILBERT TOKENIZER
# ==========================================

print("\nDISTILBERT TOKENIZER")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sentences = [
    "I love this product. It works perfectly.",
    "The customer service was terrible and disappointing."
]

for sentence in sentences:

    encoded = tokenizer(
        sentence,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    print("\nSentence:", sentence)

    print("Tokens:",
          tokenizer.convert_ids_to_tokens(
              encoded["input_ids"][0]
          ))

    print("Input IDs:",
          encoded["input_ids"].tolist())

    print("Attention Mask:",
          encoded["attention_mask"].tolist())


# ==========================================
# 5. SENTIMENT ANALYSIS PIPELINE
# ==========================================

print("\nSENTIMENT ANALYSIS PIPELINE")

sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=0 if torch.cuda.is_available() else -1
)

sentiment_sentences = [
    "I absolutely love this product!",
    "The delivery was very disappointing.",
    "The customer service was excellent."
]

for sentence in sentiment_sentences:

    result = sentiment_pipe(sentence)

    print("\nText:", sentence)
    print("Result:", result)


# ==========================================
# 6. NAMED ENTITY RECOGNITION PIPELINE
# ==========================================

print("\nNAMED ENTITY RECOGNITION PIPELINE")

ner_pipe = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
    device=0 if torch.cuda.is_available() else -1
)

ner_sentences = [
    "Ravi works at Google in Bangalore.",
    "Microsoft was founded by Bill Gates.",
    "Apple opened a new office in London."
]

for sentence in ner_sentences:

    result = ner_pipe(sentence)

    print("\nText:", sentence)
    print("Entities:", result)


# ==========================================
# 7. CREATE PYTORCH DATASET
# ==========================================

class TextDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=128
        )

        self.labels = labels

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


train_dataset = TextDataset(
    X_train,
    y_train,
    tokenizer
)

test_dataset = TextDataset(
    X_test,
    y_test,
    tokenizer
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ==========================================
# 8. LOAD DISTILBERT CLASSIFICATION MODEL
# ==========================================

print("\nLOADING DISTILBERT MODEL")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "NEGATIVE",
        1: "POSITIVE"
    },
    label2id={
        "NEGATIVE": 0,
        "POSITIVE": 1
    }
)

print("DistilBERT model loaded!")


# ==========================================
# 9. DEFINE EVALUATION METRICS
# ==========================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(
        labels,
        predictions
    )

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


# ==========================================
# 10. TRAINING ARGUMENTS
# ==========================================

training_args = TrainingArguments(

    output_dir="./outputs/distilbert_checkpoints",

    num_train_epochs=3,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=32,

    learning_rate=2e-5,

    weight_decay=0.01,

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="macro_f1",

    greater_is_better=True,

    logging_steps=10,

    save_total_limit=2,

    report_to="none",

    seed=SEED,

    fp16=torch.cuda.is_available()
)


# ==========================================
# 11. CREATE TRAINER
# ==========================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=test_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)


# ==========================================
# 12. FINE-TUNE DISTILBERT
# ==========================================

print("\nSTARTING DISTILBERT FINE-TUNING")

start_time = time.perf_counter()

trainer.train()

bert_training_time = (
    time.perf_counter() - start_time
)

print("\nTRAINING COMPLETED")

print(
    "Training time:",
    round(bert_training_time, 2),
    "seconds"
)


# ==========================================
# 13. EVALUATE DISTILBERT
# ==========================================

print("\nDISTILBERT EVALUATION")

bert_results = trainer.evaluate(test_dataset)

bert_accuracy = bert_results["eval_accuracy"]

bert_f1 = bert_results["eval_macro_f1"]

print("Accuracy:", round(bert_accuracy, 4))

print("Macro F1:", round(bert_f1, 4))


# ==========================================
# 14. SAVE MODEL AND TOKENIZER
# ==========================================

trainer.save_model("saved_model")

tokenizer.save_pretrained("saved_model")

print("\nMODEL AND TOKENIZER SAVED SUCCESSFULLY")


# ==========================================
# 15. DISTILBERT INFERENCE TIME
# ==========================================

trainer.model.eval()

test_inputs = tokenizer(
    X_test,
    truncation=True,
    padding=True,
    max_length=128,
    return_tensors="pt"
)

test_inputs = {
    key: value.to(device)
    for key, value in test_inputs.items()
}

trainer.model.to(device)

# Warm-up
with torch.no_grad():
    trainer.model(
        **{
            key: value[:1]
            for key, value in test_inputs.items()
        }
    )

start_time = time.perf_counter()

with torch.no_grad():

    for i in range(len(X_test)):

        single_input = {
            key: value[i:i+1]
            for key, value in test_inputs.items()
        }

        trainer.model(**single_input)

bert_total_inference_time = (
    time.perf_counter() - start_time
)

bert_inference_time = (
    bert_total_inference_time / len(X_test)
)

print(
    "DistilBERT inference time per ticket:",
    round(bert_inference_time * 1000, 3),
    "ms"
)


# ==========================================
# 16. TF-IDF BASELINE
# ==========================================

print("\nTRAINING TF-IDF BASELINE")

tfidf_model = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2)
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=SEED
        )
    )

])

start_time = time.perf_counter()

tfidf_model.fit(
    X_train,
    y_train
)

tfidf_training_time = (
    time.perf_counter() - start_time
)

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_accuracy = accuracy_score(
    y_test,
    tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)


# ==========================================
# 17. TF-IDF INFERENCE TIME
# ==========================================

# Warm-up
tfidf_model.predict([X_test[0]])

start_time = time.perf_counter()

for text in X_test:

    tfidf_model.predict([text])

tfidf_total_inference_time = (
    time.perf_counter() - start_time
)

tfidf_inference_time = (
    tfidf_total_inference_time / len(X_test)
)

print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))

print("TF-IDF Macro F1:", round(tfidf_f1, 4))


# ==========================================
# 18. FINAL COMPARISON TABLE
# ==========================================

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT"
    ],

    "Accuracy": [
        tfidf_accuracy,
        bert_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        bert_f1
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        bert_training_time
    ],

    "Inference Time per Ticket (ms)": [
        tfidf_inference_time * 1000,
        bert_inference_time * 1000
    ]

})

print("\nFINAL MODEL COMPARISON")

print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "outputs/comparison.csv",
    index=False
)

print("\nComparison saved to outputs/comparison.csv")

print("\nWEEK 3 TASK 4 TRAINING COMPLETED!")
