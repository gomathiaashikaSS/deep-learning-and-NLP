# Week 4 Assessment – Machine Learning, NLP and Transformers

## Project Overview

This project demonstrates machine learning, deep learning, natural language processing (NLP), word embeddings, transformer models, and API deployment using Python.

The project covers four major tasks, starting with neural network fundamentals and progressing to fine-tuning a DistilBERT model and deploying it using FastAPI.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Gensim
- Hugging Face Transformers
- DistilBERT
- FastAPI
- Uvicorn
- TF-IDF
- Logistic Regression

## Project Structure

```text
week4_assessment/
│
├── data/
│   └── customer_reviews.csv
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── comparison.csv
│
├── saved_model/
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer files
│
├── task1.py
├── task2.py
├── task3.py
├── task4.py
├── app.py
├── requirements.txt
└── README.md
```

## Task 1 – Neural Network Fundamentals

### Objectives

- Implement a neural network using NumPy.
- Solve the XOR problem using a 2-4-1 architecture.
- Implement ReLU, Sigmoid, Softmax, MSE and Cross-Entropy.
- Calculate gradients manually using the chain rule.
- Verify gradients using PyTorch autograd.
- Compare learning rates using loss curves.
- Understand Dropout, Batch Normalization and Early Stopping.

### Output

The neural network learns the XOR relationship and demonstrates the effect of different learning rates on training loss.

## Task 2 – PyTorch Training Pipeline

### Objectives

- Load and preprocess the Breast Cancer dataset.
- Perform feature scaling.
- Create a custom PyTorch Dataset class.
- Create training and validation DataLoaders.
- Build an MLP using Linear, ReLU, Dropout and BatchNorm layers.
- Train using Adam optimizer for up to 40 epochs.
- Implement early stopping.
- Save and reload model weights using `state_dict()`.
- Compare the neural network with Logistic Regression.

### Output

- Training loss graph.
- Validation accuracy.
- Saved PyTorch model.
- Logistic Regression comparison.

## Task 3 – Classical NLP and Word Embeddings

### Objectives

- Prepare a customer review sentiment dataset.
- Clean and tokenize text.
- Build a TF-IDF and Logistic Regression pipeline.
- Calculate Accuracy, Macro F1 and Confusion Matrix.
- Identify the top 10 important words for each sentiment class.
- Load GloVe word embeddings.
- Find similar words and solve word analogies.
- Create sentence vectors by averaging word embeddings.
- Compare TF-IDF and word embedding performance.

### Dataset

The project uses a customer reviews dataset containing 800 records.

| Sentiment | Label | Records |
|---|---:|---:|
| Negative | 0 | 400 |
| Positive | 1 | 400 |
| **Total** | | **800** |

The dataset is synthetic and was created for educational purposes.

## Task 4 – Transformers, Fine-tuning and API Deployment

### Objectives

- Load the DistilBERT tokenizer.
- Display tokens, input IDs and attention masks.
- Use Hugging Face sentiment-analysis and NER pipelines.
- Fine-tune `distilbert-base-uncased` for sentiment classification.
- Evaluate the model using Accuracy and Macro F1.
- Compare DistilBERT with TF-IDF and Logistic Regression.
- Save the trained model and tokenizer.
- Deploy the trained model using FastAPI.

### Model

**DistilBERT – `distilbert-base-uncased`**

DistilBERT is a smaller and faster version of BERT. It is suitable for text classification tasks while retaining much of BERT's language understanding capability.

### Model Comparison

The project compares the following models:

| Model | Accuracy | Macro F1 | Training Time | Inference Time |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | See comparison.csv | See comparison.csv | See comparison.csv | See comparison.csv |
| DistilBERT | See comparison.csv | See comparison.csv | See comparison.csv | See comparison.csv |

Actual evaluation results are available in `outputs/comparison.csv`.

### BERT vs GPT

- BERT is an encoder-only transformer.
- BERT reads text bidirectionally to understand context.
- GPT is a decoder-only transformer.
- GPT generates text one token at a time.
- BERT is suitable for sentiment classification, while GPT is suitable for text generation and conversational tasks.

For this project, DistilBERT is selected because the objective is sentiment classification rather than text generation.

## FastAPI Deployment

The fine-tuned DistilBERT model is deployed using FastAPI.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health` | Health check |
| POST | `/predict` | Predict sentiment |

### Run the API

Install the required packages:

```bash
pip install -r requirements.txt
```

Start the FastAPI server:

```bash
python -m uvicorn app:app --reload
```

### API URLs

- Application: http://127.0.0.1:8000
- Swagger documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Prediction Example

**Request:**

```json
{
  "text": "The product is excellent and I am very happy."
}
```

**Example response:**

```json
{
  "text": "The product is excellent and I am very happy.",
  "label": "POSITIVE",
  "confidence": 0.98
}
```

The confidence value above is illustrative; the API returns the model's actual prediction score.

Empty text is rejected with HTTP status code `422`.

## How to Run the Project

Run each task from the project directory:

```bash
python task1.py
python task2.py
python task3.py
python task4.py
```

After successfully training Task 4 and creating the `saved_model` directory, start the API:

```bash
python -m uvicorn app:app --reload
```

**Important:** Run Task 3 before Task 4 if Task 4 uses the dataset generated by Task 3. The FastAPI application requires the trained model files in `saved_model`.

## Conclusion

This project provides practical experience with neural networks, PyTorch, NLP preprocessing, TF-IDF, word embeddings, transformer fine-tuning and API deployment.

It demonstrates how machine learning models can be trained, evaluated, compared and deployed as a REST API for real-time sentiment prediction.

## Author

**Gomathi Aashika**
