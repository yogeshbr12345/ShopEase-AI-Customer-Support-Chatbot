
import os
import numpy as np
import faiss
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")

# Load knowledge-base documents
documents = []

for filename in os.listdir(KB_DIR):
    if filename.endswith(".txt"):
        with open(os.path.join(KB_DIR, filename), encoding="utf-8") as f:
            documents.append(f.read())

# Split documents into chunks
chunks = []

for document in documents:
    words = document.split()
    for i in range(0, len(words), 80):
        chunk = " ".join(words[i:i+80])
        if chunk:
            chunks.append(chunk)

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

vectors = embedding_model.encode(chunks).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(vectors.shape[1])
index.add(vectors)

# Load FLAN-T5
MODEL_NAME = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
llm = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Generate chatbot responses
def get_response(question):

    query_vector = embedding_model.encode(
        [question]
    ).astype("float32")

    distances, indices = index.search(query_vector, k=2)

    context = "\n".join(
        chunks[i] for i in indices[0] if 0 <= i < len(chunks)
    )

    prompt = f"""
    You are ShopEase AI, a helpful customer support assistant.
    Answer briefly using the relevant information below.
    If the answer is unavailable, say so politely.

    Information:
    {context}

    Customer question: {question}

    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = llm.generate(
            **inputs,
            max_new_tokens=80
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

print("ShopEase AI chatbot module created!")
