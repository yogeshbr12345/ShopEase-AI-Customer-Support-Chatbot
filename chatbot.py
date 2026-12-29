
import os
import re
from difflib import SequenceMatcher

import numpy as np
import faiss
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")

# Load knowledge-base documents
documents = {}

for filename in os.listdir(KB_DIR):
    if filename.endswith(".txt"):
        path = os.path.join(KB_DIR, filename)
        with open(path, encoding="utf-8") as f:
            documents[filename] = f.read()

# Create meaningful chunks
chunks = []
faq_pairs = []

for filename, document in documents.items():

    if filename == "faqs.txt":
        lines = document.splitlines()
        current_question = []

        for line in lines:
            line = line.strip()

            if not line:
                continue

            if re.match(r"^\d+\.", line):
                if current_question:
                    faq_text = " ".join(current_question)
                    chunks.append(faq_text)

                    if "?" in faq_text:
                        faq_question, faq_answer = faq_text.split("?", 1)
                        faq_question = re.sub(
                            r"^\d+\.\s*", "", faq_question
                        ).strip()
                        faq_pairs.append(
                            (faq_question, faq_answer.strip())
                        )

                current_question = [line]

            elif current_question:
                current_question.append(line)

        if current_question:
            faq_text = " ".join(current_question)
            chunks.append(faq_text)

            if "?" in faq_text:
                faq_question, faq_answer = faq_text.split("?", 1)
                faq_question = re.sub(
                    r"^\d+\.\s*", "", faq_question
                ).strip()
                faq_pairs.append(
                    (faq_question, faq_answer.strip())
                )

    else:
        chunks.append(document.strip())

# Normalize questions for matching
def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())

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

    normalized_question = normalize_text(question)

    # Detect product availability questions
    availability_keywords = [
        "available",
        "availability",
        "in stock",
        "out of stock"
    ]

    if any(word in normalized_question for word in availability_keywords):
        return "Contact customer support for availability information."

    # Match FAQ questions using semantic similarity
    query_vector = embedding_model.encode(
        [question]
    ).astype("float32")

    faq_questions = [pair[0] for pair in faq_pairs]

    faq_vectors = embedding_model.encode(
        faq_questions
    ).astype("float32")

    query_norm = query_vector / np.linalg.norm(
        query_vector, axis=1, keepdims=True
    )

    faq_norm = faq_vectors / np.linalg.norm(
        faq_vectors, axis=1, keepdims=True
    )

    similarities = np.dot(query_norm, faq_norm.T)[0]

    best_index = int(np.argmax(similarities))
    best_score = float(similarities[best_index])

    if best_score >= 0.65:
        return faq_pairs[best_index][1]

    # Otherwise, use RAG and FLAN-T5
    distances, indices = index.search(query_vector, k=3)

    relevant_chunks = [
        chunks[i]
        for i in indices[0]
        if 0 <= i < len(chunks)
    ]

    context = "\\n".join(relevant_chunks)

    prompt = f"""
You are ShopEase AI, a customer support assistant.

Answer using only the relevant information below.
Give a short, clear answer.
Do not repeat sentences.
Do not add unrelated information.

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
            max_new_tokens=100,
            num_beams=4,
            do_sample=False,
            repetition_penalty=1.5,
            no_repeat_ngram_size=3
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer.strip()


print("Improved ShopEase AI chatbot module created!")
print("Total knowledge-base chunks:", len(chunks))
print("Total FAQ questions:", len(faq_pairs))
