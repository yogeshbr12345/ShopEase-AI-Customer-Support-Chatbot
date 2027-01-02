ShopEase AI – AI-Powered Customer Support Chatbot

An AI-powered e-commerce customer support chatbot built using Retrieval-Augmented Generation (RAG), FAISS, and FLAN-T5.

About the Project

ShopEase AI is designed to answer customer questions about an online shopping company. It retrieves relevant information from a knowledge base and generates helpful responses using an AI language model.

Features

- Answers customer questions instantly.
- Retrieves information from company documents.
- Provides product and pricing information.
- Answers shipping, payment, refund and FAQ questions.
- Uses semantic search to find relevant information.
- Simple interactive interface built with Streamlit.

Technologies Used

- Python
- Streamlit
- Hugging Face Transformers
- FLAN-T5 Small 
- Sentence Transformers
- FAISS
- NumPy

How It Works

1. Customer enters a question.
2. The question is processed by the chatbot.
3. Sentence Transformers converts text into embeddings.
4. FAISS retrieves relevant knowledge-base information.
5. FLAN-T5 generates a response using the retrieved context.
6. The answer is displayed in the Streamlit interface.

Project Structure

ShopEase-AI-Customer-Support-Chatbot/
│
├── app.py
├── chatbot.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    └── knowledge_base/
        ├── company_info.txt
        ├── product_catalogue.txt
        ├── faqs.txt
        ├── shipping_policy.txt
        ├── payment_support.txt
        └── refund_policy.txt

Installation and Usage

1. Clone this repository.
2. Install the dependencies:

pip install -r requirements.txt

3. Run the application:

streamlit run app.py

Project Goal

To demonstrate how AI, semantic search and Retrieval-Augmented Generation can be used to build an intelligent customer support system for an e-commerce platform.

Author

Developed as an AI-based project using Python and open-source machine learning technologies.
