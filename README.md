# FAQ Chatbot using NLP
A retrieval chatbot that finds the closest FAQ using TF-IDF and cosine similarity.

## Features
- FAQ knowledge base in `faqs.json`.
- TF-IDF text vectorization.
- Cosine similarity matching and a low-confidence fallback.
- Streamlit chat interface.

## Run
```bash
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Algorithm
Load FAQs, vectorize their questions, vectorize the user's query, calculate cosine similarity, and return the answer for the highest-scoring FAQ if it passes the threshold.

## Customize
Add question/answer objects to `faqs.json`. The similarity score is not a probability; this demo may miss synonyms or complex questions.
