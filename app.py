import json
from pathlib import Path
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")
st.title("💬 FAQ Chatbot")
st.write("Ask a question about the sample student-support FAQs.")
with (Path(__file__).parent / "faqs.json").open(encoding="utf-8") as f:
    faqs = json.load(f)
questions = [x["question"] for x in faqs]
vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
matrix = vectorizer.fit_transform(questions)

def answer_for(query):
    vector = vectorizer.transform([query])
    scores = cosine_similarity(vector, matrix)[0]
    i = scores.argmax()
    score = float(scores[i])
    if score < 0.12:
        return "I couldn't find a reliable match. Please rephrase your question or contact the support team."
    return f'{faqs[i]["answer"]}\n\nMatched FAQ: {faqs[i]["question"]} (similarity: {score:.2f})'

if "history" not in st.session_state:
    st.session_state.history = []
with st.sidebar:
    st.subheader("Example questions")
    for q in questions:
        st.write("• " + q)
    if st.button("Clear chat"):
        st.session_state.history = []
for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.write(item["content"])
prompt = st.chat_input("Ask a question...")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    st.session_state.history.append({"role": "assistant", "content": answer_for(prompt)})
    st.rerun()
st.caption("Retrieval-based demo: responses are selected from the FAQ file, not generated freely.")
