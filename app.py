import streamlit as st
import sqlite3
import random
import pickle
import json
import re
import nltk
from nltk.stem import WordNetLemmatizer
from datetime import datetime

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

def init_db():
    conn = sqlite3.connect("chat_history.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            user_message TEXT,
            bot_response TEXT,
            intent TEXT
        )
    """)

    conn.commit()
    conn.close()

def log_conversation(user_msg, bot_res, intent):
    conn = sqlite3.connect("chat_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO logs(timestamp,user_message,bot_response,intent) VALUES(?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         user_msg,
         bot_res,
         intent)
    )

    conn.commit()
    conn.close()

@st.cache_resource
def load_model_artifacts():
    try:
        with open("chatbot_model.pkl", "rb") as f:
            model = pickle.load(f)

        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)

        with open("intents.json", "r") as f:
            intents = json.load(f)

        return model, vectorizer, intents

    except FileNotFoundError:
        st.error("Run train_model.py first")
        return None, None, None

def clean_and_lemmatize(text):
    text = re.sub(r'[^\w\s]', '', text.lower())
    words = nltk.word_tokenize(text)
    return " ".join([lemmatizer.lemmatize(word) for word in words])

def generate_response(user_input, model, vectorizer, intents):

    cleaned = clean_and_lemmatize(user_input)

    input_tfidf = vectorizer.transform([cleaned])

    probabilities = model.predict_proba(input_tfidf)
    max_prob = max(probabilities[0])

    predicted_tag = model.predict(input_tfidf)[0]

    if max_prob < 0.20:
        return "Please provide more details about your symptoms."

    for intent in intents["intents"]:
        if intent["tag"] == predicted_tag:
            response = random.choice(intent["responses"])
            log_conversation(user_input, response, predicted_tag)
            return response

    return "Please consult a healthcare professional."

def main():

    st.set_page_config(page_title="Medical Chatbot")

    init_db()

    st.title("⚕️ AI Medical Chatbot")

    st.warning(
        "This chatbot provides basic guidance only and is not a substitute for professional medical advice."
    )

    model, vectorizer, intents = load_model_artifacts()

    if not model:
        return

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! How can I help you today?"
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input("Enter symptoms"):

        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )

        response = generate_response(
            prompt,
            model,
            vectorizer,
            intents
        )

        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )

        st.rerun()

if __name__ == "__main__":
    main()