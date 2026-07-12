import json
import pickle
import re
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('omw-1.4')

lemmatizer = WordNetLemmatizer()

# Medical Knowledge Base
intents_data = {
    "intents": [
        {
            "tag": "greeting",
            "patterns": ["Hi", "Hello", "Hey", "Good day", "Greetings"],
            "responses": ["Hello! I am your virtual medical assistant. How can I help you today?"]
        },
        {
            "tag": "goodbye",
            "patterns": ["Bye", "Goodbye", "See you later", "Thank you bye"],
            "responses": ["Take care! Stay healthy."]
        },
        {
            "tag": "fever",
            "patterns": [
                "I have fever",
                "High temperature",
                "Body temperature is high",
                "Feeling hot",
                "Fever symptoms"
            ],
            "responses": [
                "A fever may indicate an infection. Rest well, drink plenty of fluids, and monitor your temperature."
            ]
        },
        {
            "tag": "headache",
            "patterns": [
                "Headache",
                "My head hurts",
                "Head pain",
                "Migraine",
                "I have headache",
                "Severe headache",
                "Headache and cold"
            ],
            "responses": [
                "Headaches can be caused by stress, dehydration, or lack of sleep. Try resting and drinking water."
            ]
        },
        {
            "tag": "cold",
            "patterns": [
                "I have cold",
                "Runny nose",
                "Sneezing",
                "Blocked nose",
                "Cold symptoms"
            ],
            "responses": [
                "For a common cold, drink warm fluids, rest well, and stay hydrated."
            ]
        },
        {
            "tag": "cough",
            "patterns": [
                "Dry cough",
                "Cough",
                "Coughing a lot",
                "Throat irritation"
            ],
            "responses": [
                "Warm fluids and adequate rest may help soothe a cough."
            ]
        },
        {
            "tag": "tired",
            "patterns": [
                "I am tired",
                "Feeling tired",
                "My body is tired",
                "Body pain",
                "Feeling weak",
                "Low energy",
                "Fatigue",
                "Exhausted"
            ],
            "responses": [
                "Fatigue can result from lack of sleep, stress, dehydration, or illness. Ensure adequate rest and hydration."
            ]
        }
    ]
}

def clean_and_lemmatize(text):
    text = re.sub(r'[^\w\s]', '', text.lower())
    words = nltk.word_tokenize(text)
    return " ".join([lemmatizer.lemmatize(word) for word in words])

def train_chatbot():
    X = []
    y = []

    for intent in intents_data["intents"]:
        for pattern in intent["patterns"]:
            X.append(clean_and_lemmatize(pattern))
            y.append(intent["tag"])

    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=500)
    model.fit(X_tfidf, y)

    with open("chatbot_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open("intents.json", "w") as f:
        json.dump(intents_data, f, indent=4)

    print("Model trained and files saved successfully!")

if __name__ == "__main__":
    train_chatbot()