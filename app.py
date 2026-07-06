import os
import re
import pickle
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------
# Configuration
# ----------------------------

MODEL_PATH = "spam_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

MAX_WORDS = 5000
MAX_LEN = 50


# ----------------------------
# Text Cleaning
# ----------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ----------------------------
# Train Model
# ----------------------------

def train_model():

    print("Training Model...")
    df = pd.read_csv("spam_and_ham_classification.csv", encoding="latin-1")

    df = df[["label", "text"]]
    df.columns = ["label", "text"]

    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # Clean text
    df["text"] = df["text"].apply(clean_text)

    # Tokenizer
    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(df["text"])

    sequences = tokenizer.texts_to_sequences(df["text"])

    X = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post"
    )

    y = df["label"]

    print("X Shape :", X.shape)
    print("Y Shape :", y.shape)

    # Save tokenizer
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Build Model
    model = Sequential()

    model.add(
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=128
        )
    )

    model.add(SimpleRNN(256))

    model.add(
        Dense(
            32,
            activation="relu"
        )
    )

    model.add(
        Dense(
            1,
            activation="sigmoid"
        )
    )

    model.summary()

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train
    model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=32
    )

    # Save model
    model.save(MODEL_PATH)

    # Evaluation
    loss, accuracy = model.evaluate(X_test, y_test)

    print("Loss :", loss)
    print("Accuracy :", accuracy)

    predictions = (model.predict(X_test) > 0.5).astype(int)

    print(classification_report(y_test, predictions))
    print(confusion_matrix(y_test, predictions))


# ----------------------------
# Prediction
# ----------------------------

def predict_spam(text):

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    text = clean_text(text)

    sequence = tokenizer.texts_to_sequences([text]) 
    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post"
    )

    probability = model.predict(
        sequence,
        verbose=0
    )[0][0]
    if probability > 0.5:
        return "Spam", probability
    else:
        return "Ham", 1 - probability
    


# ----------------------------
# Train only if model doesn't exist
# ----------------------------

if (not os.path.exists(MODEL_PATH)) or (not os.path.exists(TOKENIZER_PATH)):
    train_model()


# ----------------------------
# Streamlit UI
# ----------------------------

st.title("Spam Detection using Simple RNN")

st.write("Many-to-One RNN for SMS Spam Detection")

message = st.text_area("Enter your SMS")

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        label, probability = predict_spam(message)

        st.success(f"Prediction : {label}")
        st.write(f"Confidence : {probability * 100:.2f}%")