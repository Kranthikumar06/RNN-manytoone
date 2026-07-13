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

st.set_page_config(
    page_title="Spam Detection",
    page_icon="📱",
    layout="wide"
)

st.title("📱 Spam Detection using Simple RNN")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("About")
    st.info(
        """
        This app uses a Simple RNN (Recurrent Neural Network) 
        to classify SMS messages as Spam or Ham (legitimate).
        
        **Model Architecture:**
        - Embedding Layer
        - Simple RNN Layer
        - Dense Layers
        """
    )
    
    st.header("Model Status")
    if os.path.exists(MODEL_PATH) and os.path.exists(TOKENIZER_PATH):
        st.success("✅ Model is ready")
    else:
        st.warning("⚠️ Model not found. Training required.")

# Initialize session state for message
if 'message' not in st.session_state:
    st.session_state.message = ""

# Example messages
spam_example = "FREE entry to win a prize! Call now and claim your reward. Limited time offer!"
ham_example = "Hey, are we still meeting for lunch tomorrow at 12pm?"

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Enter Your Message")
    message = st.text_area(
        "Type or paste your SMS message here:",
        height=150,
        placeholder="Example: Congratulations! You've won a free prize. Click here to claim...",
        value=st.session_state.message
    )
    
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    with col_btn1:
        predict_button = st.button("🔍 Predict", type="primary", use_container_width=True)
    with col_btn2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    with col_btn3:
        example_button = st.button("📝 Load Example", use_container_width=True)

with col2:
    st.subheader("Quick Examples")
    st.markdown("**Try these examples:**")
    
    if st.button("🚫 Spam Example", use_container_width=True):
        st.session_state.message = spam_example
        st.rerun()
    if st.button("✅ Ham Example", use_container_width=True):
        st.session_state.message = ham_example
        st.rerun()

# Handle button clicks
if clear_button:
    st.session_state.message = ""
    st.rerun()

if example_button:
    st.session_state.message = spam_example
    st.rerun()

# Prediction
if predict_button:
    if message.strip() == "":
        st.warning("⚠️ Please enter a message to classify.")
    else:
        try:
            label, probability = predict_spam(message)
            
            st.markdown("---")
            st.subheader("Prediction Result")
            
            # Create result cards
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                if label == "Spam":
                    st.error(f"## 🚫 {label}")
                else:
                    st.success(f"## ✅ {label}")
            
            with result_col2:
                confidence = probability * 100
                if label == "Spam":
                    st.metric("Confidence", f"{confidence:.2f}%", delta="Spam detected")
                else:
                    st.metric("Confidence", f"{confidence:.2f}%", delta="Legitimate message")
            
            # Progress bar for confidence
            progress_value = float(probability if label == "Spam" else 1 - probability)
            st.progress(progress_value)
            
            # Additional info
            st.markdown("---")
            with st.expander("📊 View Details"):
                st.write(f"**Original Message:**")
                st.write(message)
                st.write(f"\n**Cleaned Message:**")
                st.write(clean_text(message))
                st.write(f"\n**Prediction:** {label}")
                st.write(f"**Probability:** {probability:.4f}")
                st.write(f"**Confidence:** {confidence:.2f}%")
                
        except Exception as e:
            st.error(f"❌ Error during prediction: {str(e)}")
            st.info("💡 Make sure the model and tokenizer files are available.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        Built with Streamlit & TensorFlow | Simple RNN Spam Classifier
    </div>
    """,
    unsafe_allow_html=True
)
