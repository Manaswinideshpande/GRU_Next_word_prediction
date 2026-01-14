import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load GRU model
# -----------------------------
model = load_model('next_word_GRU.keras')  # <- your GRU model saved as .h5

# -----------------------------
# Load the tokenizer
# -----------------------------
with open('tokenizer.pickle1', 'rb') as handle:
    tokenizer = pickle.load(handle)

# -----------------------------
# Function to predict the next word using GRU model
# -----------------------------
def predict_next_word_gru(model, tokenizer, text, max_sequence_len, temperature=0.8):
    # Convert input text to tokens
    token_list = tokenizer.texts_to_sequences([text])[0]
    # Keep only the last max_sequence_len-1 tokens
    token_list = token_list[-(max_sequence_len - 1):]

    # Pad the sequence
    token_list = pad_sequences(
        [token_list],
        maxlen=max_sequence_len - 1,
        padding='pre'
    )

    # Get model predictions
    preds = model.predict(token_list, verbose=0)[0]

    # Apply temperature for randomness
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)

    # Sample next word index
    predicted_index = np.random.choice(len(preds), p=preds)
    return tokenizer.index_word.get(predicted_index)

# -----------------------------
# Streamlit App
# -----------------------------
st.title("Next Word Prediction With GRU")

input_text = st.text_input("Enter the Sequence of Words", "o farwel honest soldier")

if st.button("Predict Next Word"):
    max_sequence_len = model.input_shape[1] + 1
    next_word = predict_next_word_gru(model, tokenizer, input_text, max_sequence_len, temperature=0.8)
    st.write(f"Next Word: {next_word}")
