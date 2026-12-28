import string
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Mental Health FAQ Chatbot", layout="centered")
st.title(" Mental Health Assistant")
st.write("Ask any question from the Mental Health FAQ dataset below.")

def load_chatbot_resources():
    # Load your saved keras model checkpoint
    model = load_model("chatbot_mental_health_lstm.keras")
    
    # Reconstruct tokenizer from your training dataset
    df = pd.read_csv("Mental_Health_FAQ.csv")
    df = df.drop("Question_ID", axis=1, errors='ignore')
    
    # Text cleaning
    df.Questions = df.Questions.astype(str).apply(lambda x : x.lower().translate(str.maketrans('', '', string.punctuation)))
    df.Answers = df.Answers.astype(str).apply(lambda x : x.lower().translate(str.maketrans('', '', string.punctuation)))
    
    data = df.Questions.tolist() + df.Answers.tolist()
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(data)
    
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    return model, tokenizer, index_to_word

model, tokenizer, index_to_word = load_chatbot_resources()

def predict_response(words, tokenizer, max_len, model):
    qn_seq = tokenizer.texts_to_sequences([words])
    user_padded = pad_sequences(qn_seq, maxlen=max_len, padding="post")
    
    prediction = model.predict(user_padded, verbose=0)
    pred_index = np.argmax(prediction, axis=-1)[0]
    
    pred_ans = []
    previous_word = None
    
    for index in pred_index:
        if index != 0 and index != 1:  # Skip padding and OOV tokens
            current_word = index_to_word.get(int(index), "")
            
            # Only append if it's a valid word and not an immediate duplicate
            if current_word and current_word != previous_word:
                pred_ans.append(current_word)
                previous_word = current_word
                
    return " ".join(pred_ans)

user_input = st.text_input("Type your question here:", placeholder="e.g., What causes mental illness?")

if user_input:
    with st.spinner("Thinking..."):
        bot_reply = predict_response(user_input, tokenizer, 39, model)

    
    # Display message block styling
    st.markdown("### 💬 Response:")
    st.info(bot_reply)