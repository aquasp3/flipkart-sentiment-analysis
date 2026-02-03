import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

st.set_page_config(page_title="Flipkart Sentiment App")

st.title("Flipkart Review Sentiment Checker")

st.write(
    "Enter a product review below and click the button to find out whether the sentiment is positive or negative."
)

review_text = st.text_area(
    "Product Review",
    height=180,
    placeholder="Example: The product quality is very good and worth the price"
)

if st.button("Check Sentiment"):
    if review_text.strip() == "":
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review_text)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("This is a Positive Review")
        else:
            st.error("This is a Negative Review")

st.markdown("---")
st.write("This application uses Machine Learning and NLP for sentiment analysis.")
