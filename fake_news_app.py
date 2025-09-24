import streamlit as st
import joblib
from PIL import Image

# Load model and vectorizer
model = joblib.load(r"C:\Users\user\OneDrive\Desktop\Fake News Project\fake_news_model.pkl")
tfidf = joblib.load(r"C:\Users\user\OneDrive\Desktop\Fake News Project\tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="📰 Fake News Detector",
    page_icon="🕵️‍♀️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Add custom CSS for a cute professional look
st.markdown("""
    <style>
    .stTextInput>div>div>input {
        height: 100px;
        font-size: 18px;
        color: #333333;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        font-size: 20px;
        border-radius: 12px;
    }
    .stAlert {
        font-size: 22px;
    }
    </style>
""", unsafe_allow_html=True)

# Title and header
st.markdown("<h1 style='text-align: center; color: #ff4b4b;'>📰 Fake News Detection</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: #ff6666;'>Check if the news is REAL or FAKE! 🔍</h4>", unsafe_allow_html=True)

# Optional: add a cute image
try:
    image = Image.open(r"C:\Users\user\OneDrive\Desktop\Fake News Project\news.png")  # Add your image here
    st.image(image, use_column_width=True)
except:
    pass

# Text area for input
news = st.text_area("📝 Enter your news text here:", height=150)

# Predict button
if st.button("Predict 🕵️‍♀️"):
    if news.strip() == "":
        st.warning("⚠️ Please enter some news text to predict!")
    else:
        news_tfidf = tfidf.transform([news])
        prediction = model.predict(news_tfidf)[0]

        if prediction.lower() == "fake":
            st.error(f"❌ This news is: **{prediction.upper()}**")
        else:
            st.success(f"✅ This news is: **{prediction.upper()}**")

# Footer
st.markdown("<hr><p style='text-align: center; color: gray;'>Made with ❤️ by Rameesa Rasheed </p>", unsafe_allow_html=True)
