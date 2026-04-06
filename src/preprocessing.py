import re
import nltk
from nltk.corpus import stopwords
from textblob import TextBlob
from collections import Counter

# Download required NLTK data (runs once)
nltk.download('stopwords')

# Load stopwords
stop_words = set(stopwords.words('english'))


def clean_text(text):
    """
    Cleans raw text by:
    - Lowercasing
    - Removing special characters
    - Removing extra spaces
    - Removing stopwords
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


def extract_suspicious_patterns(text):
    """
    Detects spam-like patterns:
    - Repeated words (keyword stuffing)
    - Extreme sentiment
    """
    if not isinstance(text, str):
        return {
            "repeated_words": [],
            "sentiment_score": 0,
            "is_extreme_sentiment": False
        }

    words = text.lower().split()
    word_counts = Counter(words)

    # Words repeated more than 3 times
    repeated_words = [
        word for word, count in word_counts.items()
        if count > 3 and len(word) > 2
    ]

    # Sentiment analysis
    sentiment = TextBlob(text).sentiment.polarity
    is_extreme_sentiment = sentiment > 0.8 or sentiment < -0.8

    return {
        "repeated_words": repeated_words,
        "sentiment_score": round(sentiment, 2),
        "is_extreme_sentiment": is_extreme_sentiment
    }