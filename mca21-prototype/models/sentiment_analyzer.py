# models/sentiment_analyzer.py
from textblob import TextBlob
import re

class SentimentAnalyzer:
    def __init__(self):
        self.model_name = "TextBlob (Rule-based)"
    
    def preprocess_text(self, text):
        """Clean text for analysis"""
        # Remove URLs, special characters
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.strip()
    
    def analyze_sentiment(self, text):
        """Analyze sentiment using TextBlob"""
        processed_text = self.preprocess_text(text)
        blob = TextBlob(processed_text)
        
        # Get polarity (-1 to 1)
        polarity = blob.sentiment.polarity
        
        # Convert to sentiment labels
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Create confidence scores
        abs_polarity = abs(polarity)
        confidence = min(abs_polarity + 0.5, 1.0)  # Boost confidence
        
        # Distribute scores
        if sentiment == 'positive':
            scores = {
                'positive': confidence,
                'neutral': (1 - confidence) * 0.7,
                'negative': (1 - confidence) * 0.3
            }
        elif sentiment == 'negative':
            scores = {
                'negative': confidence,
                'neutral': (1 - confidence) * 0.7,
                'positive': (1 - confidence) * 0.3
            }
        else:
            scores = {
                'neutral': confidence,
                'positive': (1 - confidence) * 0.5,
                'negative': (1 - confidence) * 0.5
            }
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'scores': scores,
            'polarity': polarity
        }