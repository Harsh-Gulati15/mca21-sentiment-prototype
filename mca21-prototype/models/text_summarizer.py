# models/text_summarizer.py
from textblob import TextBlob
import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TextSummarizer:
    def __init__(self):
        self.model_name = "Extractive Summarizer"
    
    def generate_summary(self, text, max_sentences=2):
        """Generate extractive summary"""
        if len(text) < 50:
            return {
                'summary': text,
                'original_length': len(text),
                'summary_length': len(text),
                'compression_ratio': 1.0,
                'readability_score': 50.0
            }
        
        blob = TextBlob(text)
        sentences = blob.sentences
        
        if len(sentences) <= max_sentences:
            summary = text
        else:
            # Simple scoring by sentence length and position
            scored_sentences = []
            for i, sentence in enumerate(sentences):
                score = len(sentence.words) * (1 - i * 0.1)  # Earlier sentences get higher scores
                scored_sentences.append((score, str(sentence)))
            
            # Sort by score and take top sentences
            scored_sentences.sort(reverse=True)
            top_sentences = [s[21] for s in scored_sentences[:max_sentences]]
            summary = ' '.join(top_sentences)
        
        return {
            'summary': summary,
            'original_length': len(text),
            'summary_length': len(summary),
            'compression_ratio': len(summary) / len(text),
            'readability_score': 60.0 + (len(summary) / len(text)) * 20  # Simple readability
        }
