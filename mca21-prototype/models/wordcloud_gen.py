# models/wordcloud_gen.py
from wordcloud import WordCloud
from PIL import Image
import base64
import io
import matplotlib.pyplot as plt
import re

class WordCloudGenerator:
    def __init__(self):
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'mca', 'ministry', 'corporate', 'affairs', 'section', 'act', 'companies', 'proposed'
        }
    
    def generate_wordcloud(self, texts, sentiment=None):
        """Generate word cloud from texts"""
        if not texts or not any(texts):
            return None
        
        # Combine all texts
        combined_text = ' '.join(str(text) for text in texts if text)
        
        # Clean text
        combined_text = re.sub(r'[^a-zA-Z\s]', '', combined_text.lower())
        
        # Generate word cloud
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            max_words=50,
            stopwords=self.stop_words,
            colormap='viridis',
            relative_scaling=0.5
        ).generate(combined_text)
        
        # Convert to base64 image
        img_buffer = io.BytesIO()
        wordcloud.to_image().save(img_buffer, format='PNG')
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        # Get word frequencies
        word_freq = dict(wordcloud.words_)
        
        return {
            'image_base64': f"data:image/png;base64,{img_str}",
            'word_frequencies': word_freq,
            'total_words': len(word_freq),
            'dominant_words': list(word_freq.keys())[:10]
        }