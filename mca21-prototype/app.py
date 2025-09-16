# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import io
import base64

# Import your models
from models.sentiment_analyzer import SentimentAnalyzer
from models.text_summarizer import TextSummarizer
from models.wordcloud_gen import WordCloudGenerator

# Page config
st.set_page_config(
    page_title="MCA21 eConsultation Sentiment Analyzer",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1976d2;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

# Initialize models
@st.cache_resource
def load_models():
    """Load ML models with caching"""
    sentiment_analyzer = SentimentAnalyzer()
    text_summarizer = TextSummarizer()
    wordcloud_generator = WordCloudGenerator()
    return sentiment_analyzer, text_summarizer, wordcloud_generator

def main():
    # Header
    st.markdown('<h1 class="main-header">🏛️ MCA21 eConsultation Sentiment Analyzer</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    **Ministry of Corporate Affairs - AI-Powered Comment Analysis System**
    
    This prototype demonstrates automated sentiment analysis, summarization, and visualization 
    of stakeholder comments submitted through the eConsultation module.
    """)

    # Load models
    sentiment_analyzer, text_summarizer, wordcloud_generator = load_models()
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Analysis Options")
        analysis_mode = st.selectbox(
            "Choose Analysis Mode:",
            ["Single Comment Analysis", "Batch File Upload", "Demo Dashboard"]
        )
        
        st.header("📊 Sample Data")
        if st.button("Load Demo Comments"):
            st.session_state['demo_data'] = load_demo_data()
            st.success("Demo data loaded!")

    # Main content based on mode
    if analysis_mode == "Single Comment Analysis":
        single_comment_analysis(sentiment_analyzer, text_summarizer, wordcloud_generator)
    elif analysis_mode == "Batch File Upload":
        batch_analysis(sentiment_analyzer, text_summarizer, wordcloud_generator)
    else:
        demo_dashboard()

def single_comment_analysis(sentiment_analyzer, text_summarizer, wordcloud_generator):
    """Single comment analysis interface"""
    st.header("📝 Single Comment Analysis")
    
    # Sample comments for quick testing
    sample_comments = {
        "Select a sample...": "",
        "Positive Example": "I strongly support the proposed amendments to the Companies Act. The new regulations will significantly improve corporate governance and transparency. The implementation timeline is reasonable and allows companies adequate time for compliance.",
        "Negative Example": "The proposed changes are extremely burdensome for small companies. The compliance costs will be prohibitive and may force many SMEs out of business. I urge MCA to reconsider these harsh requirements.",
        "Neutral Example": "The draft legislation in Section 12(b) requires clarification regarding subsidiary disclosure requirements. Please provide specific examples to avoid confusion among filing officers."
    }
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        selected_sample = st.selectbox("Quick Test Samples:", list(sample_comments.keys()))
        if selected_sample != "Select a sample...":
            st.session_state['comment_text'] = sample_comments[selected_sample]
    
    # Text input
    comment_text = st.text_area(
        "Enter stakeholder comment:",
        value=st.session_state.get('comment_text', ''),
        height=150,
        placeholder="Example: I appreciate the effort to streamline Form AOC-4, however the proposed timeline seems unrealistic for implementation..."
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        analyze_button = st.button("🔍 Analyze Comment", type="primary")
    
    if analyze_button and comment_text:
        with st.spinner("Analyzing comment using advanced NLP models..."):
            # Sentiment Analysis
            sentiment_result = sentiment_analyzer.analyze_sentiment(comment_text)
            
            # Summarization
            summary_result = text_summarizer.generate_summary(comment_text)
            
            # Display results
            st.header("📊 Analysis Results")
            
            # Sentiment Results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                sentiment_color = get_sentiment_color(sentiment_result['sentiment'])
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="color: {sentiment_color};">{sentiment_result['sentiment'].upper()}</h3>
                    <p>Confidence: {sentiment_result['confidence']:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Summary Generated</h3>
                    <p>Compression: {summary_result['compression_ratio']:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                readability = summary_result.get('readability_score', 0)
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Readability</h3>
                    <p>Score: {readability:.1f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Detailed Results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🎭 Sentiment Breakdown")
                
                # Pie chart for sentiment scores
                fig = go.Figure(data=[go.Pie(
                    labels=['Positive', 'Neutral', 'Negative'],
                    values=[
                        sentiment_result['scores']['positive'],
                        sentiment_result['scores']['neutral'],
                        sentiment_result['scores']['negative']
                    ],
                    hole=.3,
                    marker_colors=['#4CAF50', '#FFD93D', '#FF6B6B']
                )])
                fig.update_layout(title="Confidence Scores", height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("📄 Generated Summary")
                st.write(summary_result['summary'])
                
                st.subheader("📈 Analysis Metrics")
                st.write(f"**Original Length:** {summary_result['original_length']} characters")
                st.write(f"**Summary Length:** {summary_result['summary_length']} characters")
                st.write(f"**Compression Ratio:** {summary_result['compression_ratio']:.1%}")

def batch_analysis(sentiment_analyzer, text_summarizer, wordcloud_generator):
    """Batch file upload and analysis"""
    st.header("📁 Batch Comment Analysis")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV file with comments",
        type=['csv'],
        help="CSV should have a 'comment' column with stakeholder feedback"
    )
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            st.success(f"File uploaded successfully! Found {len(df)} comments.")
            
            # Show preview
            with st.expander("📋 Data Preview"):
                st.dataframe(df.head())
            
            if st.button("🚀 Start Batch Analysis", type="primary"):
                analyze_batch_comments(df, sentiment_analyzer, text_summarizer, wordcloud_generator)
                
        except Exception as e:
            st.error(f"Error reading file: {e}")
    
    # Sample CSV download
    if st.button("📥 Download Sample CSV Template"):
        sample_data = pd.DataFrame({
            'comment': [
                "I support the proposed changes to corporate governance rules.",
                "The timeline for implementation is too aggressive for small companies.",
                "Section 15 requires more clarity on audit requirements.",
                "These amendments will improve transparency significantly."
            ],
            'stakeholder_type': ['Professional', 'SME', 'CA', 'Individual'],
            'date': ['2024-09-01', '2024-09-02', '2024-09-03', '2024-09-04']
        })
        
        csv = sample_data.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name="sample_comments.csv",
            mime="text/csv"
        )

def analyze_batch_comments(df, sentiment_analyzer, text_summarizer, wordcloud_generator):
    """Process batch comments"""
    if 'comment' not in df.columns:
        st.error("CSV must have a 'comment' column")
        return
    
    comments = df['comment'].dropna().tolist()
    
    with st.spinner(f"Analyzing {len(comments)} comments..."):
        # Batch sentiment analysis
        results = []
        progress_bar = st.progress(0)
        
        for i, comment in enumerate(comments):
            sentiment_result = sentiment_analyzer.analyze_sentiment(comment)
            results.append(sentiment_result)
            progress_bar.progress((i + 1) / len(comments))
        
        # Generate word cloud
        wordcloud_result = wordcloud_generator.generate_wordcloud(comments)
        
        # Display results
        display_batch_results(results, wordcloud_result, df)

def display_batch_results(results, wordcloud_result, original_df):
    """Display batch analysis results"""
    st.header("📊 Batch Analysis Results")
    
    # Summary statistics
    sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
    total_confidence = 0
    
    for result in results:
        sentiment_counts[result['sentiment']] += 1
        total_confidence += result['confidence']
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Comments", len(results))
    with col2:
        st.metric("Positive", sentiment_counts['positive'], 
                 delta=f"{sentiment_counts['positive']/len(results):.1%}")
    with col3:
        st.metric("Negative", sentiment_counts['negative'],
                 delta=f"{sentiment_counts['negative']/len(results):.1%}")
    with col4:
        st.metric("Avg Confidence", f"{total_confidence/len(results):.1%}")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Sentiment Distribution")
        
        # Bar chart
        fig = px.bar(
            x=['Positive', 'Negative', 'Neutral'],
            y=[sentiment_counts['positive'], sentiment_counts['negative'], sentiment_counts['neutral']],
            color=['Positive', 'Negative', 'Neutral'],
            color_discrete_map={
                'Positive': '#4CAF50',
                'Negative': '#FF6B6B', 
                'Neutral': '#FFD93D'
            }
        )
        fig.update_layout(title="Comment Sentiment Breakdown", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("☁️ Word Cloud")
        if wordcloud_result and 'image_base64' in wordcloud_result:
            # Display word cloud image
            image_data = base64.b64decode(wordcloud_result['image_base64'].split(',')[21])
            image = Image.open(io.BytesIO(image_data))
            st.image(image, use_column_width=True)
        
        # Top keywords
        if wordcloud_result and 'dominant_words' in wordcloud_result:
            st.write("**Top Keywords:**")
            st.write(", ".join(wordcloud_result['dominant_words'][:10]))

def demo_dashboard():
    """Demo dashboard with sample data"""
    st.header("📊 Demo Analytics Dashboard")
    
    # Sample data for demonstration
    demo_data = generate_demo_data()
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Comments", "1,247", delta="23")
    with col2:
        st.metric("Positive Sentiment", "68%", delta="5%")
    with col3:
        st.metric("Processing Time", "2.3s", delta="-0.4s")
    with col4:
        st.metric("Accuracy", "89.2%", delta="1.1%")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Daily Sentiment Trends")
        fig = px.line(
            demo_data['daily_trends'],
            x='date',
            y=['positive', 'negative', 'neutral'],
            title="Sentiment Over Time"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("👥 Stakeholder Categories")
        fig = px.pie(
            values=[450, 320, 277, 200],
            names=['Professionals', 'Companies', 'Individuals', 'Associations'],
            title="Comment Sources"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent comments table
    st.subheader("💬 Recent Comments Analysis")
    st.dataframe(demo_data['recent_comments'], use_container_width=True)

# Helper functions
def get_sentiment_color(sentiment):
    """Get color for sentiment"""
    colors = {
        'positive': '#4CAF50',
        'negative': '#FF6B6B',
        'neutral': '#FFD93D'
    }
    return colors.get(sentiment, '#9E9E9E')

def generate_demo_data():
    """Generate sample data for demo"""
    import random
    from datetime import datetime, timedelta
    
    # Daily trends
    dates = [(datetime.now() - timedelta(days=x)).strftime('%Y-%m-%d') for x in range(30, 0, -1)]
    daily_trends = pd.DataFrame({
        'date': dates,
        'positive': [random.randint(20, 80) for _ in dates],
        'negative': [random.randint(10, 40) for _ in dates],
        'neutral': [random.randint(5, 25) for _ in dates]
    })
    
    # Recent comments
    recent_comments = pd.DataFrame({
        'Comment Preview': [
            "I support the new corporate governance...",
            "Implementation timeline needs extension...",
            "Section 12 requires more clarity...",
            "Excellent initiative for transparency..."
        ],
        'Sentiment': ['Positive', 'Negative', 'Neutral', 'Positive'],
        'Confidence': ['92%', '87%', '75%', '94%'],
        'Stakeholder': ['CA', 'Company', 'Lawyer', 'Individual']
    })
    
    return {
        'daily_trends': daily_trends,
        'recent_comments': recent_comments
    }

def load_demo_data():
    """Load demo CSV data"""
    return pd.DataFrame({
        'comment': [
            "I strongly support these amendments as they will improve corporate governance significantly.",
            "The implementation timeline is too aggressive and will burden small companies unnecessarily.",
            "Section 15 needs more clarity on audit committee requirements for better compliance.",
            "These changes align with global best practices and should be implemented as proposed.",
            "The cost of compliance will be prohibitive for startups and SMEs in the current format."
        ],
        'stakeholder_type': ['Professional', 'SME', 'CA', 'Individual', 'Startup'],
        'submission_date': ['2024-09-15', '2024-09-14', '2024-09-13', '2024-09-12', '2024-09-11']
    })

if __name__ == "__main__":
    main()
