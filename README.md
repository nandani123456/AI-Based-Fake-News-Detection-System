# 🤖 Fake News Detection System

A machine learning-based web application that detects fake news articles using multiple algorithms and provides real-time analysis.

## Problem
Fake news spreads rapidly online, making it difficult for users to distinguish between real and fabricated information.

## Solution
This system analyzes news articles using machine learning models to classify them as real or fake with confidence scores and visual feedback.

## Features
- **Text Analysis**: Paste any news article for instant classification
- **URL Extraction**: Automatically extract and analyze content from news URLs
- **Visual Charts**: Interactive charts showing fake/real spectrum and credibility scores
- **Multiple Models**: Uses Logistic Regression, Random Forest, SVM, and other ML algorithms
- **Real-time Processing**: Instant results with progress indicators

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the app**
   ```bash
   streamlit run interactive_app.py
   ```

3. **Open browser**
   Navigate to `http://localhost:8501`

## How to Use
1. Go to the "Analyze" tab
2. Choose input method: Paste text, Enter URL, or Upload file
3. Click "Analyze Article"
4. View results with confidence scores and visual charts

## Project Structure
- `interactive_app.py` - Main Streamlit web application
- `pipeline.py` - Core ML processing pipeline
- `models.py` - Machine learning model implementations
- `preprocessing.py` - Text cleaning and preprocessing
- `requirements.txt` - Python dependencies

## Model Performance
- **Logistic Regression**: 100% accuracy
- **Random Forest**: 100% accuracy  
- **SVM**: 100% accuracy
- **Naive Bayes**: 82% accuracy

## Technologies Used
- Python, Streamlit, Scikit-learn, NLTK, Plotly, BeautifulSoup

---
*Built to help combat misinformation and promote media literacy*