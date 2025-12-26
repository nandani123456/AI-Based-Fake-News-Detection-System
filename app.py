import streamlit as st
from preprocessing import preprocess_corpus, build_tfidf
from data_loading import load_liar_split, train_test_split_df
from models import train_logreg
from pipeline import StudentPipeline

@st.cache_resource
def load_pipeline():
    df = load_liar_split('train')
    X_train, X_test, y_train, y_test = train_test_split_df(df)
    Xtr_clean = preprocess_corpus(X_train)
    Xte_clean = preprocess_corpus(X_test)
    tfidf, Xtr_tfidf, Xte_tfidf = build_tfidf(Xtr_clean, Xte_clean)
    clf = train_logreg(Xtr_tfidf, y_train)
    return StudentPipeline(text_clf=clf, vectorizer=tfidf, summarizer_model='textrank')

st.set_page_config(page_title="Fake News Detector for Students", page_icon="📰", layout="centered")
st.title("📰 Fake News Detector for Students")

st.write("Paste a news article or URL below. Get a reliability score and a short summary.")

inp = st.text_area("Article text or URL", height=200, placeholder="Paste article text or link (http/https)...")
col1, col2 = st.columns(2)
with col1:
    use_bart = st.checkbox("Use BART summarization (slower, higher quality)", value=False)
with col2:
    analyze = st.button("Analyze")

if analyze and inp.strip():
    pipe = load_pipeline()
    pipe.summarizer_model = 'bart' if use_bart else 'textrank'
    result = pipe.run(inp)
    st.subheader(f"Result: {result['label']}  ({int(result['probability']*100)}% confidence)")
    st.progress(result['credibility_score'])
    st.caption(f"Credibility score: {int(result['credibility_score']*100)}% reliable")
    st.write("### Summary")
    st.write(result['summary'])
    if result['label'] == 'Fake':
        st.warning("This article may be unreliable. Consider cross-checking with BBC, Reuters, or NDTV.")


