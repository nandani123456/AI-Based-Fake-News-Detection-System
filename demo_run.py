from preprocessing import preprocess_corpus, build_tfidf
from data_loading import load_liar_split, train_test_split_df
from models import train_logreg
from pipeline import StudentPipeline

df = load_liar_split('train')
X_train, X_test, y_train, y_test = train_test_split_df(df)

Xtr_clean = preprocess_corpus(X_train)
Xte_clean = preprocess_corpus(X_test)
tfidf, Xtr_tfidf, Xte_tfidf = build_tfidf(Xtr_clean, Xte_clean)

clf = train_logreg(Xtr_tfidf, y_train)
pipe = StudentPipeline(text_clf=clf, vectorizer=tfidf, summarizer_model='textrank')

sample = "Paste an article text here or a URL like https://www.bbc.com/news/world-..."
result = pipe.run(sample)
print("Label:", result['label'])
print("Credibility:", f"{int(result['credibility_score']*100)}% reliable")
print("Summary:", result['summary'])
if result['label'] == 'Fake':
    print("Suggested reliable sources: BBC, Reuters, NDTV")


