import re, string
import numpy as np
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure resources (safe if already downloaded)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
# Lemmatization resources
for pkg in ['wordnet', 'omw-1.4']:
    try:
        nltk.data.find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)
# POS tagger (newer name in recent NLTK builds)
try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    try:
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    except Exception:
        nltk.download('averaged_perceptron_tagger', quiet=True)

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def _map_pos(tag: str):
    # Map treebank tag to wordnet POS
    c = tag[0].upper() if tag else 'N'
    return {
        'J': wordnet.ADJ,
        'N': wordnet.NOUN,
        'V': wordnet.VERB,
        'R': wordnet.ADV
    }.get(c, wordnet.NOUN)

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in STOPWORDS and len(t) > 2]
    # POS tag + lemmatize
    try:
        tagged = pos_tag(tokens)
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)
        tagged = pos_tag(tokens)
    lemmas = [LEMMATIZER.lemmatize(tok, _map_pos(pos)) for tok, pos in tagged]
    return ' '.join(lemmas)

def preprocess_corpus(texts):
    return [clean_text(t) for t in texts]

def build_tfidf(X_train, X_test, max_features=50000):
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)
    return tfidf, Xtr, Xte

def train_word2vec_embeddings(*args, **kwargs):
    raise RuntimeError("Word2Vec disabled (dependency not installed). Use TF-IDF or BERT embeddings.")

def average_w2v_vectors(*args, **kwargs):
    raise RuntimeError("Word2Vec disabled (dependency not installed). Use TF-IDF or BERT embeddings.")

def build_bert_embeddings_model(model_name='sentence-transformers/all-MiniLM-L6-v2'):
    # Lazy import to avoid pulling in torch/transformers during baseline training
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)

def encode_bert_embeddings(model, texts, batch_size=64, show_progress_bar=False):
    return model.encode(list(texts), batch_size=batch_size, show_progress_bar=show_progress_bar, convert_to_numpy=True, normalize_embeddings=True)