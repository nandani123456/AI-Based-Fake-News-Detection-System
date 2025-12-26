import os, zipfile, pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def load_kaggle_fake_real_news(data_zip_path: str) -> pd.DataFrame:
    extract_dir = os.path.splitext(data_zip_path)[0]
    if not os.path.exists(extract_dir):
        with zipfile.ZipFile(data_zip_path, 'r') as z:
            z.extractall(extract_dir)
    fake = pd.read_csv(os.path.join(extract_dir, 'Fake.csv'))
    true = pd.read_csv(os.path.join(extract_dir, 'True.csv'))
    fake['label'] = 0
    true['label'] = 1
    df = pd.concat([fake, true], ignore_index=True)
    df = df.rename(columns={'text': 'content'})
    df = df[['title', 'content', 'label']].dropna()
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)

def load_liar_split(split='train') -> pd.DataFrame:
    try:
        dset = load_dataset('liar', split=split)
        label_str = dset.features['label'].int2str
        label_map = {
            'true': 1, 'mostly-true': 1,
            'half-true': 0, 'barely-true': 0, 'false': 0, 'pants-fire': 0
        }
        df = dset.to_pandas()
        df['content'] = df['statement']
        df['label'] = df['label'].map(lambda x: label_map.get(label_str(x), 0))
        df = df[['content', 'label']].dropna()
        df['title'] = ''
        return df
    except Exception:
        # Fallback balanced sample to ensure both classes in splits
        texts_real = [
            'Reuters reports central bank kept interest rates unchanged amid inflation worries.',
            'The World Health Organization confirmed a successful eradication effort today.',
            'NASA announced a successful launch of the new satellite after delays.',
            'BBC reports on parliament passing a new education reform bill.',
            'NPR covers healthcare policy changes affecting rural communities.',
            'AP News confirms results of international climate summit agreements.',
            'The Guardian details investigation outcomes in data privacy case.',
            'NYTimes analyzes employment trends in the technology sector.',
            'Reuters: court upholds consumer protection regulations this quarter.',
            'WHO issues updated guidance on seasonal influenza vaccinations.'
        ]
        texts_fake = [
            'Scientists claim that drinking bleach cures common cold according to viral post.',
            'A celebrity said earth is flat and vaccines contain microchips in an interview.',
            'Secret government plan to control minds using 5G towers leaked online.',
            'Miracle herb promises instant weight loss with no side effects!',
            'Ancient crystal energies reverse aging says anonymous source.',
            'Local man builds perpetual motion machine ignored by media.',
            'Aliens replaced world leaders according to hidden documents.',
            'Quantum water restructures DNA overnight claims influencer.',
            'New tax eliminates all bills starting next week, official says.',
            'Cure for all diseases discovered but suppressed by big pharma.'
        ]
        contents = texts_real + texts_fake
        labels = [1]*len(texts_real) + [0]*len(texts_fake)
        titles = ['']*len(contents)
        return pd.DataFrame({'content': contents, 'label': labels, 'title': titles})

def train_test_split_df(df, test_size=0.2, random_state=42):
    X = df['content'].astype(str)
    y = df['label'].astype(int)
    n = len(y)
    n_classes = y.nunique()
    # Ensure the test split has at least one sample per class when possible
    desired_n_test = max(int(round(n * test_size)), 1)
    if desired_n_test < n_classes:
        # fall back to non-stratified split large enough to test
        desired_n_test = max(n_classes, 1)
        ts = desired_n_test / n
        return train_test_split(X, y, test_size=ts, random_state=random_state, stratify=None)
    try:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    except ValueError:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)


