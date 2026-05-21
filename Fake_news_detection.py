# ============================================================
#   FAKE NEWS DETECTION - Machine Learning Project
#   Using: TF-IDF + Logistic Regression + Passive Aggressive Classifier
# ============================================================

import pandas as pd
import numpy as np
import re
import string
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ── Optional: pretty confusion matrix plot ──────────────────
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False
    print("[INFO] matplotlib/seaborn not installed – skipping plots.\n")

# ── Optional: Wikipedia fact-checking ───────────────────────
try:
    import wikipedia
    WIKI_AVAILABLE = True
except ImportError:
    WIKI_AVAILABLE = False
    print("[INFO] wikipedia library not installed – fact-check disabled.\n")
    print("       Install with: pip install wikipedia-api\n")


# ============================================================
# 1. LOAD DATA
# ============================================================
def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"[DATA] Loaded {len(df)} rows | Columns: {list(df.columns)}")
    print(df['label'].value_counts().to_string())
    print()
    return df


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================
def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation & extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)          # remove brackets
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'<.*?>+', '', text)           # remove HTML tags
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)         # remove words with numbers
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def prepare_features(df: pd.DataFrame) -> pd.Series:
    """Combine title + text into one feature column."""
    df = df.copy()
    df['title'] = df['title'].fillna('')
    df['text']  = df['text'].fillna('')
    df['content'] = df['title'] + ' ' + df['text']
    df['content'] = df['content'].apply(preprocess_text)
    return df['content']


# ============================================================
# 3. ENCODE LABELS
# ============================================================
def encode_labels(series: pd.Series) -> pd.Series:
    """REAL → 0, FAKE → 1"""
    mapping = {'REAL': 0, 'FAKE': 1}
    return series.str.upper().map(mapping)


# ============================================================
# 4. TRAIN & EVALUATE A MODEL
# ============================================================
def train_evaluate(name: str, model, X_train, X_test, y_train, y_test):
    print(f"{'='*55}")
    print(f"  Model: {name}")
    print(f"{'='*55}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"  Accuracy : {acc * 100:.2f}%\n")
    print("  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['REAL', 'FAKE']))

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion Matrix:")
    print(f"  {cm}\n")

    if PLOT_AVAILABLE:
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['REAL', 'FAKE'],
                    yticklabels=['REAL', 'FAKE'])
        plt.title(f'Confusion Matrix – {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.show()

    return model, acc


# ============================================================
# 5. WIKIPEDIA FACT-CHECK
# ============================================================
def extract_keywords(text: str) -> list:
    """Extract likely subject + predicate keywords from headline."""
    # Remove common stop words manually for keyword extraction
    stop = {'is','are','was','were','a','an','the','of','in','on','at',
            'to','for','and','or','but','not','has','have','had','be',
            'been','being','will','would','could','should','may','might',
            'this','that','these','those','it','its','by','with','from'}
    words = re.findall(r'\b[A-Za-z]+\b', text)
    keywords = [w for w in words if w.lower() not in stop and len(w) > 2]
    return keywords


def wiki_fact_check(headline: str) -> tuple[str, str]:
    """
    Returns (verdict, reason)
    verdict: 'FAKE' | 'REAL' | 'UNCERTAIN'
    """
    if not WIKI_AVAILABLE:
        return 'UNCERTAIN', 'Wikipedia library not available'

    keywords = extract_keywords(headline)
    if not keywords:
        return 'UNCERTAIN', 'No keywords found'

    # Try searching Wikipedia with first 3 keywords as subject
    search_query = ' '.join(keywords[:3])
    try:
        wikipedia.set_lang("en")
        results = wikipedia.search(search_query, results=2)
        if not results:
            return 'UNCERTAIN', f'No Wikipedia article found for: {search_query}'

        # Get summary of top result
        summary = wikipedia.summary(results[0], sentences=5, auto_suggest=False)
        summary_lower = summary.lower()
        headline_lower = headline.lower()

        # ── Check key claim words from headline against wiki summary ──
        # Extract meaningful words from headline (nouns/verbs likely)
        claim_words = [w.lower() for w in keywords]

        # Look for contradictions: if headline says X "is a Y"
        # check if wiki says something different about X
        contradiction_found = False
        contradiction_reason = ""

        # Pattern: "<Person> is a <profession/role>"
        role_match = re.search(
            r'(\w[\w\s]+?)\s+is\s+a[n]?\s+([\w\s]+)', headline_lower
        )
        if role_match:
            subject = role_match.group(1).strip()
            claimed_role = role_match.group(2).strip().rstrip('.')

            # Check if claimed role appears in wiki summary
            if subject in summary_lower:
                if claimed_role not in summary_lower:
                    contradiction_found = True
                    contradiction_reason = (
                        f"Wikipedia says '{subject}' is NOT described as "
                        f"'{claimed_role}'. Wiki info: {summary[:200]}..."
                    )
                else:
                    return 'REAL', (
                        f"Wikipedia confirms '{subject}' is associated with "
                        f"'{claimed_role}'."
                    )

        if contradiction_found:
            return 'FAKE', contradiction_reason

        # General check: do most claim words appear in wiki?
        matched = sum(1 for w in claim_words if w in summary_lower)
        coverage = matched / len(claim_words) if claim_words else 0

        if coverage >= 0.5:
            return 'REAL', f'Wikipedia content aligns with headline ({coverage*100:.0f}% keyword match).'
        else:
            return 'UNCERTAIN', f'Low Wikipedia match ({coverage*100:.0f}%). Could not verify.'

    except wikipedia.exceptions.DisambiguationError as e:
        # Try first option
        try:
            summary = wikipedia.summary(e.options[0], sentences=5)
            return 'UNCERTAIN', f'Ambiguous topic. Related: {e.options[0]}'
        except Exception:
            return 'UNCERTAIN', 'Disambiguation error'
    except wikipedia.exceptions.PageError:
        return 'UNCERTAIN', f'No Wikipedia page found for: {search_query}'
    except Exception as ex:
        return 'UNCERTAIN', f'Wikipedia error: {str(ex)}'


# ============================================================
# 6. PREDICT ON USER INPUT (Interactive Loop)
# ============================================================
def predict_single(model, vectorizer, headline: str):
    cleaned    = preprocess_text(headline)
    vectorized = vectorizer.transform([cleaned])
    ml_pred    = model.predict(vectorized)[0]
    proba      = model.predict_proba(vectorized)[0] if hasattr(model, 'predict_proba') else None
    ml_conf    = max(proba) * 100 if proba is not None else None

    ml_label   = "FAKE" if ml_pred == 1 else "REAL"

    # ── Wikipedia fact-check ─────────────────────────────────
    wiki_verdict, wiki_reason = wiki_fact_check(headline)

    # ── Final decision logic ─────────────────────────────────
    # Wiki takes priority if it gives a definitive answer
    if wiki_verdict == 'FAKE':
        final = 'FAKE'
        source = 'Fact-Check'
    elif wiki_verdict == 'REAL' and ml_label == 'REAL':
        final = 'REAL'
        source = 'ML + Fact-Check'
    elif wiki_verdict == 'REAL' and ml_label == 'FAKE':
        final = 'REAL'
        source = 'Fact-Check (overrode ML)'
    else:
        # Wiki uncertain — trust ML
        final = ml_label
        source = 'ML Model'

    emoji = "🔴" if final == "FAKE" else "🟢"

    print(f"\n  {'─'*50}")
    print(f"  Result       : {emoji}  {final} NEWS")
    print(f"  Decision by  : {source}")
    if ml_conf:
        print(f"  ML Confidence: {ml_conf:.1f}%  (ML said: {ml_label})")
    if wiki_verdict != 'UNCERTAIN':
        print(f"  Fact-Check   : {wiki_verdict}")
    print(f"  Reason       : {wiki_reason}")
    print(f"  {'─'*50}\n")


def interactive_predict(model, vectorizer):
    print(f"\n{'='*55}")
    print("  FAKE NEWS DETECTOR — Enter a news headline")
    print("  (type 'exit' or 'quit' to stop)")
    print(f"{'='*55}\n")

    while True:
        try:
            user_input = input("  Enter news headline: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting...")
            break

        if user_input.lower() in ('exit', 'quit', ''):
            print("  Goodbye!")
            break

        predict_single(model, vectorizer, user_input)


# ============================================================
# 6. MAIN PIPELINE
# ============================================================
def main():
    # ── Load ────────────────────────────────────────────────
    df = load_data('news.csv')

    # ── Prepare features & labels ───────────────────────────
    X = prepare_features(df)
    y = encode_labels(df['label'])

    # Drop rows where label couldn't be mapped
    valid = y.notna()
    X, y = X[valid], y[valid]
    y = y.astype(int)

    print(f"[DATA] After cleaning: {len(X)} samples\n")

    # ── Train / Test split ──────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}\n")

    # ── TF-IDF Vectorization ────────────────────────────────
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),   # unigrams + bigrams
        stop_words='english',
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    print(f"[TFIDF] Vocabulary size: {len(vectorizer.vocabulary_)}\n")

    # ── Model 1: Logistic Regression ────────────────────────
    lr_model, lr_acc = train_evaluate(
        "Logistic Regression",
        LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs'),
        X_train_tfidf, X_test_tfidf, y_train, y_test
    )

    # ── Model 2: Passive Aggressive Classifier ──────────────
    pa_model, pa_acc = train_evaluate(
        "Passive Aggressive Classifier",
        PassiveAggressiveClassifier(max_iter=1000, C=0.5),
        X_train_tfidf, X_test_tfidf, y_train, y_test
    )

    # ── Pick best model ─────────────────────────────────────
    best_model = lr_model if lr_acc >= pa_acc else pa_model
    best_name  = "Logistic Regression" if lr_acc >= pa_acc else "Passive Aggressive"
    print(f"[BEST] Best model: {best_name} ({max(lr_acc, pa_acc)*100:.2f}%)\n")

    # ── Interactive user input ───────────────────────────────
    interactive_predict(best_model, vectorizer)


if __name__ == '__main__':
    main()
