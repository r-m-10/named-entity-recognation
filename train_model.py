"""
Script to train and save the NER model for deployment
Run this first to prepare your model files
"""

import numpy as np
import pickle
from datasets import load_dataset
from gensim.models import Word2Vec
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')

# Constants
NER_LABELS = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']
EMBEDDING_DIM = 100
WINDOW_SIZE = 5
MIN_COUNT = 2
WORKERS = 4
EPOCHS = 30

def preprocess_data(data):
    tokens_list = []
    ner_tags_list = []
    
    for example in data:
        tokens = example['tokens']
        ner_tags = example['ner_tags']
        
        if len(tokens) > 0 and len(tokens) == len(ner_tags):
            tokens_clean = [token.lower() for token in tokens]
            tokens_list.append(tokens_clean)
            ner_tags_list.append(ner_tags)
    
    return tokens_list, ner_tags_list

def get_word_vector(word, model, embedding_dim):
    if word in model.wv:
        return model.wv[word]
    else:
        return np.zeros(embedding_dim)

def add_contextual_features(tokens, word_vectors, window=2):
    features = []
    
    for i in range(len(tokens)):
        current_vec = word_vectors[i]
        context_vecs = []
        
        for j in range(max(0, i-window), i):
            context_vecs.append(word_vectors[j])
        
        while len(context_vecs) < window:
            context_vecs.insert(0, np.zeros(EMBEDDING_DIM))
        
        right_context = []
        for j in range(i+1, min(len(tokens), i+window+1)):
            right_context.append(word_vectors[j])
        
        while len(right_context) < window:
            right_context.append(np.zeros(EMBEDDING_DIM))
        
        context_vecs.extend(right_context)
        feature_vec = np.concatenate([current_vec] + context_vecs)
        features.append(feature_vec)
    
    return np.array(features)

def prepare_features(tokens_list, ner_list, model, embedding_dim, context_window=2):
    X = []
    y = []
    
    for tokens, ner_tags in zip(tokens_list, ner_list):
        word_vectors = [get_word_vector(token, model, embedding_dim) for token in tokens]
        features = add_contextual_features(tokens, word_vectors, window=context_window)
        
        X.extend(features)
        y.extend(ner_tags)
    
    return np.array(X), np.array(y)

def main():
    print("Loading dataset...")
    dataset = load_dataset("wikiann", "en")
    
    print("Preprocessing data...")
    train_tokens, train_ner = preprocess_data(dataset['train'])
    
    print("Training Word2Vec model...")
    w2v_model = Word2Vec(
        sentences=train_tokens,
        vector_size=EMBEDDING_DIM,
        window=WINDOW_SIZE,
        min_count=MIN_COUNT,
        workers=WORKERS,
        epochs=EPOCHS,
        sg=0,
        negative=5
    )
    
    print("Saving Word2Vec model...")
    w2v_model.save("w2v_model.bin")
    
    print("Preparing features...")
    X_train, y_train = prepare_features(train_tokens, train_ner, w2v_model, EMBEDDING_DIM)
    
    print("Training Random Forest classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    print("Saving Random Forest model...")
    with open('rf_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    
    # Save config
    config = {
        'embedding_dim': EMBEDDING_DIM,
        'ner_labels': NER_LABELS
    }
    
    with open('config.pkl', 'wb') as f:
        pickle.dump(config, f)
    
    print("\nModel training and saving complete!")
    print("Files created:")
    print("  - w2v_model.bin")
    print("  - rf_model.pkl")
    print("  - config.pkl")

if __name__ == "__main__":
    main()
