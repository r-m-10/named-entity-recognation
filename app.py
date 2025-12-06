"""
Flask API for NER Model Deployment
Usage: python app.py
Access at: http://localhost:5000
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
from gensim.models import Word2Vec
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# Load models and config
print("Loading models...")
w2v_model = Word2Vec.load("w2v_model.bin")

with open('rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

with open('config.pkl', 'rb') as f:
    config = pickle.load(f)

EMBEDDING_DIM = config['embedding_dim']
NER_LABELS = config['ner_labels']

print("Models loaded successfully!")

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

def predict_ner(sentence):
    tokens = sentence.lower().split()
    word_vectors = [get_word_vector(token, w2v_model, EMBEDDING_DIM) for token in tokens]
    features = add_contextual_features(tokens, word_vectors, window=2)
    predictions = rf_model.predict(features)
    
    return tokens, predictions

@app.route('/')
def home():
    return jsonify({
        'message': 'NER Model API',
        'status': 'running',
        'endpoints': {
            '/predict': 'POST - Predict named entities',
            '/health': 'GET - Health check'
        }
    })

@app.route('/health')
def health():
    return jsonify({'status': 'healthy'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text']
        tokens, predictions = predict_ner(text)
        
        # Format results
        entities = []
        current_entity = None
        
        for i, (token, pred_idx) in enumerate(zip(tokens, predictions)):
            label = NER_LABELS[pred_idx]
            
            if label.startswith('B-'):
                if current_entity:
                    entities.append(current_entity)
                
                current_entity = {
                    'text': token,
                    'type': label[2:],
                    'start': i,
                    'end': i + 1
                }
            elif label.startswith('I-') and current_entity:
                current_entity['text'] += ' ' + token
                current_entity['end'] = i + 1
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        if current_entity:
            entities.append(current_entity)
        
        # Also return token-level predictions
        token_predictions = [
            {'token': token, 'label': NER_LABELS[pred]} 
            for token, pred in zip(tokens, predictions)
        ]
        
        return jsonify({
            'text': text,
            'entities': entities,
            'tokens': token_predictions
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
