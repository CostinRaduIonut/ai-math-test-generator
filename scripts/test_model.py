import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os
import re
import numpy as np

MODEL_DIR = "models"

def enhanced_preprocess_text(text):

    text = text.lower()
    
    text = re.sub(r'\b(\d+)\s*degrees?\b', r'\1°', text)
    text = re.sub(r'\b(\d+)\s*cm\b', r'\1cm', text)
    text = re.sub(r'\b(\d+)\s*mm\b', r'\1mm', text)
    text = re.sub(r'\b(\d+)\s*m\b', r'\1m', text)
    
    text = re.sub(r'×', '*', text)
    text = re.sub(r'÷', '/', text)
    text = re.sub(r'²', '^2', text)
    text = re.sub(r'³', '^3', text)
    
    text = re.sub(r'(\d+)/(\d+)', r'\1 over \2', text)
    text = re.sub(r'=', ' equals ', text)
    
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def load_classifier_artifacts():

    try:
        model_path = os.path.join(MODEL_DIR, 'difficulty_classifier_model.h5')
        model = tf.keras.models.load_model(model_path)
        
        tokenizer_path = os.path.join(MODEL_DIR, 'tokenizer.pkl')
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        
        metadata_path = os.path.join(MODEL_DIR, 'model_metadata.pkl')
        metadata = None
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
        
        print("Model and tokenizer loaded successfully!")
        if metadata:
            print(f"Model info: vocab_size={metadata['vocab_size']}, max_length={metadata['max_sequence_length']}")
        
        return model, tokenizer
        
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Model artifacts not found. Please train the model first. Error: {e}")
    except Exception as e:
        raise Exception(f"Error loading model artifacts: {e}")

def load_model_and_tokenizer():

    return load_classifier_artifacts()

def predict_difficulty(text, model, tokenizer):
 
    reverse_map = {0: 'Easy', 1: 'Medium', 2: 'Hard'}
    
    processed = enhanced_preprocess_text(text)
    
    sequence = tokenizer.texts_to_sequences([processed])
    
    if not sequence[0]:
        print(f"Warning: Text '{text}' resulted in empty sequence after tokenization")
        return {
            'difficulty': 'Medium',
            'confidence': 0.33,
            'probabilities': {'Easy': 0.33, 'Medium': 0.34, 'Hard': 0.33}
        }
    
    maxlen = model.input_shape[1]
    padded = pad_sequences(sequence, maxlen=maxlen, padding='post', truncating='post')
    
    pred = model.predict(padded, verbose=0)
    pred_class = np.argmax(pred[0])
    confidence = float(np.max(pred[0]))
    
    entropy = -np.sum(pred[0] * np.log(pred[0] + 1e-8))
    normalized_confidence = 1 - (entropy / np.log(3))
    
    return {
        'difficulty': reverse_map[pred_class],
        'confidence': float(confidence),
        'normalized_confidence': float(normalized_confidence),
        'probabilities': {k: float(v) for k, v in zip(reverse_map.values(), pred[0])},
        'entropy': float(entropy)
    }

def batch_predict(texts, model, tokenizer):

    results = []
    for text in texts:
        result = predict_difficulty(text, model, tokenizer)
        results.append(result)
    return results
