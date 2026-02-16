from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, LayerNormalization
from tensorflow.keras.layers import BatchNormalization, GlobalMaxPooling1D, SpatialDropout1D
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import tensorflow as tf

def build_lstm_model(vocab_size, max_sequence_length, num_classes,
                     embedding_dim=100, lstm_units=32, dropout_rate=0.5):
  
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, 
                 input_length=max_sequence_length, mask_zero=False),
        SpatialDropout1D(0.2),
        
        Bidirectional(LSTM(lstm_units, return_sequences=False, 
                          dropout=dropout_rate, recurrent_dropout=0.2)),
        BatchNormalization(),
        
        Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(dropout_rate),
        
        Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(dropout_rate * 0.5),
        
        Dense(num_classes, activation='softmax')
    ])
    
    model.build(input_shape=(None, max_sequence_length))
    
    return model

def get_training_callbacks(model_path, patience=15, use_lr_scheduler=False):

    callbacks = [
        EarlyStopping(
            monitor='val_accuracy', 
            patience=patience, 
            restore_best_weights=True, 
            verbose=1,
            min_delta=0.01
        ),
        ModelCheckpoint(
            filepath=model_path, 
            monitor='val_accuracy', 
            save_best_only=True, 
            verbose=1,
            save_weights_only=False
        )
    ]
    
    if use_lr_scheduler:
        callbacks.append(
            ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=patience // 3, 
                min_lr=1e-6, 
                verbose=1,
                min_delta=0.01
            )
        )
    
    return callbacks

def create_simple_optimizer(learning_rate=0.002):

    return tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

def create_adaptive_optimizer(dataset_size):
    if dataset_size < 20:
        learning_rate = 0.01
    elif dataset_size < 50:
        learning_rate = 0.005
    elif dataset_size < 100:
        learning_rate = 0.003
    else:
        learning_rate = 0.002  
    
    print(f"Using learning rate: {learning_rate} for dataset size: {dataset_size}")
    return tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

def display_model_info(model, vocab_size, max_sequence_length, dataset_size):
    print(f"\n{'='*60}")
    print(f"MODEL ARCHITECTURE SUMMARY")
    print(f"{'='*60}")
    
    model.summary()
    
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    print(f"\n{'='*60}")
    print(f"DETAILED PARAMETER")
    print(f"{'='*60}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {non_trainable_params:,}")
    
    param_size_mb = (total_params * 4) / (1024 * 1024)
    print(f"Estimated Model Size: {param_size_mb:.2f} MB")
    
    print(f"\n{'='*60}")
    print(f"LAYER-BY-LAYER PARAMETER COUNT")
    print(f"{'='*60}")
    
    for i, layer in enumerate(model.layers):
        layer_params = layer.count_params()
        layer_name = layer.__class__.__name__
        print(f"{i+1:2d}. {layer_name:25s}: {layer_params:8,} parameters")
    
    print(f"\n{'='*60}")
    print(f"MODEL CONFIGURATION")
    print(f"{'='*60}")
    print(f"Vocabulary Size: {vocab_size:,}")
    print(f"Max Sequence Length: {max_sequence_length}")
    print(f"Dataset Size: {dataset_size}")
    
    complexity_ratio = total_params / dataset_size if dataset_size > 0 else 0
    print(f"Model Complexity Ratio: {complexity_ratio:.1f} params/example")
    
    if complexity_ratio > 100:
        print("WARNING")
    elif complexity_ratio < 10:
        print("GOOD")
    else:
        print("OK")
    
    print(f"{'='*60}\n")
