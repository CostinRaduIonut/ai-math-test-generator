import os, re, pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

from model import build_lstm_model, get_training_callbacks, create_adaptive_optimizer, display_model_info

MODEL_DIR = "models"
PLOTS_DIR = "public/plots"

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

def smart_data_cleaning(problems, difficulties):

    print("=== DATA CLEANING ===")
    
    cleaned_problems = []
    cleaned_difficulties = []
    
    original_count = len(problems)
    duplicates_removed = 0
    invalid_removed = 0
    inconsistent_resolved = 0
    
    problem_difficulty_map = {}
    
    for i, (problem, difficulty) in enumerate(zip(problems, difficulties)):
        if not problem or len(problem.strip()) < 10:
            invalid_removed += 1
            continue
            
        if difficulty not in ['Easy', 'Medium', 'Hard']:
            difficulty_fixed = difficulty.strip().capitalize()
            if difficulty_fixed in ['Easy', 'Medium', 'Hard']:
                difficulty = difficulty_fixed
            else:
                print(f"Warning: Invalid difficulty '{difficulty}' for problem {i+1}, skipping...")
                invalid_removed += 1
                continue
        
        normalized_problem = enhanced_preprocess_text(problem).lower()
        
        if normalized_problem in problem_difficulty_map:
            existing_difficulty = problem_difficulty_map[normalized_problem]
            if existing_difficulty != difficulty:
                priority = {'Hard': 3, 'Medium': 2, 'Easy': 1}
                if priority[difficulty] > priority[existing_difficulty]:
                    problem_difficulty_map[normalized_problem] = difficulty
                    inconsistent_resolved += 1
            duplicates_removed += 1
        else:
            problem_difficulty_map[normalized_problem] = difficulty
    
    for norm_problem, difficulty in problem_difficulty_map.items():
        for orig_problem in problems:
            if enhanced_preprocess_text(orig_problem).lower() == norm_problem:
                cleaned_problems.append(orig_problem)
                cleaned_difficulties.append(difficulty)
                break
    
    print(f"Original problems: {original_count}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"Invalid problems removed: {invalid_removed}")
    print(f"Inconsistent labels resolved: {inconsistent_resolved}")
    print(f"Final dataset size: {len(cleaned_problems)}")
    
    from collections import Counter
    class_dist = Counter(cleaned_difficulties)
    print(f"Class distribution: {dict(class_dist)}")
    
    if len(cleaned_problems) < 30:
        print("very small dataset detected!")
        cleaned_problems, cleaned_difficulties = aggressive_augmentation(
            cleaned_problems, cleaned_difficulties
        )
        print(f"After augmentation: {len(cleaned_problems)} problems")
    
    return cleaned_problems, cleaned_difficulties

def aggressive_augmentation(problems, difficulties):

    augmented_problems = []
    augmented_difficulties = []
    
    variations = {
        'find': ['calculate', 'determine', 'compute', 'evaluate'],
        'prove': ['demonstrate', 'show', 'establish', 'verify'],
        'area': ['surface area', 'region', 'space'],
        'volume': ['capacity', 'space'],
        'triangle': ['triangular shape', 'three-sided figure'],
        'circle': ['circular shape', 'round figure'],
        'square': ['squared shape', 'four-sided square'],
        'rectangle': ['rectangular shape', 'four-sided rectangle'],
        'with': ['having', 'of', 'containing'],
        'the': ['a', 'this', 'that'],
        'and': ['and', 'plus', '&'],
        'is': ['equals', 'is equal to'],
    }
    
    target_per_class = 25
    
    for problem, difficulty in zip(problems, difficulties):
        augmented_problems.append(problem)
        augmented_difficulties.append(difficulty)
    
    for problem, original_difficulty in zip(problems, difficulties):
        for target_difficulty in ['Easy', 'Medium', 'Hard']:
            current_count = augmented_difficulties.count(target_difficulty)
            if current_count < target_per_class:
                variations_needed = min(8, target_per_class - current_count)
                
                for variation_num in range(variations_needed):
                    words = problem.split()
                    new_words = []
                    
                    for word in words:
                        word_clean = word.lower().strip('.,!?')
                        if word_clean in variations and np.random.random() < 0.4:
                            replacement = np.random.choice(variations[word_clean])
                            if word[0].isupper():
                                replacement = replacement.capitalize()
                            new_words.append(replacement)
                        else:
                            new_words.append(word)
                    
                    new_problem = ' '.join(new_words)
                    if new_problem != problem and len(new_problem.strip()) > 10:
                        augmented_problems.append(new_problem)
                        augmented_difficulties.append(target_difficulty)
    
    while len(augmented_problems) < 75:
        for problem, difficulty in zip(problems, difficulties):
            if len(augmented_problems) >= 75:
                break
            
            words = problem.split()
            if len(words) > 3:
                new_words = words.copy()
                if np.random.random() < 0.5 and len(words) > 4:
                    idx = np.random.randint(0, len(words) - 1)
                    new_words[idx], new_words[idx + 1] = new_words[idx + 1], new_words[idx]
                
                new_problem = ' '.join(new_words)
                if new_problem != problem:
                    augmented_problems.append(new_problem)
                    difficulties_list = ['Easy', 'Medium', 'Hard']
                    counts = [augmented_difficulties.count(d) for d in difficulties_list]
                    min_count_idx = counts.index(min(counts))
                    augmented_difficulties.append(difficulties_list[min_count_idx])
    
    print(f"Augmentation complete:")
    from collections import Counter
    final_dist = Counter(augmented_difficulties)
    print(f"Final class distribution: {dict(final_dist)}")
    
    return augmented_problems, augmented_difficulties

def safe_confusion_matrix_plot(y_true, y_pred, labels_map, save_path):

    try:
        unique_true = np.unique(y_true)
        unique_pred = np.unique(y_pred)
        all_unique = np.unique(np.concatenate([unique_true, unique_pred]))
        
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels_map))))
        
        plt.figure(figsize=(8, 6))
        
        if len(all_unique) == 1:
            plt.text(0.5, 0.5, f'All predictions: {list(labels_map.keys())[all_unique[0]]}', 
                    ha='center', va='center', fontsize=16, transform=plt.gca().transAxes)
            plt.title('Confusion Matrix - Single Class')
            plt.axis('off')
        else:
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm, 
                display_labels=list(labels_map.keys())
            )
            disp.plot(cmap='Blues', values_format='d')
            plt.title('Confusion Matrix')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix saved to: {save_path}")
        
    except Exception as e:
        print(f"Could not create confusion matrix plot: {e}")
        plt.figure(figsize=(8, 6))
        plt.text(0.5, 0.5, f'Confusion Matrix Error:\n{str(e)}\n\nUnique classes in validation: {len(all_unique)}', 
                ha='center', va='center', fontsize=12, transform=plt.gca().transAxes)
        plt.title('Confusion Matrix - Error')
        plt.axis('off')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

def train_lstm_model(problems, difficulties, epochs=100, validation_split=0.2):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    problems, difficulties = smart_data_cleaning(problems, difficulties)
    
    dataset_size = len(problems)
    print(f"\n=== TRAINING CONFIGURATION ===")
    print(f"Dataset size: {dataset_size}")
    
    if dataset_size < 30:
        print("MICRO dataset detected")
        epochs = min(epochs, 100)
        batch_size = 2
        patience = 20
        vocab_size = 2000
        embedding_dim = 50
        lstm_units = 16
        dropout_rate = 0.3
        validation_split = 0.1
    elif dataset_size < 100:
        print("SMALL dataset detected")
        epochs = min(epochs, 80)
        batch_size = 4
        patience = 15
        vocab_size = 5000
        embedding_dim = 100
        lstm_units = 32
        dropout_rate = 0.5
        validation_split = 0.15
    else:
        print("Ok-ish Dataset detected - using standard configuration")
        batch_size = 8
        patience = 12
        vocab_size = 10000
        embedding_dim = 128
        lstm_units = 64
        dropout_rate = 0.4
    
    problems = [enhanced_preprocess_text(p) for p in problems]
    
    labels_map = {'Easy': 0, 'Medium': 1, 'Hard': 2}
    labels = np.array([labels_map[d] for d in difficulties])
    
    print(f"Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    class_weight = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weight_dict = dict(enumerate(class_weight))
    print(f"Class weights: {class_weight_dict}")
    
    tokenizer = Tokenizer(
        num_words=vocab_size,
        oov_token="<unk>",
        filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
        lower=True
    )
    tokenizer.fit_on_texts(problems)
    
    with open(os.path.join(MODEL_DIR, 'tokenizer.pkl'), 'wb') as f:
        pickle.dump(tokenizer, f)
    
    sequences = tokenizer.texts_to_sequences(problems)
    
    seq_lengths = [len(s) for s in sequences if len(s) > 0]
    if not seq_lengths:
        raise ValueError("No valid sequences found after tokenization!")
    
    maxlen = int(np.percentile(seq_lengths, 80))
    maxlen = max(maxlen, 10) 
    maxlen = min(maxlen, 50)
    
    print(f"Sequence statistics:")
    print(f"Max length: {maxlen}")
    print(f"Average length: {np.mean(seq_lengths):.1f}")
    print(f"Vocabulary size: {min(len(tokenizer.word_index) + 1, vocab_size)}")
    
    
    padded = pad_sequences(sequences, maxlen=maxlen, padding='post', truncating='post')
    
    actual_vocab_size = min(len(tokenizer.word_index) + 1, vocab_size)
    model = build_lstm_model(
        actual_vocab_size, maxlen, 3,
        embedding_dim=embedding_dim,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate
    )
    
    optimizer = create_adaptive_optimizer(dataset_size)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    display_model_info(model, actual_vocab_size, maxlen, dataset_size)
    
    print(f"\nTraining configuration:")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    print(f"Patience: {patience}")
    
    model_path = os.path.join(MODEL_DIR, 'difficulty_classifier_model.h5')
    callbacks = get_training_callbacks(model_path, patience=patience, use_lr_scheduler=False)
    
    class SimpleLRLogger(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
            print(f"Epoch {epoch + 1}: LR={lr:.6f}, Loss={logs['loss']:.4f}, "
                  f"Acc={logs['accuracy']:.4f}, Val_Loss={logs.get('val_loss', 0):.4f}, "
                  f"Val_Acc={logs.get('val_accuracy', 0):.4f}")
    
    callbacks.append(SimpleLRLogger())
    
    print(f"\n=== STARTING TRAINING ===")
    history = model.fit(
        padded, labels,
        epochs=epochs,
        validation_split=validation_split,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )
    
    try:
        model = tf.keras.models.load_model(model_path)
        print("Loaded best model from checkpoint")
    except Exception as e:
        print(f"Using final model (checkpoint loading failed: {e})")
    
    hist = history.history
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    axes[0, 0].plot(hist['loss'], label='Training Loss', linewidth=2, color='blue')
    if 'val_loss' in hist:
        axes[0, 0].plot(hist['val_loss'], label='Validation Loss', linewidth=2, color='red')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(hist['accuracy'], label='Training Accuracy', linewidth=2, color='blue')
    if 'val_accuracy' in hist:
        axes[0, 1].plot(hist['val_accuracy'], label='Validation Accuracy', linewidth=2, color='red')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].text(0.1, 0.8, f'Dataset Size: {dataset_size}', fontsize=12, transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.1, 0.7, f'Vocabulary: {actual_vocab_size}', fontsize=12, transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.1, 0.6, f'Max Length: {maxlen}', fontsize=12, transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.1, 0.5, f'Batch Size: {batch_size}', fontsize=12, transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.1, 0.4, f'Learning Rate: {optimizer.learning_rate.numpy():.4f}', fontsize=12, transform=axes[1, 0].transAxes)
    axes[1, 0].set_title('Training Configuration')
    axes[1, 0].axis('off')
    
    epochs_completed = len(hist['loss'])
    final_train_acc = hist['accuracy'][-1]
    final_val_acc = hist.get('val_accuracy', [0])[-1] if hist.get('val_accuracy') else 0
    
    axes[1, 1].text(0.1, 0.8, f'Epochs Completed: {epochs_completed}', fontsize=12, transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.7, f'Final Train Acc: {final_train_acc:.3f}', fontsize=12, transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.6, f'Final Val Acc: {final_val_acc:.3f}', fontsize=12, transform=axes[1, 1].transAxes)
    axes[1, 1].text(0.1, 0.5, f'Best Val Acc: {max(hist.get("val_accuracy", [0])):.3f}', fontsize=12, transform=axes[1, 1].transAxes)
    axes[1, 1].set_title('Training Results')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    loss_plot_path = os.path.join(PLOTS_DIR, 'training_metrics.png')
    plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    val_size = max(1, int(len(padded) * validation_split))
    x_val, y_val = padded[-val_size:], labels[-val_size:]
    
    y_pred_proba = model.predict(x_val, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
   
    conf_matrix_path = os.path.join(PLOTS_DIR, 'confusion_matrix.png')
    safe_confusion_matrix_plot(y_val, y_pred, labels_map, conf_matrix_path)
    
    try:
        report = classification_report(
            y_val, y_pred,
            target_names=list(labels_map.keys()),
            digits=4,
            zero_division=0
        )
    except Exception as e:
        report = f"Classification report error: {e}\n"
        report += f"Validation set size: {len(y_val)}\n"
        report += f"Unique classes in validation: {np.unique(y_val)}\n"
        report += f"Predictions: {np.unique(y_pred)}\n"
    
    report_path = os.path.join(PLOTS_DIR, 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("Classification Report\n")
        f.write("=" * 50 + "\n")
        f.write(report)
        f.write(f"\nDataset Information:\n")
        f.write(f"Effective dataset size: {dataset_size}\n")
        f.write(f"Training examples: {len(padded) - val_size}\n")
        f.write(f"Validation examples: {val_size}\n")
        f.write(f"Vocabulary size: {actual_vocab_size}\n")
        f.write(f"Max sequence length: {maxlen}\n")
        f.write(f"Learning rate: {optimizer.learning_rate.numpy():.6f}\n")
        f.write(f"Validation classes: {np.unique(y_val)}\n")
        f.write(f"Prediction classes: {np.unique(y_pred)}\n")
    
    try:
        precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='weighted', zero_division=0)
    except Exception as e:
        print(f"Metrics calculation error: {e}")
        precision = recall = f1 = 0.0
    
    metadata = {
        'vocab_size': actual_vocab_size,
        'max_sequence_length': maxlen,
        'num_classes': 3,
        'labels_map': labels_map,
        'class_weight': class_weight_dict,
        'dataset_size': dataset_size,
        'learning_rate': float(optimizer.learning_rate.numpy())
    }
    
    with open(os.path.join(MODEL_DIR, 'model_metadata.pkl'), 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"\n=== TRAINING COMPLETED ===")
    print(f"Final validation accuracy: {final_val_acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Model saved to: {model_path}")
    
    return {
        "final_loss": hist['loss'][-1],
        "final_accuracy": hist['accuracy'][-1],
        "final_val_loss": hist.get('val_loss', [0])[-1],
        "final_val_accuracy": final_val_acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "loss_plot_path": loss_plot_path,
        "accuracy_plot_path": loss_plot_path,
        "confusion_matrix_path": conf_matrix_path,
        "classification_report_path": report_path,
        "model_path": model_path,
        "dataset_size": dataset_size
    }
