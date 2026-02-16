import pandas as pd
import os
import sys
import json
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_model
import test_model

DATA_DIR = "data"
MASSIVE_DATASET_CSV = os.path.join(DATA_DIR, "math_dataset.csv")
TRAINING_DATA_CSV = os.path.join(DATA_DIR, "geometry_dataset.csv")
CLEANED_DATA_CSV = os.path.join(DATA_DIR, "geometry_dataset_cleaned.csv")

def get_training_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if os.path.exists(MASSIVE_DATASET_CSV):
        print(f"Loading from {MASSIVE_DATASET_CSV}")
        try:
            df = pd.read_csv(MASSIVE_DATASET_CSV)
            problems = df['informal'].tolist()
            difficulties = df['difficulty'].tolist()
            print(f"Loaded {len(problems)} problems from dataset")
            
            duplicates = len(problems) - len(set(problems))
            print(f"Dataset quality: {duplicates} duplicates ({duplicates/len(problems)*100:.1f}%)")
            
            difficulty_dist = Counter(difficulties)
            print(f"Difficulty distribution: {dict(difficulty_dist)}")
            
            if 'topic' in df.columns:
                topic_count = df['topic'].nunique()
                print(f"Topic diversity: {topic_count} different topics")
            
            return problems, difficulties
        except Exception as e:
            print(f"Error loading dataset: {e}")
    

    try:
        from scripts.create_dataset import create_dataset
        dataset_df = create_dataset()
        
        problems = dataset_df['informal'].tolist()
        difficulties = dataset_df['difficulty'].tolist()
        
        print(f"Created and loaded {len(problems)} problems")
        return problems, difficulties
        
    except Exception as e:
        print(f"Error creating dataset: {e}")
        print("Falling back to perfect dataset...")
    

    if os.path.exists(CLEANED_DATA_CSV):
        print(f"Loading cleaned dataset from {CLEANED_DATA_CSV}")
        try:
            df = pd.read_csv(CLEANED_DATA_CSV)
            problems = df['informal'].tolist()
            difficulties = df['difficulty'].tolist()
            print(f"Loaded {len(problems)} cleaned problems")
            return problems, difficulties
        except Exception as e:
            print(f"Error loading cleaned data: {e}")
    
    if os.path.exists(TRAINING_DATA_CSV):
        print(f"Loading ORIGINAL dataset from {TRAINING_DATA_CSV}")
        print(f"This dataset has quality issues")
        try:
            df = pd.read_csv(TRAINING_DATA_CSV)
            problems = df['informal'].tolist()
            difficulties = df['difficulty'].tolist()
            print(f"Loaded {len(problems)} original problems")
            
            duplicates = len(problems) - len(set(problems))
            if duplicates > len(problems) * 0.5: 
                print(f"WARNING: {duplicates} duplicates detected ({duplicates/len(problems)*100:.1f}%)")

            
            return problems, difficulties
            
        except Exception as e:
            print(f"Error loading original data: {e}")
    
    print("No dataset found. Using minimal fallback...")
    problems = [
        "What is 15 + 27?",
        "Calculate 8 × 9", 
        "Find 144 ÷ 12",
        "Solve for x: 2x + 5 = 17",
        "Find the slope of the line passing through (2, 3) and (6, 11)",
        "Factor x² + 7x + 12",
        "Prove that √2 is irrational",
        "Find the limit of (sin x)/x as x approaches 0",
        "Integrate ∫x²e^x dx",
        "Solve the differential equation dy/dx = y/x"
    ]
    
    difficulties = [
        "Easy", "Easy", "Easy", "Medium", "Medium", 
        "Medium", "Hard", "Hard", "Hard", "Hard"
    ]
    
    return problems, difficulties

if __name__ == "__main__":
    print("=== MATH DIFFICULTY CLASSIFIER ===")

    
    if not os.path.exists(MASSIVE_DATASET_CSV):

        try:
            from scripts.create_dataset import create_dataset
            create_dataset()
            print(f"Dataset created!")
        except Exception as e:
            print(f"Could not create dataset: {e}")

    
    training_problems, training_difficulties = get_training_data()
    
    print(f"\n=== DATASET ANALYSIS ===")
    print(f"Total problems: {len(training_problems)}")
    unique_problems = len(set(training_problems))
    print(f"Unique problems: {unique_problems}")
    duplicate_rate = (len(training_problems) - unique_problems) / len(training_problems) * 100
    print(f"Duplicate rate: {duplicate_rate:.1f}%")
    
    difficulty_dist = Counter(training_difficulties)
    print(f"Difficulty distribution: {dict(difficulty_dist)}")
    
    avg_length = np.mean([len(p) for p in training_problems])
    avg_words = np.mean([len(p.split()) for p in training_problems])
    print(f"Average problem length: {avg_length:.1f} characters")
    print(f"Average word count: {avg_words:.1f} words")
    
    quality_score = 100
    if duplicate_rate > 50:
        quality_score -= 40
        print("HIGH duplicate rate detected!")
    elif duplicate_rate > 20:
        quality_score -= 20
        print("Moderate duplicate rate")
    elif duplicate_rate < 5:
        print("Low duplicate rate - excellent!")
    
    max_count = max(difficulty_dist.values())
    min_count = min(difficulty_dist.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    if imbalance_ratio > 3:
        quality_score -= 20
        print("Significant class imbalance!")
    elif imbalance_ratio > 1.5:
        quality_score -= 10
        print("Moderate class imbalance")
    else:
        print("Well-balanced classes!")
    
    if len(training_problems) > 2000:
        quality_score += 10
        print("Dataset is excellent for training!")
    elif len(training_problems) > 1000:
        quality_score += 5
        print("Dataset is good for training!")
    
    print(f"\nDataset Quality Score: {quality_score}/100")
    
    if quality_score < 60:
        print("POOR dataset quality ")
    elif quality_score < 80:
        print("FAIR dataset quality")
    else:
        print("EXCELLENT dataset quality")
    
    print("\n=== STARTING TRAINING ===")
    
    try:
        training_results = train_model.train_lstm_model(
            training_problems, 
            training_difficulties,
            epochs=120,
            validation_split=0.2
        )
        
        print("\n=== TRAINING RESULTS ===")
        print(f"Effective dataset size: {training_results['dataset_size']}")
        print(f"Final Training Loss: {training_results['final_loss']:.4f}")
        print(f"Final Training Accuracy: {training_results['final_accuracy'] * 100:.2f}%")
        print(f"Final Validation Loss: {training_results['final_val_loss']:.4f}")
        print(f"Final Validation Accuracy: {training_results['final_val_accuracy'] * 100:.2f}%")
        print(f"Precision: {training_results['precision']:.4f}")
        print(f"Recall: {training_results['recall']:.4f}")
        print(f"F1 Score: {training_results['f1_score']:.4f}")
        
        print(f"\n=== FILES GENERATED ===")
        print(f"Training plots: {training_results['loss_plot_path']}")
        print(f"Confusion matrix: {training_results['confusion_matrix_path']}")
        print(f"Classification report: {training_results['classification_report_path']}")
        print(f"Model: {training_results['model_path']}")
        
        val_acc = training_results['final_val_accuracy']
        if val_acc > 0.90:
            print("OVERFITTING")
        elif val_acc > 0.85:
            print("EXCELLENT")
        elif val_acc > 0.75:
            print("VERY GOOD")
        elif val_acc > 0.65:
            print("GOOD")
        elif val_acc > 0.55:
            print("FAIR")
        else:
            print("POOR")
            
    except Exception as e:
        print(f"Error during model training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n=== TESTING TRAINED MODEL ===")
    test_problems = [
        "What is 25 + 17?",
        "Calculate 9 × 8",
        "Find 20% of 50",
        "What is the area of a square with side 5?",
        "Convert 3/4 to a decimal",
        "What is 2³?",
        
        "Solve for x: 3x + 7 = 22",
        "Find the slope between points (1, 4) and (3, 10)",
        "Factor x² + 6x + 8",
        "What is the volume of a cylinder with radius 4 and height 6?",
        "Calculate sin(30°)",
        "Solve the system: x + y = 5, 2x - y = 1",
        
        "Find the derivative of f(x) = x³ + 2x² - 5x + 1",
        "Evaluate the integral ∫x²e^x dx",
        "Solve the differential equation dy/dx = 2y + x",
        "Find the eigenvalues of the matrix [[2, 1], [1, 2]]",
        "Prove that √2 is irrational",
        "Calculate the limit: lim(x→0) sin(x)/x"
    ]
    
    expected_difficulties = [
        "Easy", "Easy", "Easy", "Easy", "Easy", "Easy",
        "Medium", "Medium", "Medium", "Medium", "Medium", "Medium",
        "Hard", "Hard", "Hard", "Hard", "Hard", "Hard"
    ]
    
    try:
        model, tokenizer = test_model.load_classifier_artifacts()
        print("Model loaded successfully for testing.")
        
        print(f"\n=== PREDICTION RESULTS ===")
        correct_predictions = 0
        total_predictions = len(test_problems)
        
        for i, (problem_text, expected) in enumerate(zip(test_problems, expected_difficulties), 1):
            result = test_model.predict_difficulty(problem_text, model, tokenizer)
            
            is_correct = result['difficulty'] == expected
            if is_correct:
                correct_predictions += 1
            
            status = "nice" if is_correct else "ow..."
            confidence_indicator = "Good" if result['confidence'] > 0.8 else "it is ok.." if result['confidence'] > 0.6 else "ow.."
            
            print(f"{i:2d}. {status} {confidence_indicator} '{problem_text[:50]}...'")
            print(f"Predicted: {result['difficulty']} (conf: {result['confidence']:.3f})")
            print(f"Expected:  {expected}")
            print(f"Probs: E={result['probabilities']['Easy']:.2f} "
                  f"M={result['probabilities']['Medium']:.2f} H={result['probabilities']['Hard']:.2f}")
            print()
        
        accuracy = correct_predictions / total_predictions * 100
        print(f"=== TEST ACCURACY: {accuracy:.1f}% ({correct_predictions}/{total_predictions}) ===")
        
        if accuracy >= 90:
            print("HMMM")
        elif accuracy >= 80:
            print("EXCELLENT")
        elif accuracy >= 70:
            print("GOOD")
        elif accuracy >= 60:
            print("DECENT")
        elif accuracy >= 50:
            print("FAIR")
        else:
            print("POOR")
        
    except (FileNotFoundError, Exception) as e:
        print(f"Error during model testing: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n=== RECOMMENDATIONS ===")
    if len(training_problems) < 1000:
        print("use another dataset")
    
    if training_results['final_val_accuracy'] < 0.8:
        print("Check training plots for overfitting signs")
    
    if duplicate_rate > 20:
        print("Consider another dataset because this one has a lot of duplicates")
        
    print("\n=== PROCESS COMPLETED SUCCESSFULLY ===")
