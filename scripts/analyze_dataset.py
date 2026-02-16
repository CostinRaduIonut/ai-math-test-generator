import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns

def analyze_dataset(csv_path):

    print("=== DATASET ANALYSIS ===")
    
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    if 'informal' in df.columns:
        df['text_length'] = df['informal'].str.len()
        df['word_count'] = df['informal'].str.split().str.len()
        
        print(f"\nText length statistics:")
        print(f"Mean length: {df['text_length'].mean():.1f} characters")
        print(f"Median length: {df['text_length'].median():.1f} characters")
        print(f"Min length: {df['text_length'].min()} characters")
        print(f"Max length: {df['text_length'].max()} characters")
        
        print(f"\nWord count statistics:")
        print(f"Mean words: {df['word_count'].mean():.1f}")
        print(f"Median words: {df['word_count'].median():.1f}")
        print(f"Min words: {df['word_count'].min()}")
        print(f"Max words: {df['word_count'].max()}")
    
    if 'difficulty' in df.columns:
        difficulty_counts = df['difficulty'].value_counts()
        print(f"\nDifficulty distribution:")
        for diff, count in difficulty_counts.items():
            percentage = (count / len(df)) * 100
            print(f"{diff}: {count} ({percentage:.1f}%)")
        
        max_count = difficulty_counts.max()
        min_count = difficulty_counts.min()
        imbalance_ratio = max_count / min_count
        print(f"\nClass imbalance ratio: {imbalance_ratio:.2f}")
        if imbalance_ratio > 2:
            print("Significant class imbalance detected!")
    
    if 'type' in df.columns:
        type_counts = df['type'].value_counts()
        print(f"\nType distribution:")
        for type_name, count in type_counts.items():
            percentage = (count / len(df)) * 100
            print(f"{type_name}: {count} ({percentage:.1f}%)")
    
    if 'informal' in df.columns:
        duplicates = df['informal'].duplicated().sum()
        print(f"\nDuplicate problems: {duplicates}")
        if duplicates > 0:
            print("Duplicates found! Consider removing them.")
    
    if 'informal' in df.columns and 'difficulty' in df.columns:
        print(f"\nChecking for inconsistent labels...")
        problem_difficulties = df.groupby('informal')['difficulty'].nunique()
        inconsistent = problem_difficulties[problem_difficulties > 1]
        if len(inconsistent) > 0:
            print(f"Found {len(inconsistent)} problems with multiple difficulty labels!")
            for problem in inconsistent.index[:3]:
                diffs = df[df['informal'] == problem]['difficulty'].unique()
                print(f"  '{problem[:50]}...' -> {list(diffs)}")
    
    plt.figure(figsize=(15, 10))
    
    if 'informal' in df.columns:
        plt.subplot(2, 3, 1)
        plt.hist(df['text_length'], bins=30, alpha=0.7, edgecolor='black')
        plt.title('Text Length Distribution')
        plt.xlabel('Characters')
        plt.ylabel('Frequency')
        
        plt.subplot(2, 3, 2)
        plt.hist(df['word_count'], bins=30, alpha=0.7, edgecolor='black')
        plt.title('Word Count Distribution')
        plt.xlabel('Words')
        plt.ylabel('Frequency')
    
    if 'difficulty' in df.columns:
        plt.subplot(2, 3, 3)
        difficulty_counts.plot(kind='bar', color=['green', 'orange', 'red'])
        plt.title('Difficulty Distribution')
        plt.xlabel('Difficulty')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
    
    if 'type' in df.columns:
        plt.subplot(2, 3, 4)
        type_counts.plot(kind='bar')
        plt.title('Type Distribution')
        plt.xlabel('Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
    
    if 'informal' in df.columns and 'difficulty' in df.columns:
        plt.subplot(2, 3, 5)
        for diff in df['difficulty'].unique():
            subset = df[df['difficulty'] == diff]
            plt.hist(subset['text_length'], alpha=0.5, label=diff, bins=20)
        plt.title('Text Length by Difficulty')
        plt.xlabel('Characters')
        plt.ylabel('Frequency')
        plt.legend()
        
        plt.subplot(2, 3, 6)
        sns.boxplot(data=df, x='difficulty', y='text_length')
        plt.title('Text Length Distribution by Difficulty')
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df

if __name__ == "__main__":
    df = analyze_dataset("data/math_dataset.csv")
