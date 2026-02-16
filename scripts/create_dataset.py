import pandas as pd
import numpy as np
import os
from collections import Counter
import random

DATA_DIR = "data"

def create_dataset():

    os.makedirs(DATA_DIR, exist_ok=True)
  
    all_problems = []
    
    easy_problems = generate_realistic_easy_problems()
    
    medium_problems = generate_realistic_medium_problems()
    
    hard_problems = generate_realistic_hard_problems()
    
    ambiguous_problems = generate_ambiguous_problems()
    
    problem_id = 1
    
    for i, problem in enumerate(easy_problems):
        if i < len(easy_problems) * 0.9:
            difficulty = 'Easy'
        else:
            difficulty = 'Medium'
            
        all_problems.append({
            'problem_id': f'easy_{problem_id:04d}',
            'informal': problem,
            'difficulty': difficulty,
            'type': 'Elementary' if difficulty == 'Easy' else 'High School',
            'grade_level': 'K-8' if difficulty == 'Easy' else '9-12',
            'topic': classify_topic_realistic(problem)
        })
        problem_id += 1
    
    problem_id = 1
    for i, problem in enumerate(medium_problems):
        if i < len(medium_problems) * 0.1:
            difficulty = 'Easy'
        elif i < len(medium_problems) * 0.9:
            difficulty = 'Medium'
        else:
            difficulty = 'Hard'
            
        all_problems.append({
            'problem_id': f'medium_{problem_id:04d}',
            'informal': problem,
            'difficulty': difficulty,
            'type': get_type_for_difficulty(difficulty),
            'grade_level': get_grade_for_difficulty(difficulty),
            'topic': classify_topic_realistic(problem)
        })
        problem_id += 1
    
    problem_id = 1
    for i, problem in enumerate(hard_problems):
        if i < len(hard_problems) * 0.85:
            difficulty = 'Hard'
        else:
            difficulty = 'Medium'
            
        all_problems.append({
            'problem_id': f'hard_{problem_id:04d}',
            'informal': problem,
            'difficulty': difficulty,
            'type': get_type_for_difficulty(difficulty),
            'grade_level': get_grade_for_difficulty(difficulty),
            'topic': classify_topic_realistic(problem)
        })
        problem_id += 1
    
    for i, (problem, difficulty) in enumerate(ambiguous_problems):
        all_problems.append({
            'problem_id': f'ambiguous_{i+1:04d}',
            'informal': problem,
            'difficulty': difficulty,
            'type': get_type_for_difficulty(difficulty),
            'grade_level': get_grade_for_difficulty(difficulty),
            'topic': classify_topic_realistic(problem)
        })
    
    random.shuffle(all_problems)
    
    df = pd.DataFrame(all_problems)
    output_path = os.path.join(DATA_DIR, 'math_dataset.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Dataset with {len(all_problems)} problems")
    print(f"Saved to: {output_path}")
    
    analyze_realistic_dataset(df)
    
    return df

def generate_realistic_easy_problems():

    problems = []
    
    easy_standard = [
        "What is 15 + 27?",
        "Calculate 8 × 9",
        "Find 144 ÷ 12",
        "What is 25% of 80?",
        "Convert 3/4 to a decimal",
        "What is 2³?",
        "Find the area of a square with side 6",
        "What is the perimeter of a rectangle: length 8, width 5?",
        "Round 3.67 to the nearest whole number",
        "How many minutes in 2.5 hours?"
    ]
    
    easy_borderline = [
        "Solve: 2x = 14",  
        "What is √16?",  
        "Find the area of a triangle with base 10 and height 6",  
        "Calculate 15% of 240",  
        "What is 7² - 3²?",  
        "Convert 5/8 to a percentage",  
        "Find the circumference of a circle with radius 4",  
        "What is the volume of a cube with side 5?",  
        "Solve: x + 15 = 23",  
        "Calculate the mean of: 12, 15, 18, 21, 24"  
    ]
    
    for i in range(200):
        a, b = random.randint(10, 99), random.randint(10, 99)
        problems.extend([
            f"What is {a} + {b}?",
            f"Calculate {a} - {b//2}",
            f"Find {random.randint(2,12)} × {random.randint(2,12)}"
        ])
    
    for i in range(100):
        side = random.randint(3, 15)
        length, width = random.randint(4, 12), random.randint(3, 10)
        problems.extend([
            f"Area of square with side {side}?",
            f"Perimeter of rectangle: {length} by {width}",
            f"What is {random.randint(2,8)}² ?"
        ])
    
    for i in range(100):
        pct = random.choice([10, 20, 25, 50, 75])
        num = random.randint(20, 200)
        problems.append(f"What is {pct}% of {num}?")
    
    all_easy = easy_standard * 10 + easy_borderline * 15 + problems
    
    return all_easy[:800]

def generate_realistic_medium_problems():

    problems = []
    
    medium_standard = [
        "Solve for x: 2x + 5 = 17",
        "Find the slope between (2, 3) and (6, 11)",
        "Factor x² + 7x + 12",
        "Calculate sin(30°)",
        "What is log₂(8)?",
        "Find the volume of a cylinder: radius 4, height 10",
        "Solve the system: x + y = 8, 2x - y = 1",
        "What is the derivative of x²?", 
        "Find the area of a circle with radius 7"
    ]
    
    medium_easy_border = [
        "Solve: 3x = 21",  
        "What is 8²?",  
        "Find 30% of 150",  
        "What is √25?",  
        "Calculate 12 × 15",  
    ]
    
    medium_hard_border = [
        "Find the limit: lim(x→2) (x²-4)/(x-2)",
        "Solve: x³ - 8 = 0", 
        "Find the derivative of sin(x)",  
        "What is the integral of 2x?", 
        "Prove that √2 is irrational", 
    ]
    
    for i in range(150):
        a = random.randint(2, 8)
        b = random.randint(1, 20)
        c = random.randint(10, 50)
        problems.extend([
            f"Solve: {a}x + {b} = {c}",
            f"Find x: {a}x - {b} = {c}",
            f"What is x if {a}(x + {b}) = {c}?"
        ])
    
    for i in range(100):
        r1, r2 = random.randint(1, 6), random.randint(1, 6)
        b_coeff = -(r1 + r2)
        c_coeff = r1 * r2
        problems.extend([
            f"Factor x² + {b_coeff}x + {c_coeff}",
            f"Solve x² + {b_coeff}x + {c_coeff} = 0"
        ])
    
    angles = [30, 45, 60, 90, 120, 150, 180]
    functions = ['sin', 'cos', 'tan']
    for i in range(80):
        angle = random.choice(angles)
        func = random.choice(functions)
        problems.append(f"Calculate {func}({angle}°)")
    
    for i in range(70):
        r = random.randint(3, 12)
        h = random.randint(4, 15)
        problems.extend([
            f"Volume of cylinder: radius {r}, height {h}",
            f"Surface area of sphere with radius {r}"
        ])
    
    all_medium = (medium_standard * 20 + 
                 medium_easy_border * 30 + 
                 medium_hard_border * 25 + 
                 problems)
    
    return all_medium[:800]

def generate_realistic_hard_problems():
    problems = []
    
    hard_standard = [
        "Find the derivative of f(x) = x³ + 2x² - 5x + 1",
        "Evaluate ∫(2x + 3)dx",
        "Solve the differential equation: dy/dx = 3y",
        "Find the eigenvalues of [[3, 1], [0, 2]]",
        "Prove that there are infinitely many prime numbers",
        "Calculate the limit: lim(x→0) sin(x)/x",
        "Find the Taylor series of e^x at x = 0",
        "Solve the PDE: ∂²u/∂x² + ∂²u/∂y² = 0",
        "Find the Fourier transform of f(x) = e^(-x²)"
    ]
    
    hard_medium_border = [
        "Find the derivative of x³",
        "What is ∫x dx?",
        "Solve: x² = 16",
        "Find the slope of y = 2x + 3",
        "Calculate the area under y = x from 0 to 2",  
    ]
    
    functions = [
        "x⁴ + 3x³ - 2x² + x - 5",
        "e^(2x)",
        "ln(x²)",
        "sin(x²)",
        "x²·e^x",
        "cos(3x)",
        "tan(x/2)",
        "x³·ln(x)"
    ]
    
    for i in range(200):
        func = random.choice(functions)
        problems.extend([
            f"Find the derivative of f(x) = {func}",
            f"Calculate ∫{func} dx",
            f"Find the second derivative of {func}"
        ])
    
    for i in range(100):
        k = random.randint(2, 6)
        problems.extend([
            f"Solve: dy/dx = {k}y",
            f"Find the solution to d²y/dx² + {k}y = 0",
            f"Solve the ODE: y' + {k}y = x"
        ])
    
    for i in range(100):
        a, b, c, d = random.randint(1, 5), random.randint(1, 5), random.randint(1, 5), random.randint(1, 5)
        problems.extend([
            f"Find eigenvalues of [[{a}, {b}], [{c}, {d}]]",
            f"Calculate det([[{a}, {b}], [{c}, {d}]])",
            f"Find the inverse of [[{a}, {b}], [{c}, {d}]]"
        ])
    
    proof_problems = [
        "Prove that √3 is irrational",
        "Show that the sum of angles in a triangle is 180°",
        "Prove the Pythagorean theorem",
        "Demonstrate that e is irrational",
        "Prove the Fundamental Theorem of Calculus",
        "Show that there are infinitely many primes",
        "Prove that π is transcendental",
        "Demonstrate the Intermediate Value Theorem"
    ]
    problems.extend(proof_problems * 10)
    
    all_hard = (hard_standard * 15 + 
               hard_medium_border * 40 + 
               problems)
    
    return all_hard[:800]

def generate_ambiguous_problems():

    ambiguous = [
        ("Solve: x + 7 = 15", "Easy"),  
        ("What is √36?", "Medium"),  
        ("Find 15% of 200", "Easy"), 
        ("Calculate 2³ + 3²", "Medium"),  
        
        ("Find the derivative of x²", "Medium"),  
        ("What is ∫x dx?", "Hard"),  
        ("Solve: x² - 9 = 0", "Medium"),  
        ("Find the area under y = 2x from 0 to 3", "Hard"),
        
        ("Calculate the volume of a sphere with radius 5", "Medium"),
        ("Find the distance between (0,0) and (3,4)", "Medium"),
        ("What is the slope of the line through (1,2) and (3,8)?", "Medium"),
        ("Solve the equation: 2^x = 8", "Medium"),
        
        
        ("Find the mean of: 5, 10, 15, 20, 25", "Easy"), 
        ("Calculate sin(45°)", "Medium"),  
        ("What is log₁₀(100)?", "Medium"),  
        ("Find the perimeter of a triangle with sides 3, 4, 5", "Easy"),  
        
      
        ("Solve: 3(x + 2) = 21", "Medium"),  
        ("What is the area of a circle with diameter 10?", "Medium"),  
        ("Calculate 2⁴ - 2³", "Easy"),  
        ("Find x: x/4 = 7", "Medium"),  
    ]
    
    return ambiguous

def classify_topic_realistic(problem_text):

    text = problem_text.lower()
    
    if random.random() < 0.1:
        return 'General'
    
    if any(word in text for word in ['derivative', 'integral', 'limit', 'calculus']):
        return 'Calculus'
    elif any(word in text for word in ['solve', 'equation', 'factor', 'x²', 'quadratic']):
        return 'Algebra'
    elif any(word in text for word in ['sin', 'cos', 'tan', '°']):
        return 'Trigonometry'
    elif any(word in text for word in ['area', 'volume', 'perimeter', 'circle', 'triangle']):
        return 'Geometry'
    elif any(word in text for word in ['matrix', 'eigenvalue', 'determinant']):
        return 'Linear Algebra'
    elif any(word in text for word in ['prove', 'theorem', 'proof']):
        return 'Proof'
    elif any(word in text for word in ['log', 'ln', 'exponential']):
        return 'Logarithms'
    elif any(word in text for word in ['mean', 'median', 'statistics']):
        return 'Statistics'
    elif any(word in text for word in ['%', 'percent']):
        return 'Percentages'
    elif any(word in text for word in ['+', 'add', 'sum', 'multiply', 'divide']):
        return 'Arithmetic'
    else:
        return 'General'

def get_type_for_difficulty(difficulty):
    if difficulty == 'Easy':
        return 'Elementary'
    elif difficulty == 'Medium':
        return 'High School'
    else:
        return 'College'

def get_grade_for_difficulty(difficulty):
    if difficulty == 'Easy':
        return 'K-8'
    elif difficulty == 'Medium':
        return '9-12'
    else:
        return 'College+'

def analyze_realistic_dataset(df):

    print(f"Total Problems: {len(df)}")
    
    duplicates = df['informal'].duplicated().sum()
    duplicate_rate = (duplicates / len(df)) * 100
    print(f"Duplicates: {duplicates} ({duplicate_rate:.1f}%)")
    
    difficulty_dist = df['difficulty'].value_counts()
    print(f"\nDifficulty Distribution:")
    for diff, count in difficulty_dist.items():
        percentage = (count / len(df)) * 100
        print(f"  {diff}: {count} ({percentage:.1f}%)")
    
    max_count = difficulty_dist.max()
    min_count = difficulty_dist.min()
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    print(f"Imbalance Ratio: {imbalance_ratio:.2f}")
    
    topic_dist = df['topic'].value_counts()
    print(f"\nTopic Distribution:")
    for topic, count in topic_dist.head(10).items():
        percentage = (count / len(df)) * 100
        print(f"  {topic}: {count} ({percentage:.1f}%)")
    
    df['text_length'] = df['informal'].str.len()
    df['word_count'] = df['informal'].str.split().str.len()
    
    print(f"\nText Quality:")
    print(f"Average length: {df['text_length'].mean():.1f} characters")
    print(f"Average words: {df['word_count'].mean():.1f}")
    print(f"Length std dev: {df['text_length'].std():.1f}")
    
  
    
    return df

if __name__ == "__main__":
  
    random.seed(42)
    np.random.seed(42)
    
    dataset = create_dataset()
    
    print(f"File: {os.path.join(DATA_DIR, 'math_dataset.csv')}")
    print(f"Size: {len(dataset)} problems")
