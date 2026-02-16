import pandas as pd
import os
import sys
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from uuid import uuid4
from typing import List, Optional
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import test_model 

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
NEW_PROBLEMS_CSV = os.path.join(DATA_DIR, "new_problems_to_classify.csv")

app = FastAPI(
    title="Math Problem Difficulty Classifier API",
    description="API for classifying math problems by difficulty using an LSTM model.",
    version="1.0.0",
)

origins = [
    "http://localhost:3000",      
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ml_model = None
ml_tokenizer = None

@app.on_event("startup")
async def load_ml_artifacts():
    global ml_model, ml_tokenizer
    logger.info("Loading model and tokenizer...")
    try:
        ml_model, ml_tokenizer = test_model.load_classifier_artifacts()
        logger.info("ML model and tokenizer loaded successfully.")
    except (FileNotFoundError, Exception) as e:
        logger.error(f"Could not load ML model artifacts: {e}")

class ProblemRequest(BaseModel):
    problem: str = Field(..., min_length=1, max_length=1000, description="Math problem to classify")

class ProblemList(BaseModel):
    problems: List[str] = Field(..., min_items=1, max_items=100, description="List of math problems to classify")

class ClassificationResult(BaseModel):
    id: str
    problem_text: str
    predicted_difficulty: str
    confidence: float
    probabilities: dict
    timestamp: str

class SingleClassificationResult(BaseModel):
    problem_text: str
    predicted_difficulty: str
    confidence: float
    probabilities: dict
    normalized_confidence: Optional[float] = None
    entropy: Optional[float] = None

# @app.post("/classify-problem", response_model=SingleClassificationResult)
# async def classify_single_problem(problem_request: ProblemRequest):

#     if ml_model is None or ml_tokenizer is None:
#         raise HTTPException(
#             status_code=503, 
#             detail="ML model not loaded. Please train the model first."
#         )
    
#     try:
#         problem_text = problem_request.problem.strip()
        
#         result = test_model.predict_difficulty(problem_text, ml_model, ml_tokenizer)
        
#         logger.info(f"Classified problem: '{problem_text[:50]}...' -> {result['difficulty']} ({result['confidence']:.2%})")
        
#         return SingleClassificationResult(
#             problem_text=problem_text,
#             predicted_difficulty=result['difficulty'],
#             confidence=result['confidence'],
#             probabilities=result['probabilities'],
#             normalized_confidence=result.get('normalized_confidence'),
#             entropy=result.get('entropy')
#         )
        
#     except Exception as e:
#         logger.error(f"Error classifying problem: {e}")
#         raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")
@app.post("/classify-problem", response_model=SingleClassificationResult)
async def classify_single_problem(problem_request: ProblemRequest):

    if ml_model is None or ml_tokenizer is None:
        raise HTTPException(
            status_code=503, 
            detail="ML model not loaded. Please train the model first."
        )
    
    try:
        problem_text = problem_request.problem.strip()
        result = test_model.predict_difficulty(problem_text, ml_model, ml_tokenizer)
        
        logger.info(f"Classified problem: '{problem_text[:50]}...' -> {result['difficulty']} ({result['confidence']:.2%})")

        # --- Adăugăm salvare în CSV ---
        row = {
            "id": str(uuid4()),
            "problem_text": problem_text,
            "predicted_difficulty": result['difficulty'],
            "confidence": result['confidence'],
            "probabilities_easy": result['probabilities'].get("Easy", None),
            "probabilities_medium": result['probabilities'].get("Medium", None),
            "probabilities_hard": result['probabilities'].get("Hard", None),
            "timestamp": datetime.now().isoformat()
        }

        # Dacă fișierul nu există, creăm DataFrame cu header
        if not os.path.exists(NEW_PROBLEMS_CSV):
            df = pd.DataFrame([row])
            df.to_csv(NEW_PROBLEMS_CSV, index=False)
        else:
            df = pd.DataFrame([row])
            df.to_csv(NEW_PROBLEMS_CSV, mode='a', header=False, index=False)
        # ------------------------------

        return SingleClassificationResult(
            problem_text=problem_text,
            predicted_difficulty=result['difficulty'],
            confidence=result['confidence'],
            probabilities=result['probabilities'],
            normalized_confidence=result.get('normalized_confidence'),
            entropy=result.get('entropy')
        )
        
    except Exception as e:
        logger.error(f"Error classifying problem: {e}")
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")


@app.get("/problems-by-difficulty")
def get_problems_by_difficulty(difficulty: str = Query(..., regex="^(Easy|Medium|Hard)$")):

    try:
        if not os.path.exists(NEW_PROBLEMS_CSV):
            raise HTTPException(status_code=404, detail="No classified problems found. Classify some problems first.")
            
        df = pd.read_csv(NEW_PROBLEMS_CSV)
        
        if df.empty:
            return {"problems": [], "count": 0}
        
        filtered = df[df["predicted_difficulty"].str.lower() == difficulty.lower()]
        
        result_data = filtered.to_dict(orient="records")
        
        return {
            "problems": result_data,
            "count": len(result_data),
            "difficulty": difficulty,
            "total_problems": len(df)
        }
        
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="CSV file not found. Classify some problems first.")
    except Exception as e:
        logger.error(f"Error retrieving problems by difficulty: {e}")
        raise HTTPException(status_code=500, detail=f"Error retrieving problems: {str(e)}")

@app.get("/statistics")
def get_classification_statistics():
    try:
        if not os.path.exists(NEW_PROBLEMS_CSV):
            return {
                "total_problems": 0,
                "difficulty_distribution": {},
                "average_confidence": 0,
                "message": "No problems classified yet"
            }
            
        df = pd.read_csv(NEW_PROBLEMS_CSV)
        
        if df.empty:
            return {
                "total_problems": 0,
                "difficulty_distribution": {},
                "average_confidence": 0,
                "message": "No problems in database"
            }
        
        total_problems = len(df)
        difficulty_dist = df['predicted_difficulty'].value_counts().to_dict()
        avg_confidence = df['confidence'].mean() if 'confidence' in df.columns else 0
        
        recent_problems = df.tail(10)[['problem_text', 'predicted_difficulty', 'confidence']].to_dict(orient='records')
        
        return {
            "total_problems": total_problems,
            "difficulty_distribution": difficulty_dist,
            "average_confidence": round(avg_confidence, 3),
            "recent_problems": recent_problems,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=f"Error retrieving statistics: {str(e)}")

@app.get("/health")
async def health_check():
    model_status = "loaded" if ml_model is not None and ml_tokenizer is not None else "not_loaded"
    
    return {
        "status": "healthy",
        "model_status": model_status,
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }

@app.delete("/clear-data")
async def clear_classified_data():
    try:
        if os.path.exists(NEW_PROBLEMS_CSV):
            os.remove(NEW_PROBLEMS_CSV)
            logger.info("Classified problems data cleared")
            return {"message": "All classified problems data cleared successfully"}
        else:
            return {"message": "No data to clear"}
    except Exception as e:
        logger.error(f"Error clearing data: {e}")
        raise HTTPException(status_code=500, detail=f"Error clearing data: {str(e)}")

@app.get("/")
async def root():
    return {
        "message": "Welcome to the Math Problem Difficulty Classifier API!",
        "version": "1.0.0",
        "endpoints": {
            "classify_single": "/classify-problem",
            "classify_batch": "/classify-problems", 
            "get_by_difficulty": "/problems-by-difficulty",
            "statistics": "/statistics",
            "health": "/health"
        },
        "model_status": "loaded" if ml_model is not None else "not_loaded"
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )
