import React, { useState } from "react";
import "../styles/style.css"; 
import { Link } from "react-router-dom";

async function uploadProblems(problem) {
  const response = await fetch("http://localhost:8000/classify-problem", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ problem }), // nu problems
  });

  if (!response.ok) {
    throw new Error("Classification error. Please check the server.");
  }

  return await response.json();
}


function getDifficultyColorClass(level) {
  switch (level) {
    case "Easy":
      return "difficulty-easy";
    case "Medium":
      return "difficulty-medium";
    case "Hard":
      return "difficulty-hard";
    default:
      return "";
  }
}

export default function UploadProblems() {
  const [problemsInput, setProblemsInput] = useState("");
  const [classifiedResults, setClassifiedResults] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleClassifyProblems = async () => {
    setIsLoading(true);
    setClassifiedResults(null);
    setError(null);

    const problems = problemsInput
      .split("\n")
      .map((p) => p.trim())
      .filter((p) => p.length > 0);

    if (problems.length === 0) {
      setError("Please enter a problem.");
      setIsLoading(false);
      return;
    }

    try {
      const results = await uploadProblems(problems[0]); 
      setClassifiedResults([results]); 

    } catch (err) {
      setError(err.message || "Unknown Error.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="container-custom">
      <div className="card-custom">
        <h2 className="title-custom">Add New Problems</h2>
        <p className="description-custom">
  Write the math problems, one per line, to be classified (Easy / Medium / Hard).</p>

        <textarea
          className="textarea-custom"
          placeholder={`Ex: What is 2 + 2?\nSolve the equation x^2 - 9 = 0.\nProve Fermat's Theorem.`}
          value={problemsInput}
          onChange={(e) => setProblemsInput(e.target.value)}
          rows={8}
        />

        <button
          onClick={handleClassifyProblems}
          disabled={isLoading}
          className="button-custom"
        >
          {isLoading ? "Classification Results" : "Classify the Problems"}
        </button>
        <Link to="/">
          <button className="button-custom">Back</button>
        </Link>
        <Link to="/students-testing">
          <button className="button-custom">Test</button>
        </Link>

        {isLoading && <p className="processing-custom">Loading...</p>}

        {error && (
          <div className="error-box-custom">
            <strong>Error:</strong>
            <p>{error}</p>
          </div>
        )}

        {classifiedResults && (
          <div className="mt-4">
            <h3 className="subtitle-custom">Classification Results</h3>
            {classifiedResults.map((result, index) => (
              <div key={index} className="result-card-custom">
                <p>
                  <strong>Problem:</strong> {result.problem_text}
                </p>
                <p>
                  <strong>Predicted Difficulty:</strong>{" "}
                  <span className={getDifficultyColorClass(result.predicted_difficulty)}>
                    {result.predicted_difficulty}
                  </span>
                </p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
