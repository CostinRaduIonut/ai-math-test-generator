import React, { useState } from "react"
import { Link } from "react-router-dom"
import Button from "../components/ui/button"
import Card from "../components/ui/card"
import RadioGroup from "../components/ui/radio-group"
import "../styles/style.css"; 
import axios from "axios"

const HomeContent=()=> {
  const [problemsInput, setProblemsInput] = useState("")
  const [classifiedResults, setClassifiedResults] = useState(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)

  
  return (
    <div className="container-custom">
      <div className="card-custom">
        <h2 className="title-custom">AI Application - Math Tests</h2>
        <p className="description-custom">Choose an option to begin.</p>

        <div className="flex flex-col gap-4 mb-4">
          <Link to="/upload-problems">
            <button className="button-custom">Add New Problems</button>
          </Link>
          <Link to="/students-testing">
            <button className="button-custom">Test the Students</button>
          </Link>
          
        </div>

        {error && (
          <div className="error-box-custom">
            <p className="font-semibold">Error:</p>
            <p>{error}</p>
          </div>
        )}

        {classifiedResults && (
          <div className="space-y-6">
            <hr className="my-6 border-gray-300" />
            <h3 className="subtitle-custom">Classification Results</h3>
            <div className="space-y-4">
              {classifiedResults.map((result, index) => (
                <div key={index} className="result-card-custom">
                  <p className="font-semibold text-gray-700">Problem:</p>
                  <p className="mb-2">{result.problem_text}</p>
                  <p className="font-semibold text-gray-700">Predicted Difficulty:</p>
                  <p className={`text-lg font-bold difficulty-${result.predicted_difficulty.toLowerCase()}`}>
                    {result.predicted_difficulty}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
export default HomeContent