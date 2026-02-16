import { useState, useEffect } from "react";
import { Link } from "react-router-dom";
import Button from "../components/ui/button";
import Card, {
  CardContent,
  CardHeader,
  CardTitle,
} from "../components/ui/card";
import RadioGroup from "../components/ui/radio-group";
import "../styles/style.css";

export default function StudentsTesting() {
  const [selectedDifficulty, setSelectedDifficulty] = useState("Easy");
  const [problems, setProblems] = useState([]);
  const [statistics, setStatistics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [statsLoading, setStatsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [showStats, setShowStats] = useState(false);

  const fetchProblems = async () => {
    setLoading(true);
    setError(null);

    try {
      console.log(`Fetching problems for difficulty: ${selectedDifficulty}`);

      const response = await fetch(
        `http://localhost:8000/problems-by-difficulty?difficulty=${selectedDifficulty}`,
        {
          method: "GET",
          headers: {
            "Content-Type": "application/json",
          },
        }
      );

      console.log("Response status:", response.status);

      if (!response.ok) {
        const errorText = await response.text();
        console.error("Error response:", errorText);
        throw new Error(`HTTP ${response.status}: ${errorText}`);
      }

      const data = await response.json();
      console.log("Received data:", data);

      setProblems(data.problems || []);

      if (data.problems?.length === 0) {
        setError(
          `No problems found for difficulty: ${selectedDifficulty}. Try classifying some problems first.`
        );
      }
    } catch (err) {
      console.error("Fetch error:", err);
      setError(err.message || "Unknown error occurred");
    } finally {
      setLoading(false);
    }
  };

  const fetchStatistics = async () => {
    setStatsLoading(true);
    setError(null);

    try {
      console.log("Fetching statistics...");

      const response = await fetch("http://localhost:8000/statistics", {
        method: "GET",
        headers: {
          "Content-Type": "application/json",
        },
      });

      console.log("Stats response status:", response.status);

      if (!response.ok) {
        const errorText = await response.text();
        console.error("Stats error response:", errorText);
        throw new Error(`HTTP ${response.status}: ${errorText}`);
      }

      const data = await response.json();
      console.log("Statistics data:", data);

      setStatistics(data);
      setShowStats(true);
    } catch (err) {
      console.error("Statistics fetch error:", err);
      setError(err.message || "Failed to fetch statistics");
    } finally {
      setStatsLoading(false);
    }
  };

  const checkAPIHealth = async () => {
    try {
      const response = await fetch("http://localhost:8000/health");
      const health = await response.json();
      console.log("API Health:", health);

      if (health.model_status !== "loaded") {
        setError("ML model is not loaded. Please train the model first.");
      }
    } catch (err) {
      console.error("Health check failed:", err);
      setError(
        "Cannot connect to API. Make sure the server is running on http://localhost:8000"
      );
    }
  };

  useEffect(() => {
    checkAPIHealth();
  }, []);

  return (
    <div className="container-custom">
      <Card className="card-custom">
        <CardHeader>
          <CardTitle className="title-custom">Test the Students</CardTitle>
          <p className="description-custom">
            Select the difficulty level for the test you want to generate.
          </p>
        </CardHeader>

        <CardContent>
          <div className="space-y-6">
            <RadioGroup
              options={[
                { label: "Easy", value: "Easy" },
                { label: "Medium", value: "Medium" },
                { label: "Hard", value: "Hard" },
              ]}
              selected={selectedDifficulty}
              onChange={setSelectedDifficulty}
            />

            <div className="subtitle-custom">
              Selected Difficulty:
              <span
                className={`capitalize difficulty-${selectedDifficulty.toLowerCase()} ml-2 font-semibold`}
              >
                {selectedDifficulty}
              </span>
            </div>

            <div className="flex justify-center gap-4 flex-wrap">
              <Button
                onClick={fetchProblems}
                disabled={loading}
                className="button-custom"
              >
                {loading ? "Loading..." : "Display Problems"}
              </Button>

              <Button
                onClick={fetchStatistics}
                disabled={statsLoading}
                variant="outline"
                className="button-custom bg-transparent"
              >
                {statsLoading ? "Loading..." : "Show Statistics"}
              </Button>

              <Link to="/">
                <Button variant="ghost" className="button-custom">
                  Back
                </Button>
              </Link>
            </div>

            {error && (
              <div className="error-box-custom">
                <p className="font-semibold">Error:</p>
                <p>{error}</p>
                <Button
                  onClick={checkAPIHealth}
                  variant="outline"
                  size="sm"
                  className="mt-2 bg-transparent"
                >
                  Check API Status
                </Button>
              </div>
            )}

            {loading && (
              <p className="processing-custom">Loading problems...</p>
            )}
            {statsLoading && (
              <p className="processing-custom">Loading statistics...</p>
            )}

            {showStats && statistics && (
              <Card className="mt-6">
                <CardHeader>
                  <div className="flex justify-between items-center">
                    <CardTitle className="text-lg">
                      Statistics Dashboard
                    </CardTitle>
                    <Button
                      onClick={() => setShowStats(false)}
                      variant="ghost"
                      size="sm"
                    >
                      ✕ Close
                    </Button>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="bg-blue-50 p-4 rounded-lg">
                      <h4 className="font-semibold mb-2 text-blue-800">
                        Overview
                      </h4>
                      <p className="text-blue-700">
                        Total Problems:{" "}
                        <span className="font-bold text-blue-900">
                          {statistics.total_problems}
                        </span>
                      </p>
                      
                    </div>

                    <div className="bg-green-50 p-4 rounded-lg">
                      <h4 className="font-semibold mb-2 text-green-800">
                        Difficulty Distribution
                      </h4>
                      <div className="space-y-1">
                        <p className="text-green-700">
                          Easy:{" "}
                          <span className="font-bold text-green-900">
                            {statistics.difficulty_distribution?.Easy || 0}
                          </span>
                        </p>
                        <p className="text-yellow-700">
                          Medium:{" "}
                          <span className="font-bold text-yellow-900">
                            {statistics.difficulty_distribution?.Medium || 0}
                          </span>
                        </p>
                        <p className="text-red-700">
                          Hard:{" "}
                          <span className="font-bold text-red-900">
                            {statistics.difficulty_distribution?.Hard || 0}
                          </span>
                        </p>
                      </div>
                    </div>
                  </div>

                 
                </CardContent>
              </Card>
            )}

            {problems.length > 0 && (
              <div className="scroll-box">
                <h3 className="subtitle-custom">
                  Problems Found: ({problems.length} total)
                </h3>
                <div className="space-y-3 max-h-96 overflow-y-auto">
                  {problems.map((item) => (
                    <Card
                      key={item.id}
                      className="p-4 hover:shadow-md transition-shadow"
                    >
                      <div className="flex justify-between items-start">
                        <span
                          className={`difficulty-${item.predicted_difficulty.toLowerCase()} px-2 py-1 rounded text-xs font-semibold`}
                        >
                          {item.predicted_difficulty}:
                        </span>
                        {item.problem_text}

                        <div className="text-right text-sm">
                          <p className="text-gray-600 mt-1">
                            Confidence: {(item.confidence * 100).toFixed(1)}%{" "}
                          </p>
                        </div>
                      </div>
                      <p className="text-xs text-gray-500 mt-2 border-t pt-2">
                        Added: {new Date(item.timestamp).toLocaleString()}
                      </p>
                    </Card>
                  ))}
                </div>
              </div>
            )}

            {!loading && problems.length === 0 && !error && (
              <div className="text-center py-8 text-gray-500 bg-gray-50 rounded-lg">
                <p className="text-lg font-medium">
                  No problems found for {selectedDifficulty} difficulty.
                </p>
                <p className="text-sm mt-2">
                  Try classifying some problems first using the classification
                  endpoint.
                </p>

              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
