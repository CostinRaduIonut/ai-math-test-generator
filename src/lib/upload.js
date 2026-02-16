export async function uploadProblems(problems) {
  const response = await fetch("http://localhost:8000/classify-problem", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ problems })
  })

  if (!response.ok) {
    const errorData = await response.json()
    throw new Error(errorData.message || "Error")
  }

  return await response.json()
}
