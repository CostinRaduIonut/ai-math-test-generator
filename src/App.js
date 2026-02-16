import React, { useState } from "react"
import {
  BrowserRouter as Router,
  Routes,
  Route,
  Link,
} from "react-router-dom"
import axios from "axios"

import UploadProblems from "./components/UploadProblems"
import StudentsTesting from "./components/StudentsTesting"
import Card from "./components/ui/card"
import Button from "./components/ui/button"
import "./styles/style.css"
import HomeContent from "./components/HomeContent"


export default function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<HomeContent />} />
        <Route path="/upload-problems" element={<UploadProblems />} />
        <Route path="/students-testing" element={<StudentsTesting />} />
      </Routes>
    </Router>
  )
}
