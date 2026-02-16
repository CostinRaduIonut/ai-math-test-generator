import React from "react"

export default function Button({ children, onClick, className = "", type = "button", variant = "default" }) {
  const base = "px-4 py-2 rounded font-semibold"
  const styles = {
    default: "bg-blue-500 text-white hover:bg-blue-600",
    outline: "border border-gray-500 text-gray-700 hover:bg-gray-100",
  }

  return (
    <button type={type} onClick={onClick} className={`${base} ${styles[variant]} ${className}`}>
      {children}
    </button>
  )
}
