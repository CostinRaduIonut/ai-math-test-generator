import React from "react"
import Label from "./label"

export default function RadioGroup({ options, selected, onChange }) {
  return (
    <div className="flex flex-col space-y-3">
      {options.map((opt, index) => (
        <div key={index} className="flex items-center space-x-2">
          <input
            type="radio"
            id={`radio-${index}`}
            name="difficulty"
            value={opt.value}
            checked={selected === opt.value}
            onChange={() => onChange(opt.value)}
          />
          <Label htmlFor={`radio-${index}`}>{opt.label}</Label>
        </div>
      ))}
    </div>
  )
}
