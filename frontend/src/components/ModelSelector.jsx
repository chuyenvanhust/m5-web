import { useState, useEffect } from 'react'
import { getModels } from '../api/client'
import { Cpu } from 'lucide-react'

export default function ModelSelector({ onChange }) {
  const [models,   setModels]   = useState([])
  const [selected, setSelected] = useState(null)
  const [loading,  setLoading]  = useState(true)

  useEffect(() => {
    getModels()
      .then(list => {
        setModels(list)
        if (list.length > 0) {
          setSelected(list[0])
          onChange(list[0])
        }
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  function select(model) {
    setSelected(model)
    onChange(model)
  }

  if (loading) return (
    <div className="text-gray-400 text-sm">Đang load models...</div>
  )

  return (
    <div className="flex flex-col gap-3">
      <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
        Model
      </h3>
      <div className="flex flex-col gap-2">
        {models.map(model => (
          <button
            key={model.id}
            onClick={() => select(model)}
            className={`w-full text-left px-3 py-2.5 rounded-lg border text-sm
                        transition-colors ${
              selected?.id === model.id
                ? 'bg-blue-600 border-blue-500 text-white'
                : 'bg-gray-800 border-gray-700 text-gray-300 hover:bg-gray-700'
            }`}
          >
            <div className="flex items-center gap-2 font-medium">
              <Cpu className="w-3.5 h-3.5 flex-shrink-0" />
              {model.name}
            </div>
            <div className="text-xs mt-1 opacity-70 leading-snug">
              {model.description}
            </div>
          </button>
        ))}
      </div>
    </div>
  )
}
