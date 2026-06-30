import { Info } from 'lucide-react'

export default function ParamPanel({ schema, values, onChange }) {
  if (!schema || Object.keys(schema).length === 0) return null

  function update(key, value) {
    onChange({ ...values, [key]: value })
  }

  function reset() {
    const defaults = Object.fromEntries(
      Object.entries(schema).map(([k, v]) => [k, v.default])
    )
    onChange(defaults)
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex justify-between items-center">
        <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
          Parameters
        </h3>
        <button
          onClick={reset}
          className="text-xs text-gray-400 hover:text-gray-200 transition-colors"
        >
          Reset
        </button>
      </div>

      {Object.entries(schema).map(([key, meta]) => (
        <ParamField
          key={key}
          paramKey={key}
          meta={meta}
          value={values[key] ?? meta.default}
          onChange={val => update(key, val)}
        />
      ))}
    </div>
  )
}

function ParamField({ paramKey, meta, value, onChange }) {
  const { type, label, help, min, max, step, options } = meta

  return (
    <div className="bg-gray-800 rounded px-3 py-2 border border-gray-700">
      <div className="flex justify-between items-center mb-1">
        <label className="text-gray-300 text-xs font-medium">{label}</label>
        <div className="flex items-center gap-1.5">
          {help && (
            <div className="group relative">
              <Info className="w-3 h-3 text-gray-500 cursor-help" />
              <div className="absolute right-0 bottom-5 w-48 bg-gray-900 text-gray-300
                              text-xs rounded p-2 border border-gray-700 hidden
                              group-hover:block z-50 leading-snug">
                {help}
              </div>
            </div>
          )}
          <span className="text-blue-400 text-xs font-mono min-w-[40px] text-right">
            {type === 'float' ? Number(value).toFixed(3) : value}
          </span>
        </div>
      </div>

      {(type === 'int' || type === 'float') && (
        <>
          <input
            type="range"
            min={min} max={max}
            step={type === 'float' ? (step ?? 0.001) : 1}
            value={value}
            onChange={e => onChange(
              type === 'float' ? parseFloat(e.target.value) : parseInt(e.target.value)
            )}
            className="w-full h-1.5 bg-gray-600 rounded appearance-none cursor-pointer
                       accent-blue-500"
          />
          <div className="flex justify-between text-gray-500 text-xs mt-0.5">
            <span>{min}</span>
            <span>{max}</span>
          </div>
        </>
      )}

      {type === 'select' && (
        <select
          value={value}
          onChange={e => onChange(e.target.value)}
          className="w-full bg-gray-700 text-gray-200 text-xs rounded px-2 py-1
                     border border-gray-600 focus:outline-none focus:border-blue-500"
        >
          {(options ?? []).map(opt => (
            <option key={opt} value={opt}>{opt}</option>
          ))}
        </select>
      )}

      {type === 'bool' && (
        <label className="flex items-center gap-2 cursor-pointer">
          <div
            onClick={() => onChange(!value)}
            className={`w-8 h-4 rounded-full transition-colors ${
              value ? 'bg-blue-500' : 'bg-gray-600'
            } relative`}
          >
            <div className={`absolute top-0.5 w-3 h-3 bg-white rounded-full
                             transition-transform ${
              value ? 'translate-x-4' : 'translate-x-0.5'
            }`} />
          </div>
          <span className="text-gray-400 text-xs">{value ? 'On' : 'Off'}</span>
        </label>
      )}
    </div>
  )
}
