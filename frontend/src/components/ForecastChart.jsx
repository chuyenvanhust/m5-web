import {
  ComposedChart, Line, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine
} from 'recharts'
import { TrendingUp, AlertCircle } from 'lucide-react'

// ── Tooltip tuỳ chỉnh ─────────────────────────────────────────────────────────
function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-gray-900 border border-gray-700 rounded-lg p-3 text-xs shadow-xl">
      <p className="text-gray-400 mb-2 font-medium">{label}</p>
      {payload.map((entry, i) => (
        <div key={i} className="flex items-center gap-2 mb-1">
          <div className="w-2 h-2 rounded-full" style={{ background: entry.color }} />
          <span className="text-gray-300">{entry.name}:</span>
          <span className="text-white font-mono font-semibold">
            {typeof entry.value === 'number' ? entry.value.toFixed(2) : entry.value}
          </span>
        </div>
      ))}
    </div>
  )
}

// ── Metrics card ──────────────────────────────────────────────────────────────
function MetricsBar({ metrics, modelName }) {
  if (!metrics || Object.keys(metrics).length === 0) return null
  const items = [
    { key: 'mae',   label: 'MAE',   help: 'Mean Absolute Error — trung bình sai số tuyệt đối' },
    { key: 'rmse',  label: 'RMSE',  help: 'Root Mean Squared Error — phạt nặng các sai số lớn' },
    {
      key: 'rmsse', label: 'RMSSE',
      help: 'Root Mean Squared Scaled Error (M5 official metric). <1.0 = tốt hơn naive forecast. Không bị ảnh hưởng bởi zeros.',
    },
    { key: 'mape',  label: 'MAPE',  help: 'Mean Absolute Percentage Error — ⚠ Không đáng tin trên series có nhiều giá trị 0', suffix: '%' },
  ]
  return (
    <div className="flex gap-3 mb-4 flex-wrap">
      {items.filter(m => metrics[m.key] != null).map(m => (
        <div key={m.key}
             className="bg-gray-800 border border-gray-700 rounded-lg px-4 py-2.5 flex-1 min-w-[100px]">
          <div className="text-gray-400 text-xs mb-1">{m.label}</div>
          <div className="text-white font-mono font-bold text-lg">
            {m.key === 'mape'  ? metrics[m.key]?.toFixed(1)
           : m.key === 'rmsse' ? metrics[m.key]?.toFixed(4)
           :                     metrics[m.key]?.toFixed(3)}
            {m.suffix && <span className="text-sm ml-0.5">{m.suffix}</span>}
          </div>
          <div className="text-gray-500 text-xs">{m.help}</div>
        </div>
      ))}
      <div className="bg-gray-800 border border-gray-700 rounded-lg px-4 py-2.5 flex-1 min-w-[100px]">
        <div className="text-gray-400 text-xs mb-1">Model</div>
        <div className="text-blue-400 font-semibold text-sm">{modelName}</div>
      </div>
    </div>
  )
}

// ── Main chart ────────────────────────────────────────────────────────────────
export default function ForecastChart({ data }) {
  if (!data) return null

  const { history, forecast, actual, metrics, model_name,
          item_id, store_id } = data

  // Merge tất cả data points vào 1 array cho chart
  const chartData = [
    ...history.map(d => ({
      date:    d.date,
      history: d.sales,
    })),
    ...forecast.map((d, i) => ({
      date:     d.date,
      forecast: d.forecast,
      actual:   actual?.[i]?.actual ?? null,
    })),
  ]

  // Tìm ngày phân cách train / forecast
  const splitDate = forecast[0]?.date

  return (
    <div className="flex flex-col gap-4 h-full">

      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <TrendingUp className="w-5 h-5 text-blue-400" />
            <h2 className="text-white font-bold text-lg">Forecast Result</h2>
          </div>
          <p className="text-gray-400 text-sm">
            <span className="font-mono text-blue-300">{item_id}</span>
            {' / '}
            <span className="text-gray-300">{store_id}</span>
            {' — '}
            <span className="text-gray-400">{forecast.length} ngày dự báo</span>
          </p>
        </div>
        {actual?.length > 0 && (
          <div className="flex items-center gap-1.5 bg-green-900/30 border border-green-700/50
                          text-green-400 text-xs px-3 py-1.5 rounded-full">
            <div className="w-1.5 h-1.5 bg-green-400 rounded-full" />
            Có actual để so sánh
          </div>
        )}
      </div>

      {/* Metrics */}
      <MetricsBar metrics={metrics} modelName={model_name} />

      {/* Chart chính */}
      <div className="bg-gray-900 rounded-xl border border-gray-800 p-4 flex-1 min-h-[320px]">
        <ResponsiveContainer width="100%" height={320}>
          <ComposedChart data={chartData}
                         margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
            <XAxis
              dataKey="date"
              tick={{ fill: '#9ca3af', fontSize: 11 }}
              tickFormatter={d => d?.slice(5)}   // hiện MM-DD
              interval="preserveStartEnd"
            />
            <YAxis
              tick={{ fill: '#9ca3af', fontSize: 11 }}
              tickFormatter={v => v.toFixed(0)}
              width={40}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend
              wrapperStyle={{ fontSize: 12, paddingTop: 8 }}
              formatter={v => <span style={{ color: '#d1d5db' }}>{v}</span>}
            />

            {/* Đường phân cách train/forecast */}
            {splitDate && (
              <ReferenceLine
                x={splitDate}
                stroke="#6b7280"
                strokeDasharray="4 2"
                label={{
                  value: 'Forecast start',
                  fill: '#9ca3af',
                  fontSize: 11,
                  position: 'insideTopRight',
                }}
              />
            )}

            {/* Historical sales — bar */}
            <Bar
              dataKey="history"
              name="Historical"
              fill="#3b82f6"
              opacity={0.5}
              maxBarSize={6}
            />

            {/* Actual sau forecast (nếu có) */}
            {actual?.length > 0 && (
              <Line
                dataKey="actual"
                name="Actual"
                stroke="#22c55e"
                strokeWidth={2}
                dot={{ r: 3, fill: '#22c55e' }}
                connectNulls={false}
              />
            )}

            {/* Forecast line */}
            <Line
              dataKey="forecast"
              name="Forecast"
              stroke="#f59e0b"
              strokeWidth={2.5}
              dot={{ r: 3.5, fill: '#f59e0b' }}
              strokeDasharray="5 2"
              connectNulls={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Bảng chi tiết forecast */}
      <ForecastTable forecast={forecast} actual={actual} />
    </div>
  )
}

// ── Bảng forecast chi tiết ────────────────────────────────────────────────────
function ForecastTable({ forecast, actual }) {
  if (!forecast?.length) return null
  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 overflow-hidden">
      <div className="px-4 py-3 border-b border-gray-800">
        <h3 className="text-gray-300 text-sm font-semibold">Chi tiết dự báo</h3>
      </div>
      <div className="overflow-x-auto max-h-52 overflow-y-auto">
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-gray-800">
            <tr>
              <th className="px-4 py-2 text-left text-gray-400 font-medium">Ngày</th>
              <th className="px-4 py-2 text-right text-gray-400 font-medium">Forecast</th>
              {actual?.length > 0 && (
                <>
                  <th className="px-4 py-2 text-right text-gray-400 font-medium">Actual</th>
                  <th className="px-4 py-2 text-right text-gray-400 font-medium">Error</th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {forecast.map((row, i) => {
              const act = actual?.[i]?.actual
              const err = act != null ? (row.forecast - act).toFixed(2) : null
              const errColor = err == null
                ? '' : parseFloat(err) > 0
                  ? 'text-red-400' : 'text-green-400'
              return (
                <tr key={i} className={i % 2 === 0 ? 'bg-gray-900' : 'bg-gray-800/50'}>
                  <td className="px-4 py-2 text-gray-300 font-mono">{row.date}</td>
                  <td className="px-4 py-2 text-right text-yellow-400 font-mono font-semibold">
                    {row.forecast.toFixed(1)}
                  </td>
                  {actual?.length > 0 && (
                    <>
                      <td className="px-4 py-2 text-right text-green-400 font-mono">
                        {act != null ? act.toFixed(1) : '—'}
                      </td>
                      <td className={`px-4 py-2 text-right font-mono ${errColor}`}>
                        {err != null ? (parseFloat(err) > 0 ? `+${err}` : err) : '—'}
                      </td>
                    </>
                  )}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}