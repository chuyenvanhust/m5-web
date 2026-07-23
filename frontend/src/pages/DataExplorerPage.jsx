import { useState } from 'react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import { Database } from 'lucide-react'
import SeriesSelector from '../components/SeriesSelector'
import { getSeriesPreview } from '../api/client'

export default function DataExplorerPage() {
  const [series,  setSeries]  = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)

  function handleSelect(item) {
    setSeries(item)
    setLoading(true)
    getSeriesPreview(item.item_id, item.store_id, 365)
      .then(d => setPreview(d.data))
      .catch(() => setPreview(null))
      .finally(() => setLoading(false))
  }

  return (
    <div className="flex flex-1 overflow-hidden">
      <aside className="w-72 bg-gray-900 border-r border-gray-800 flex flex-col overflow-y-auto flex-shrink-0">
        <div className="p-4">
          <SeriesSelector onChange={handleSelect} />
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto p-6">
        {!series && (
          <div className="flex flex-col items-center justify-center h-full text-center gap-3">
            <Database className="w-10 h-10 text-gray-600" />
            <p className="text-gray-400 text-sm">Chọn một series ở thanh bên để xem lịch sử bán hàng</p>
          </div>
        )}

        {series && (
          <div className="flex flex-col gap-4">
            <div>
              <h2 className="text-white font-bold text-lg">
                <span className="font-mono text-blue-300">{series.item_id}</span>
                {' / '}
                <span className="text-gray-300">{series.store_id}</span>
              </h2>
              <p className="text-gray-500 text-sm">365 ngày gần nhất</p>
            </div>

            <div className="bg-gray-900 rounded-xl border border-gray-800 p-4 min-h-[360px]">
              {loading && <p className="text-gray-500 text-sm">⏳ Đang tải...</p>}
              {!loading && preview?.length > 0 && (
                <ResponsiveContainer width="100%" height={340}>
                  <LineChart data={preview} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
                    <XAxis dataKey="date" tick={{ fill: '#9ca3af', fontSize: 11 }}
                      tickFormatter={d => d?.slice(5)} interval="preserveStartEnd" />
                    <YAxis tick={{ fill: '#9ca3af', fontSize: 11 }} width={40} />
                    <Tooltip contentStyle={{ background: '#111827', border: '1px solid #374151', fontSize: 12 }} />
                    <Line dataKey="sales" name="Sales" stroke="#3b82f6" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              )}
              {!loading && !preview?.length && (
                <p className="text-gray-500 text-sm">Không có dữ liệu để hiển thị.</p>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
