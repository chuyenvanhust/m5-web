import { useEffect, useState, useCallback } from 'react'
import { BarChart3, Play, RefreshCw, AlertTriangle, Database, Server } from 'lucide-react'
import {
  getBenchmarkSummary, runBenchmark,
  getStorageBenchmark, runStorageBenchmark,
} from '../api/client'

// ── Bảng so sánh model (accuracy + CPU/RAM/thời gian) ──────────────────────────
function ModelSummaryTable({ rows }) {
  if (!rows?.length) return null
  const hasWrmsse = rows.some(r => r.wrmsse != null)
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left border-collapse text-sm">
        <thead>
          <tr className="bg-gray-800 text-gray-300 text-xs uppercase tracking-wider">
            <th className="p-3 rounded-l">Model</th>
            <th className="p-3 text-right">MAE</th>
            <th className="p-3 text-right">RMSE</th>
            {hasWrmsse && (
              <th className="p-3 text-right" title="RMSSE có trọng số doanh thu (xấp xỉ Level-12 M5)">
                WRMSSE
              </th>
            )}
            <th className="p-3 text-right" title="LightGBM = 0 (pretrained, không train tại đây)">Train time (s)</th>
            <th className="p-3 text-right">Predict time (s)</th>
            <th className="p-3 text-right rounded-r">Peak RAM (MB)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className={`border-b border-gray-800 ${i % 2 ? 'bg-gray-900/40' : ''}`}>
              <td className="p-3 font-semibold text-blue-400 uppercase">{row.model}</td>
              <td className="p-3 text-right text-gray-200 font-mono">{row.mae ?? '—'}</td>
              <td className="p-3 text-right text-gray-200 font-mono">{row.rmse ?? '—'}</td>
              {hasWrmsse && (
                <td className="p-3 text-right text-emerald-400 font-mono font-semibold">
                  {row.wrmsse ?? '—'}
                </td>
              )}
              <td className="p-3 text-right text-amber-400 font-mono">{row.train_time_sec ?? '—'}</td>
              <td className="p-3 text-right text-amber-300 font-mono">{row.predict_time_sec ?? '—'}</td>
              <td className="p-3 text-right text-green-400 font-mono">{row.peak_memory_mb ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!hasWrmsse && (
        <p className="text-gray-500 text-xs mt-2">
          ⚠ Chưa có cột WRMSSE — hãy chạy lại "Chạy Benchmark".
        </p>
      )}
    </div>
  )
}

// ── Bảng so sánh storage engine ─────────────────────────────────────────────
function StorageTable({ rows }) {
  if (!rows?.length) return null
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left border-collapse text-sm">
        <thead>
          <tr className="bg-gray-800 text-gray-300 text-xs uppercase tracking-wider">
            <th className="p-3 rounded-l">Tác vụ</th>
            <th className="p-3 text-right">DuckDB (s)</th>
            <th className="p-3 text-right rounded-r">SQLite (s)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className={`border-b border-gray-800 ${i % 2 ? 'bg-gray-900/40' : ''}`}>
              <td className="p-3 text-gray-300">{row.task}</td>
              <td className="p-3 text-right text-blue-400 font-mono">{row.duckdb_sec}</td>
              <td className="p-3 text-right text-amber-400 font-mono">{row.sqlite_sec}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function BenchmarkDashboard() {
  const [summary, setSummary] = useState([])
  const [storage, setStorage] = useState([])
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [error,   setError]   = useState(null)

  const loadAll = useCallback(() => {
    setLoading(true)
    setError(null)
    Promise.allSettled([getBenchmarkSummary(), getStorageBenchmark()])
      .then(([sumRes, stoRes]) => {
        setSummary(sumRes.status === 'fulfilled' ? sumRes.value : [])
        setStorage(stoRes.status === 'fulfilled' ? stoRes.value : [])
      })
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadAll() }, [loadAll])

  async function handleRunBenchmark(size) {
    setRunning(true)
    setError(null)
    try {
      await runBenchmark(size)
      // Chạy nền — poll lại kết quả sau vài lần tùy theo size
      let attempts = 0
      let intervalMs = 30000
      let maxAttempts = 20
      if (size === 5) {
        intervalMs = 6000
        maxAttempts = 6
      } else if (size === 1000) {
        intervalMs = 60000
        maxAttempts = 60
      }

      const poll = setInterval(() => {
        loadAll()
        if (++attempts >= maxAttempts) clearInterval(poll)
      }, intervalMs)
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTimeout(() => setRunning(false), size === 5 ? 8000 : 15000)
    }
  }

  async function handleRunStorageBenchmark() {
    setRunning(true)
    try {
      await runStorageBenchmark()
      setTimeout(loadAll, 4000)
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTimeout(() => setRunning(false), 4000)
    }
  }

  return (
    <div className="mt-6 flex flex-col gap-4">
      {/* ── Model Benchmark: LightGBM (pretrained) vs ARIMA (tự train) ─────── */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
          <div className="flex items-center gap-2">
            <Server className="w-5 h-5 text-blue-400" />
            <h2 className="text-white font-bold text-lg">
              Model Benchmark — LightGBM (pretrained) vs ARIMA (tự train)
            </h2>
          </div>
          <button
            onClick={loadAll}
            disabled={loading}
            className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg
                       bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Tải lại
          </button>
        </div>

        <p className="text-gray-400 text-xs leading-relaxed mb-4">
          Chấm điểm cả 2 model trên 100 series đã chọn (stratified sample, xem
          <code className="mx-1 bg-gray-800 px-1 rounded">config/selected_series.csv</code>) trên tập 
          Validation (d_1914 - d_1941) vì tập Private không có ground-truth.
          LightGBM chạy chế độ Realtime Recursive Inference trên 13 pretrained models
          <code className="mx-1 bg-gray-800 px-1 rounded">models/pretrained/</code> — store nào chưa có pretrained model sẽ bị bỏ qua.
          ARIMA tự train trên từng series như bình thường.
        </p>

        {error && (
          <div className="flex items-center gap-2 bg-yellow-900/20 border border-yellow-700/40
                          text-yellow-300 text-sm px-4 py-2.5 rounded-lg mb-4">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            {error}
          </div>
        )}

        <div className="flex flex-wrap gap-2 mb-6">
          <button
            onClick={() => handleRunBenchmark(5)}
            disabled={running}
            className={`flex items-center gap-1.5 text-xs px-4 py-2.5 rounded-lg font-medium transition-colors ${
              running ? 'bg-gray-800 text-gray-500 opacity-50 cursor-not-allowed' :
              'bg-blue-600 hover:bg-blue-500 text-white'
            }`}
          >
            <BarChart3 className="w-4 h-4" />
            {running ? 'Đang chạy...' : 'Chạy nhanh (5 series)'}
          </button>
          <button
            onClick={() => handleRunBenchmark(100)}
            disabled={running}
            className={`flex items-center gap-1.5 text-xs px-4 py-2.5 rounded-lg font-medium transition-colors ${
              running ? 'bg-gray-800 text-gray-500 opacity-50 cursor-not-allowed' :
              'bg-blue-700 hover:bg-blue-600 text-white'
            }`}
          >
            <Play className="w-4 h-4" />
            {running ? 'Đang chạy...' : 'Chạy đủ 100 series'}
          </button>
          <button
            onClick={() => handleRunBenchmark(1000)}
            disabled={running}
            className={`flex items-center gap-1.5 text-xs px-4 py-2.5 rounded-lg font-medium transition-colors ${
              running ? 'bg-gray-800 text-gray-500 opacity-50 cursor-not-allowed' :
              'bg-purple-700 hover:bg-purple-600 text-white'
            }`}
          >
            <Play className="w-4 h-4" />
            {running ? 'Đang chạy...' : 'Chạy cực lớn (1000 series)'}
          </button>
          <span className="text-gray-500 text-xs self-center">
            Có thể chạy trực tiếp qua CLI:
            <code className="mx-1 bg-gray-800 px-1 rounded">BENCHMARK_SIZE=1000 python -m benchmark.run_benchmark</code>
          </span>
        </div>

        <h3 className="text-gray-300 font-semibold mb-3">Kết quả gần nhất</h3>
        {loading
          ? <p className="text-gray-500 text-sm">⏳ Đang tải kết quả...</p>
          : summary.length
            ? <ModelSummaryTable rows={summary} />
            : <p className="text-gray-500 text-sm">Chưa có kết quả — nhấn "Chạy nhanh" hoặc "Chạy đủ 100 series".</p>
        }
      </div>

      {/* ── Storage engine comparison ───────────────────────────────────────── */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
          <div className="flex items-center gap-2">
            <Database className="w-5 h-5 text-emerald-400" />
            <h2 className="text-white font-bold text-lg">
              Storage Engine — DuckDB vs SQLite
            </h2>
          </div>
          <button
            onClick={handleRunStorageBenchmark}
            disabled={running}
            className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg
                       bg-emerald-600 hover:bg-emerald-500 disabled:bg-gray-800
                       disabled:text-gray-500 text-white font-medium"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? 'Đang chạy...' : 'Chạy Storage Benchmark'}
          </button>
        </div>
        <p className="text-gray-400 text-xs leading-relaxed mb-4">
          So sánh tốc độ truy vấn trên toàn bộ 59M dòng: setup/init, single-series
          lookup, aggregate GROUP BY, full-dataset aggregation, multi-store scan.
        </p>
        {!loading && <StorageTable rows={storage} />}
        {!loading && storage.length === 0 && (
          <p className="text-gray-500 text-sm">Chưa có kết quả — nhấn "Chạy Storage Benchmark".</p>
        )}
      </div>
    </div>
  )
}
