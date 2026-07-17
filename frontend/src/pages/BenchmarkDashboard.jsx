import { useEffect, useState, useCallback } from 'react'
import { BarChart3, Play, RefreshCw, AlertTriangle, Database } from 'lucide-react'
import {
  getBenchmarkSummary, runBenchmark,
  getStorageBenchmark, runStorageBenchmark,
} from '../api/client'

// ── Bảng so sánh model (accuracy + CPU/RAM/thời gian) ──────────────────────────
function ModelSummaryTable({ rows }) {
  if (!rows?.length) return null
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left border-collapse text-sm">
        <thead>
          <tr className="bg-gray-800 text-gray-300 text-xs uppercase tracking-wider">
            <th className="p-3 rounded-l">Model</th>
            <th className="p-3 text-right">MAE</th>
            <th className="p-3 text-right">RMSE</th>
            <th className="p-3 text-right">Train time (s)</th>
            <th className="p-3 text-right">CPU user (s)</th>
            <th className="p-3 text-right">CPU system (s)</th>
            <th className="p-3 text-right rounded-r">Peak RAM (MB)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className={`border-b border-gray-800 ${i % 2 ? 'bg-gray-900/40' : ''}`}>
              <td className="p-3 font-semibold text-blue-400 uppercase">{row.model}</td>
              <td className="p-3 text-right text-gray-200 font-mono">{row.mae ?? '—'}</td>
              <td className="p-3 text-right text-gray-200 font-mono">{row.rmse ?? '—'}</td>
              <td className="p-3 text-right text-amber-400 font-mono">{row.train_time_sec ?? '—'}</td>
              <td className="p-3 text-right text-purple-400 font-mono">{row.cpu_user_sec ?? '—'}</td>
              <td className="p-3 text-right text-purple-300 font-mono">{row.cpu_system_sec ?? '—'}</td>
              <td className="p-3 text-right text-green-400 font-mono">{row.peak_memory_mb ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ── Bảng so sánh storage engine (DuckDB vs SQLite) ─────────────────────────────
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
  const [summary, setSummary]   = useState([])
  const [storage, setStorage]   = useState([])
  const [loading, setLoading]   = useState(true)
  const [running, setRunning]   = useState(false)
  const [error,   setError]     = useState(null)

  const loadAll = useCallback(() => {
    setLoading(true)
    setError(null)
    Promise.allSettled([getBenchmarkSummary(), getStorageBenchmark()])
      .then(([sumRes, stoRes]) => {
        setSummary(sumRes.status === 'fulfilled' ? sumRes.value : [])
        setStorage(stoRes.status === 'fulfilled' ? stoRes.value : [])
        if (sumRes.status === 'rejected' && stoRes.status === 'rejected') {
          setError('Chưa có dữ liệu benchmark. Nhấn "Chạy Automation Test" để bắt đầu.')
        }
      })
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadAll() }, [loadAll])

  async function handleRunModelBenchmark() {
    setRunning(true)
    try {
      await runBenchmark(false) 
      // Script chạy bất đồng bộ (Popen) — chờ rồi reload kết quả
      let attempts = 0
      const poll = setInterval(() => {
        loadAll()
        if (++attempts >= 10) clearInterval(poll)
      }, 30000)
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTimeout(() => setRunning(false), 8000)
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
    <div className="mt-6">
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-blue-400" />
            <h2 className="text-white font-bold text-lg">
              Benchmark — ARIMA vs LightGBM vs LSTM
            </h2>
          </div>
          <div className="flex gap-2">
            <button
              onClick={loadAll}
              disabled={loading}
              className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg
                         bg-gray-800 hover:bg-gray-700 text-gray-300 border border-gray-700"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              Tải lại
            </button>
            <button
              onClick={handleRunModelBenchmark}
              disabled={running}
              className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg
                         bg-blue-600 hover:bg-blue-500 disabled:bg-gray-800
                         disabled:text-gray-500 text-white font-medium"
            >
              <Play className="w-3.5 h-3.5" />
              {running ? 'Đang chạy...' : 'Chạy Automation Test'}
            </button>
          </div>
        </div>

        {error && (
          <div className="flex items-center gap-2 bg-yellow-900/20 border border-yellow-700/40
                          text-yellow-300 text-sm px-4 py-2.5 rounded-lg mb-4">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            {error}
          </div>
        )}

        {loading
          ? <p className="text-gray-500 text-sm">⏳ Đang tải kết quả benchmark...</p>
          : <ModelSummaryTable rows={summary} />
        }
      </div>

      {/* Storage engine comparison — NoSQL/SQL optimization */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 mt-4">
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
        {!loading && <StorageTable rows={storage} />}
        {!loading && storage.length === 0 && (
          <p className="text-gray-500 text-sm">Chưa có kết quả — nhấn "Chạy Storage Benchmark".</p>
        )}
      </div>
    </div>
  )
}
