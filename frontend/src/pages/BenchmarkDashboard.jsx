import { useEffect, useState, useCallback, useRef } from 'react'
import { BarChart3, Play, RefreshCw, AlertTriangle, Database, Sparkles, Server } from 'lucide-react'
import {
  getBenchmarkSummary,
  getStorageBenchmark, runStorageBenchmark,
  getAllBestParams, runTuning, getTuningStatus,
  runOfflineTrainLgbm, runArimaBenchmark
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
              {hasWrmsse && (
                <td className="p-3 text-right text-emerald-400 font-mono font-semibold">
                  {row.wrmsse ?? '—'}
                </td>
              )}
              <td className="p-3 text-right text-amber-400 font-mono">{row.train_time_sec ?? '—'}</td>
              <td className="p-3 text-right text-purple-400 font-mono">{row.cpu_user_sec ?? '—'}</td>
              <td className="p-3 text-right text-purple-300 font-mono">{row.cpu_system_sec ?? '—'}</td>
              <td className="p-3 text-right text-green-400 font-mono">{row.peak_memory_mb ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!hasWrmsse && (
        <p className="text-gray-500 text-xs mt-2">
          ⚠ Chưa có cột WRMSSE — hãy chạy lại "Automation Test" (bản benchmark mới ghi
          thêm rmsse/weight cần thiết để tính WRMSSE).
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

// ── Bảng tham số tối ưu (Optuna) theo model ─────────────────────────────────────
function FlatParamsCard({ modelId, entry }) {
  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3">
      <div className="flex items-center justify-between flex-wrap gap-2 mb-1.5">
        <span className="text-blue-400 font-semibold uppercase text-sm">{modelId}</span>
        {entry.wrmsse != null
          ? <span className="text-emerald-400 font-mono text-xs">
              WRMSSE = {entry.wrmsse} ({entry.n_trials} trials, {entry.n_series ?? '?'}×{entry.n_folds ?? '?'})
            </span>
          : <span className="text-amber-400 text-xs">{entry.note ?? 'Không có kết quả'}</span>
        }
      </div>
      {entry.params && Object.keys(entry.params).length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {Object.entries(entry.params).map(([k, v]) => (
            <span key={k} className="bg-gray-900 border border-gray-700 rounded px-2 py-0.5
                                      text-xs text-gray-300 font-mono">
              {k}: <span className="text-white">{String(v)}</span>
            </span>
          ))}
        </div>
      )}
      {entry.tuned_at && (
        <p className="text-gray-600 text-xs mt-1.5">Tune lúc: {entry.tuned_at}</p>
      )}
    </div>
  )
}

function BucketParamsCard({ modelId, entry }) {
  const bucketOverrides = entry.bucket_overrides ?? {}
  const labels = Object.keys(bucketOverrides)

  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3">
      <div className="flex items-center justify-between flex-wrap gap-2 mb-2">
        <span className="text-blue-400 font-semibold uppercase text-sm">{modelId}</span>
        <span className="text-gray-500 text-xs">
          Tune riêng {labels.length} bucket · {entry.n_series ?? '?'} series × {entry.n_folds ?? '?'} fold
        </span>
      </div>

      {!labels.length && (
        <p className="text-amber-400 text-xs">Chưa có bucket nào được tune thành công.</p>
      )}

      <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(${labels.length || 1}, minmax(0,1fr))` }}>
        {labels.map(label => {
          const bucket = bucketOverrides[label] ?? {}
          return (
            <div key={label} className="bg-gray-900/60 border border-gray-700 rounded-lg p-2.5">
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-amber-400 text-xs font-semibold uppercase">
                  {label} {bucket.range ? `(${bucket.range})` : ''}
                </span>
                {bucket.wrmsse != null
                  ? <span className="text-emerald-400 font-mono text-xs">
                      WRMSSE={bucket.wrmsse} ({bucket.n_trials}tr)
                    </span>
                  : <span className="text-amber-400 text-xs">{bucket.note ?? 'Không có kết quả'}</span>
                }
              </div>
              {bucket.params && Object.keys(bucket.params).length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {Object.entries(bucket.params).map(([k, v]) => (
                    <span key={k} className="bg-gray-950 border border-gray-800 rounded px-1.5 py-0.5
                                              text-xs text-gray-300 font-mono">
                      {k}: <span className="text-white">{String(v)}</span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </div>

      {entry.tuned_at && (
        <p className="text-gray-600 text-xs mt-2">Tune lúc: {entry.tuned_at}</p>
      )}
    </div>
  )
}

function BestParamsTable({ bestParams }) {
  const entries = Object.entries(bestParams ?? {})
  if (!entries.length) {
    return (
      <p className="text-gray-500 text-sm">
        Chưa có model nào được tune — nhấn "Chạy Optuna Tuning" bên dưới.
      </p>
    )
  }
  return (
    <div className="flex flex-col gap-3">
      {entries.map(([modelId, entry]) => {
        // Hide LSTM if it exists in historical data
        if (modelId === 'lstm') return null;
        return entry.mode === "per_bucket"
          ? <BucketParamsCard key={modelId} modelId={modelId} entry={entry} />
          : <FlatParamsCard   key={modelId} modelId={modelId} entry={entry} />
      })}
    </div>
  )
}

export default function BenchmarkDashboard() {
  const [summary,     setSummary]     = useState([])
  const [storage,     setStorage]     = useState([])
  const [bestParams,  setBestParams]  = useState({})
  const [loading,     setLoading]     = useState(true)
  const [running,     setRunning]     = useState(false)
  const [runningModel, setRunningModel] = useState(null)
  const [error,       setError]       = useState(null)

  // ── Optuna tuning ─────────
  const [tuningStatus, setTuningStatus] = useState({ running: false })
  const [triggering,   setTriggering]   = useState(null)
  const [tuneParams,   setTuneParams]   = useState({ n_trials: 20, n_series: 30, n_folds: 4 })
  const wasTuningRef = useRef(false)

  const loadAll = useCallback(() => {
    setLoading(true)
    setError(null)
    Promise.allSettled([getBenchmarkSummary(), getStorageBenchmark(), getAllBestParams()])
      .then(([sumRes, stoRes, bestRes]) => {
        setSummary(sumRes.status === 'fulfilled' ? sumRes.value : [])
        setStorage(stoRes.status === 'fulfilled' ? stoRes.value : [])
        setBestParams(bestRes.status === 'fulfilled' ? bestRes.value : {})
      })
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadAll() }, [loadAll])

  const pollTuningStatus = useCallback(() => {
    getTuningStatus().then(setTuningStatus).catch(() => {})
  }, [])

  useEffect(() => {
    pollTuningStatus()
    const id = setInterval(pollTuningStatus, 5000)
    return () => clearInterval(id)
  }, [pollTuningStatus])

  useEffect(() => {
    if (wasTuningRef.current && !tuningStatus.running) {
      loadAll()
    }
    wasTuningRef.current = tuningStatus.running
  }, [tuningStatus.running, loadAll])

  async function handleTrainLgbm() {
    setRunning(true)
    setRunningModel('lgbm')
    setError(null)
    try {
      await runOfflineTrainLgbm()
      // Chờ script nền hoàn tất rồi reload bảng benchmark
      let attempts = 0
      const poll = setInterval(() => {
        loadAll()
        if (++attempts >= 15) clearInterval(poll)
      }, 30000)
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTimeout(() => {
        setRunning(false)
        setRunningModel(null)
      }, 10000) // Đợi 10s cho chắc chắn background task start
    }
  }

  async function handleBenchmarkArima() {
    setRunning(true)
    setRunningModel('arima')
    setError(null)
    try {
      await runArimaBenchmark()
      let attempts = 0
      const poll = setInterval(() => {
        loadAll()
        if (++attempts >= 15) clearInterval(poll)
      }, 20000)
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTimeout(() => {
        setRunning(false)
        setRunningModel(null)
      }, 10000)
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

  async function handleRunTuning(modelId) {
    if (tuningStatus.running || triggering) return
    setTriggering(modelId)
    setError(null)
    try {
      await runTuning({
        models:   [modelId],
        n_trials: tuneParams.n_trials,
        n_series: tuneParams.n_series,
        n_folds:  tuneParams.n_folds,
      })
      await pollTuningStatus()
    } catch (e) {
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTriggering(null)
    }
  }
  
  const isAnyRunning = running || tuningStatus.running || triggering !== null;

  return (
    <div className="mt-6 flex flex-col gap-4">
      {/* ── Model Training & Benchmark ──────────────────────────────────────── */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center justify-between flex-wrap gap-3 mb-6">
          <div className="flex items-center gap-2">
            <Server className="w-5 h-5 text-blue-400" />
            <h2 className="text-white font-bold text-lg">
              Model Training & Benchmark Center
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

        {error && (
          <div className="flex items-center gap-2 bg-yellow-900/20 border border-yellow-700/40
                          text-yellow-300 text-sm px-4 py-2.5 rounded-lg mb-4">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            {error}
          </div>
        )}

        {/* ── Nút điều khiển các mô hình (chỉ 1 nút chạy được lúc đó) ── */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
          
          {/* LightGBM */}
          <div className="bg-gray-800/60 border border-gray-700 p-4 rounded-xl flex flex-col gap-3">
            <div className="flex justify-between items-start">
              <div>
                <h3 className="text-white font-bold uppercase mb-1">LightGBM (Global Model)</h3>
                <p className="text-gray-400 text-xs leading-relaxed">
                  Huấn luyện offline trên toàn bộ dữ liệu cửa hàng và lưu weights (booster). 
                  Sử dụng weights này ở phần Dự Báo.
                </p>
              </div>
              <span className="bg-blue-900/40 text-blue-400 text-[10px] px-2 py-1 rounded border border-blue-800">
                Lưu Weights Offline
              </span>
            </div>
            
            <button
              onClick={handleTrainLgbm}
              disabled={isAnyRunning}
              className={`flex items-center justify-center gap-2 text-sm px-4 py-2.5 rounded-lg font-medium transition-all ${
                isAnyRunning && runningModel !== 'lgbm' ? 'bg-gray-800 text-gray-500 border border-gray-700 opacity-50 cursor-not-allowed' :
                runningModel === 'lgbm' ? 'bg-blue-600 text-white cursor-wait' :
                'bg-blue-600 hover:bg-blue-500 text-white shadow-lg shadow-blue-900/20'
              }`}
            >
              {runningModel === 'lgbm' ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" /> Đang Train & Benchmark...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" /> Train Offline & Benchmark
                </>
              )}
            </button>
          </div>

          {/* ARIMA */}
          <div className="bg-gray-800/60 border border-gray-700 p-4 rounded-xl flex flex-col gap-3">
            <div className="flex justify-between items-start">
              <div>
                <h3 className="text-white font-bold uppercase mb-1">ARIMA (Local Model)</h3>
                <p className="text-gray-400 text-xs leading-relaxed">
                  Mô hình đơn biến (chạy nhanh). Luôn tự train ngay lúc dự báo, không lưu weights. 
                  Nhấn nút này để đánh giá độ chính xác (Benchmark).
                </p>
              </div>
              <span className="bg-gray-700 text-gray-300 text-[10px] px-2 py-1 rounded border border-gray-600">
                Train Trực Tiếp
              </span>
            </div>
            
            <button
              onClick={handleBenchmarkArima}
              disabled={isAnyRunning}
              className={`flex items-center justify-center gap-2 text-sm px-4 py-2.5 rounded-lg font-medium transition-all ${
                isAnyRunning && runningModel !== 'arima' ? 'bg-gray-800 text-gray-500 border border-gray-700 opacity-50 cursor-not-allowed' :
                runningModel === 'arima' ? 'bg-gray-700 text-white cursor-wait' :
                'bg-gray-700 hover:bg-gray-600 text-white'
              }`}
            >
              {runningModel === 'arima' ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" /> Đang Benchmark...
                </>
              ) : (
                <>
                  <BarChart3 className="w-4 h-4" /> Run Benchmark ARIMA
                </>
              )}
            </button>
          </div>

        </div>

        {/* ── Bảng kết quả Benchmark ── */}
        <h3 className="text-gray-300 font-semibold mb-3">Kết quả Benchmark gần nhất</h3>
        {loading
          ? <p className="text-gray-500 text-sm">⏳ Đang tải kết quả...</p>
          : <ModelSummaryTable rows={summary.filter(r => r.model !== 'LSTM')} />
        }
      </div>

      {/* ── Optuna hyperparameter tuning ─────────────────────────────────────── */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center gap-2 mb-4">
          <Sparkles className="w-5 h-5 text-emerald-400" />
          <h2 className="text-white font-bold text-lg">
            Optuna Tuning — Tìm tham số tối ưu (theo WRMSSE)
          </h2>
        </div>

        <div className="flex flex-wrap items-end gap-3 mb-4">
          <label className="flex flex-col text-xs text-gray-400 gap-1">
            Số trials
            <input
              type="number" min={1}
              value={tuneParams.n_trials}
              disabled={tuningStatus.running}
              onChange={e => setTuneParams(p => ({ ...p, n_trials: Math.max(1, Number(e.target.value) || 1) }))}
              className="w-24 bg-gray-800 border border-gray-700 rounded px-2 py-1.5
                         text-gray-100 disabled:opacity-50"
            />
          </label>
          <label className="flex flex-col text-xs text-gray-400 gap-1">
            Số series
            <input
              type="number" min={1} max={100}
              value={tuneParams.n_series}
              disabled={tuningStatus.running}
              onChange={e => setTuneParams(p => ({ ...p, n_series: Math.max(1, Number(e.target.value) || 1) }))}
              className="w-24 bg-gray-800 border border-gray-700 rounded px-2 py-1.5
                         text-gray-100 disabled:opacity-50"
            />
          </label>
          <label className="flex flex-col text-xs text-gray-400 gap-1">
            Số folds
            <input
              type="number" min={1} max={8}
              value={tuneParams.n_folds}
              disabled={tuningStatus.running}
              onChange={e => setTuneParams(p => ({ ...p, n_folds: Math.max(1, Number(e.target.value) || 1) }))}
              className="w-24 bg-gray-800 border border-gray-700 rounded px-2 py-1.5
                         text-gray-100 disabled:opacity-50"
            />
          </label>
        </div>

        <div className="flex flex-wrap gap-2 mb-3">
          {[{ id: 'lgbm', label: 'LightGBM' }, { id: 'arima', label: 'ARIMA' }].map(({ id, label }) => {
            const isThisRunning = tuningStatus.running && (tuningStatus.models ?? []).includes(id)
            const disabled = isAnyRunning
            return (
              <button
                key={id}
                onClick={() => handleRunTuning(id)}
                disabled={disabled}
                className={`flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg font-medium transition-colors ${
                  isThisRunning ? 'bg-emerald-600 text-white cursor-wait' :
                  disabled ? 'bg-gray-800 text-gray-500 opacity-50 cursor-not-allowed' :
                  'bg-emerald-600 hover:bg-emerald-500 text-white'
                }`}
              >
                <Sparkles className="w-3.5 h-3.5" />
                {isThisRunning ? `Đang tune ${label}...` : triggering === id ? 'Đang gửi...' : `Tune ${label}`}
              </button>
            )
          })}
        </div>

        {tuningStatus.running && (
          <p className="text-amber-400 text-xs mb-3">
            ⏳ Đang chạy tuning cho <b>{(tuningStatus.models ?? []).join(', ')}</b>{' '}
            ({tuningStatus.n_trials} trials × {tuningStatus.n_series} series × {tuningStatus.n_folds} folds,
            bắt đầu lúc {tuningStatus.started_at}) — các nút bị khoá cho tới khi xong.
          </p>
        )}

        <p className="text-gray-500 text-xs mb-3">
          Mỗi lần chỉ chạy được 1 model. Các tham số tìm được sẽ làm input cho quá trình Training Offline.
        </p>
        {!loading && <BestParamsTable bestParams={bestParams} />}
      </div>

      {/* Storage engine comparison */}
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
        {!loading && <StorageTable rows={storage} />}
        {!loading && storage.length === 0 && (
          <p className="text-gray-500 text-sm">Chưa có kết quả — nhấn "Chạy Storage Benchmark".</p>
        )}
      </div>
    </div>
  )
}