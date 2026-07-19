import { useEffect, useState, useCallback, useRef } from 'react'
import { BarChart3, Play, RefreshCw, AlertTriangle, Database, Sparkles } from 'lucide-react'
import {
  getBenchmarkSummary, runBenchmark,
  getStorageBenchmark, runStorageBenchmark,
  getAllBestParams, runTuning, getTuningStatus,
} from '../api/client'

// 3 model riêng biệt — mỗi model 1 nút, chạy độc lập (KHÔNG đồng thời, xem
// khoá ở backend/services/benchmark_service.py::is_tuning_running()).
const TUNABLE_MODELS = [
  { id: 'arima', label: 'ARIMA' },
  { id: 'lgbm',  label: 'LightGBM' },
  { id: 'lstm',  label: 'LSTM' },
]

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

// ── Bảng tham số tối ưu (Optuna) theo model ─────────────────────────────────────
// Card cho model KHÔNG có bucket (ARIMA/LSTM) — 1 bộ tham số dùng chung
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

// Card cho model CÓ bucket (LightGBM: near/mid/far) — mỗi bucket 1 bộ tham số riêng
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
      {entries.map(([modelId, entry]) => (
        entry.mode === "per_bucket"
          ? <BucketParamsCard key={modelId} modelId={modelId} entry={entry} />
          : <FlatParamsCard   key={modelId} modelId={modelId} entry={entry} />
      ))}
    </div>
  )
}

export default function BenchmarkDashboard() {
  const [summary,     setSummary]     = useState([])
  const [storage,     setStorage]     = useState([])
  const [bestParams,  setBestParams]  = useState({})
  const [loading,     setLoading]     = useState(true)
  const [running,     setRunning]     = useState(false)
  const [paramMode,   setParamMode]   = useState('manual')
  const [error,       setError]       = useState(null)

  // ── Optuna tuning: trạng thái khoá (từ backend) + form nhập tay ─────────
  const [tuningStatus, setTuningStatus] = useState({ running: false })
  const [triggering,   setTriggering]   = useState(null)  // model_id vừa bấm, chờ backend xác nhận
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
        if (sumRes.status === 'rejected' && stoRes.status === 'rejected') {
          setError('Chưa có dữ liệu benchmark. Nhấn "Chạy Automation Test" để bắt đầu.')
        }
      })
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadAll() }, [loadAll])

  // Poll trạng thái tuning liên tục (không phụ thuộc việc CHÍNH tab này có
  // bấm nút hay không) — để nếu người dùng reload trang giữa lúc tuning
  // đang chạy (vd do 1 tab khác/1 lần gọi API trước đó), UI vẫn khoá đúng
  // nút và hiển thị đúng model đang chạy, thay vì tưởng nhầm là rảnh.
  const pollTuningStatus = useCallback(() => {
    getTuningStatus().then(setTuningStatus).catch(() => {})
  }, [])

  useEffect(() => {
    pollTuningStatus()
    const id = setInterval(pollTuningStatus, 5000)
    return () => clearInterval(id)
  }, [pollTuningStatus])

  useEffect(() => {
    // Vừa chuyển từ "đang chạy" → "đã xong" (poll thấy running=false lần
    // đầu sau khi trước đó true) — tải lại bảng best-params để thấy kết
    // quả mới ngay, không cần người dùng tự bấm "Tải lại".
    if (wasTuningRef.current && !tuningStatus.running) {
      loadAll()
    }
    wasTuningRef.current = tuningStatus.running
  }, [tuningStatus.running, loadAll])

  async function handleRunModelBenchmark() {
    setRunning(true)
    try {
      await runBenchmark(false, paramMode)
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

  async function handleRunTuning(modelId) {
    // Chặn thêm 1 lớp ở client (ngoài khoá thật sự ở backend) — tránh gọi
    // API thừa khi rõ ràng đang bận.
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
      // 409 = đã có tiến trình khác đang chạy (xem backend/routers/benchmark.py)
      setError(e.response?.data?.detail ?? e.message)
    } finally {
      setTriggering(null)
    }
  }

  return (
    <div className="mt-6 flex flex-col gap-4">
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-blue-400" />
            <h2 className="text-white font-bold text-lg">
              Benchmark — ARIMA vs LightGBM vs LSTM
            </h2>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            {/* Chọn param_mode cho lần benchmark tiếp theo */}
            <div className="flex bg-gray-800 border border-gray-700 rounded-lg p-0.5 text-xs">
              <button
                onClick={() => setParamMode('manual')}
                className={`px-2.5 py-1.5 rounded-md transition-colors ${
                  paramMode === 'manual' ? 'bg-blue-600 text-white' : 'text-gray-400 hover:text-gray-200'
                }`}
              >
                Mặc định
              </button>
              <button
                onClick={() => setParamMode('optimal')}
                className={`px-2.5 py-1.5 rounded-md transition-colors ${
                  paramMode === 'optimal' ? 'bg-emerald-600 text-white' : 'text-gray-400 hover:text-gray-200'
                }`}
              >
                Tối ưu
              </button>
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

      {/* Optuna hyperparameter tuning — tìm tham số tối ưu cho mỗi model */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
        <div className="flex items-center gap-2 mb-4">
          <Sparkles className="w-5 h-5 text-emerald-400" />
          <h2 className="text-white font-bold text-lg">
            Optuna Tuning — Tìm tham số tối ưu (theo WRMSSE)
          </h2>
        </div>

        {/* Nhập số trials/series/folds — áp dụng cho lần bấm nút tiếp theo */}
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

        {/* 3 nút riêng — mỗi nút chỉ tune ĐÚNG 1 model. Khoá TẤT CẢ khi có
            bất kỳ tiến trình nào đang chạy (kể cả từ tab khác — phản ánh
            đúng tuningStatus.running lấy từ backend), tránh 2 tiến trình
            Optuna chạy song song tranh CPU / ghi đè best_params.json. */}
        <div className="flex flex-wrap gap-2 mb-3">
          {TUNABLE_MODELS.map(({ id, label }) => {
            const isThisRunning = tuningStatus.running && (tuningStatus.models ?? []).includes(id)
            const disabled = tuningStatus.running || triggering !== null
            return (
              <button
                key={id}
                onClick={() => handleRunTuning(id)}
                disabled={disabled}
                className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg
                           bg-emerald-600 hover:bg-emerald-500 disabled:bg-gray-800
                           disabled:text-gray-500 text-white font-medium"
              >
                <Play className="w-3.5 h-3.5" />
                {isThisRunning
                  ? `Đang tune ${label}...`
                  : triggering === id
                    ? 'Đang gửi...'
                    : `Tune ${label}`}
              </button>
            )
          })}
        </div>

        {tuningStatus.running && (
          <p className="text-amber-400 text-xs mb-3">
            ⏳ Đang chạy tuning cho <b>{(tuningStatus.models ?? []).join(', ')}</b>{' '}
            ({tuningStatus.n_trials} trials × {tuningStatus.n_series} series × {tuningStatus.n_folds} folds,
            bắt đầu lúc {tuningStatus.started_at}) — các nút bị khoá cho tới khi xong,
            tránh chạy chồng lên nhau.
          </p>
        )}

        <p className="text-gray-500 text-xs mb-3">
          Mỗi lần chỉ chạy được 1 model (chạy nền, có thể mất vài phút tới vài giờ tuỳ
          số trials/series/folds). Bấm nút khác trong lúc đang chạy sẽ bị từ chối.
        </p>
        {!loading && <BestParamsTable bestParams={bestParams} />}
      </div>

      {/* Storage engine comparison — NoSQL/SQL optimization */}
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