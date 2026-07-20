import { useState, useEffect } from 'react'
import SeriesSelector from '../components/SeriesSelector'
import ModelSelector  from '../components/ModelSelector'
import ParamPanel     from '../components/ParamPanel'
import ForecastChart  from '../components/ForecastChart'
import { runForecast, getDateRange, getBestParams } from '../api/client'
import { Play, AlertCircle, Info, Sparkles, SlidersHorizontal } from 'lucide-react'

// ── Tóm tắt tham số theo bucket (khi optimal + model có bucket, vd LightGBM) ────
// KHÔNG dùng ParamPanel (1 slider = 1 giá trị) ở đây vì mỗi bucket near/mid/far
// dùng bộ tham số RIÊNG — hiển thị chung 1 giá trị khoá sẽ gây hiểu nhầm.
function BucketParamsSummary({ bucketOverrides }) {
  const entries = Object.entries(bucketOverrides ?? {})
  if (!entries.length) return null

  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
        Tham số theo bucket
      </h3>
      {entries.map(([label, bucket]) => (
        <div key={label} className="bg-gray-800 rounded-lg px-3 py-2 border border-gray-700">
          <p className="text-amber-400 text-xs font-semibold uppercase mb-1">
            {label}{bucket.range ? ` (${bucket.range} ngày)` : ''}
          </p>
          <div className="flex flex-wrap gap-1">
            {Object.entries(bucket.params ?? {}).map(([k, v]) => (
              <span key={k} className="bg-gray-900 border border-gray-700 rounded px-1.5 py-0.5
                                        text-xs text-gray-300 font-mono">
                {k}: <span className="text-white">{String(v)}</span>
              </span>
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

// ── Empty state ────────────────────────────────────────────────────────────────
function EmptyState() {
  return (
    <div className="flex flex-col items-center justify-center h-full text-center gap-4">
      <div className="w-16 h-16 bg-gray-800 rounded-full flex items-center justify-center">
        <Play className="w-7 h-7 text-gray-500" />
      </div>
      <div>
        <p className="text-gray-300 font-medium mb-1">Chọn series và model</p>
        <p className="text-gray-500 text-sm">
          Chọn item_id + store_id, cấu hình model và nhấn Run Forecast
        </p>
      </div>
      <div className="bg-gray-800/50 border border-gray-700 rounded-lg p-4
                      max-w-sm text-left text-xs text-gray-400 space-y-1.5">
        <p className="text-gray-300 font-medium mb-2 flex items-center gap-1.5">
          <Info className="w-3.5 h-3.5" /> Hướng dẫn nhanh
        </p>
        <p>1. Nhập item_id vào ô tìm kiếm (vd: FOODS_1_001)</p>
        <p>2. Chọn store từ dropdown kết quả</p>
        <p>3. Chọn model dự báo (LightGBM mặc định)</p>
        <p>4. Chọn "Tự điều chỉnh" hoặc "Tham số tối ưu" (Optuna)</p>
        <p>5. Nhấn <strong className="text-white">Run Forecast</strong></p>
      </div>
    </div>
  )
}

// ── Error state ────────────────────────────────────────────────────────────────
function ErrorState({ message }) {
  return (
    <div className="flex flex-col items-center justify-center h-full gap-3">
      <AlertCircle className="w-10 h-10 text-red-400" />
      <p className="text-red-300 font-medium">Đã xảy ra lỗi</p>
      <p className="text-gray-400 text-sm text-center max-w-md">{message}</p>
    </div>
  )
}

// ── Loading state ──────────────────────────────────────────────────────────────
function LoadingState({ modelName }) {
  return (
    <div className="flex flex-col items-center justify-center h-full gap-4">
      <div className="w-12 h-12 border-2 border-blue-500 border-t-transparent
                      rounded-full animate-spin" />
      <p className="text-gray-300 font-medium">Đang chạy {modelName}...</p>
      <p className="text-gray-500 text-sm">
        Một số model (LSTM, ARIMA) có thể mất 5–30 giây tùy độ dài chuỗi
      </p>
    </div>
  )
}

// ── Train end selector ─────────────────────────────────────────────────────────
function TrainEndSelector({ value, onChange, dateRange }) {
  const presets = [
    { label: 'Fold 1',  date: '2016-03-01' },
    { label: 'Fold 2',  date: '2016-03-29' },
    { label: 'Fold 3',  date: '2016-04-26' },
    { label: 'Fold 4 (Private)',  date: '2016-05-24' },
  ]
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
        Train end date
      </h3>
      <div className="grid grid-cols-2 gap-1">
        {presets.map(p => (
          <button
            key={p.date}
            onClick={() => onChange(p.date)}
            className={`text-xs py-1.5 px-2 rounded border transition-colors ${
              value === p.date
                ? 'bg-blue-600 border-blue-500 text-white'
                : 'bg-gray-800 border-gray-700 text-gray-300 hover:bg-gray-700'
            }`}
          >
            {p.label}
            <span className="block text-gray-400 text-xs">{p.date}</span>
          </button>
        ))}
      </div>
      <input
        type="date"
        value={value}
        min={dateRange?.start ?? '2011-02-01'}
        max={dateRange?.end   ?? '2016-06-19'}
        onChange={e => onChange(e.target.value)}
        className="w-full bg-gray-800 text-gray-200 text-sm rounded px-3 py-2
                   border border-gray-700 focus:outline-none focus:border-blue-500"
      />
    </div>
  )
}

// ── Param mode toggle (manual vs optimal) ───────────────────────────────────────
function ParamModeToggle({ mode, onChange, optimalMeta, optimalLoading, isPretrained }) {
  if (isPretrained) {
    return (
      <div className="flex flex-col gap-2">
        <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
          Chế độ tham số
        </h3>
        <div className="bg-blue-900/30 border border-blue-800 rounded-lg p-3 text-xs">
          <p className="text-blue-400 font-medium mb-1 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5" />
            Store-Level Global Model
          </p>
          <p className="text-gray-400">
            Model đã được pre-train offline trên toàn bộ dữ liệu của Store. Dự báo tức thì, không cần tự điều chỉnh tham số.
          </p>
        </div>
      </div>
    )
  }

  const isBucketed  = optimalMeta?.mode === 'per_bucket'
  const bucketList  = isBucketed ? Object.entries(optimalMeta.bucket_overrides ?? {}) : []
  const bucketValid = bucketList.filter(([, b]) => b.wrmsse != null)

  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
        Chế độ tham số
      </h3>
      <div className="grid grid-cols-2 gap-1.5">
        <button
          onClick={() => onChange('manual')}
          className={`flex items-center justify-center gap-1.5 text-xs py-2 px-2 rounded
                      border transition-colors ${
            mode === 'manual'
              ? 'bg-blue-600 border-blue-500 text-white'
              : 'bg-gray-800 border-gray-700 text-gray-300 hover:bg-gray-700'
          }`}
        >
          <SlidersHorizontal className="w-3.5 h-3.5" />
          Tự điều chỉnh
        </button>
        <button
          onClick={() => onChange('optimal')}
          className={`flex items-center justify-center gap-1.5 text-xs py-2 px-2 rounded
                      border transition-colors ${
            mode === 'optimal'
              ? 'bg-emerald-600 border-emerald-500 text-white'
              : 'bg-gray-800 border-gray-700 text-gray-300 hover:bg-gray-700'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          Tham số tối ưu
        </button>
      </div>

      {mode === 'optimal' && (
        <div className="bg-gray-800/70 border border-gray-700 rounded-lg p-2.5 text-xs">
          {optimalLoading && (
            <p className="text-gray-400">⏳ Đang tải tham số tối ưu...</p>
          )}

          {/* Model có bucket (LightGBM) — đã tune riêng near/mid/far */}
          {!optimalLoading && isBucketed && bucketValid.length > 0 && (
            <>
              <p className="text-emerald-400 font-medium mb-1">
                ✓ Đã tune riêng {bucketValid.length} bucket (Optuna)
              </p>
              <div className="flex flex-col gap-0.5">
                {bucketList.map(([label, b]) => (
                  <p key={label} className="text-gray-400 flex justify-between">
                    <span className="uppercase text-gray-300">{label}{b.range ? ` (${b.range})` : ''}</span>
                    <span className={b.wrmsse != null ? 'text-emerald-400 font-mono' : 'text-amber-400'}>
                      {b.wrmsse != null ? `WRMSSE=${b.wrmsse}` : 'lỗi'}
                    </span>
                  </p>
                ))}
              </div>
              <p className="text-gray-500 mt-1">
                {optimalMeta.n_series ?? '?'} series × {optimalMeta.n_folds ?? '?'} fold
              </p>
            </>
          )}

          {/* Model có bucket nhưng KHÔNG bucket nào thành công */}
          {!optimalLoading && isBucketed && bucketValid.length === 0 && (
            <p className="text-amber-400">
              ⚠ Đã tune nhưng không bucket nào có kết quả hợp lệ. Đang dùng tham số mặc định.
            </p>
          )}

          {/* Model KHÔNG có bucket (ARIMA/LSTM) — 1 bộ tham số dùng chung */}
          {!optimalLoading && !isBucketed && optimalMeta && optimalMeta.wrmsse != null && (
            <>
              <p className="text-emerald-400 font-medium">
                ✓ Đã tune (Optuna) — WRMSSE = {optimalMeta.wrmsse.toFixed(4)}
              </p>
              <p className="text-gray-500 mt-0.5">
                {optimalMeta.n_trials} trials · {optimalMeta.n_series ?? '?'} series
                {' × '}{optimalMeta.n_folds ?? '?'} folds
              </p>
            </>
          )}

          {/* Model KHÔNG có bucket và KHÔNG có wrmsse — vd ARIMA không có tham số tunable */}
          {!optimalLoading && !isBucketed && optimalMeta && optimalMeta.wrmsse == null && (
            <p className="text-amber-400">
              ⚠ {optimalMeta.note || 'Model này không có tham số tunable.'}
            </p>
          )}

          {/* Chưa từng tune model này */}
          {!optimalLoading && !optimalMeta && (
            <p className="text-amber-400">
              ⚠ Chưa tune model này — hãy chạy Optuna tuning ở trang Benchmark.
              Sẽ tự dùng tham số mặc định.
            </p>
          )}
        </div>
      )}
    </div>
  )
}

// ── Forecast page ─────────────────────────────────────────────────────────────
export default function ForecastPage() {
  const [series,       setSeries]       = useState(null)
  const [model,        setModel]        = useState(null)
  const [params,       setParams]       = useState({})
  const [paramMode,    setParamMode]    = useState('manual')
  const [optimalMeta,  setOptimalMeta]  = useState(null)
  const [optimalLoading, setOptimalLoading] = useState(false)
  const [trainEnd,     setTrainEnd]     = useState('2016-03-01')
  const [dateRange,    setDateRange]    = useState(null)
  const [result,       setResult]       = useState(null)
  const [loading,      setLoading]      = useState(false)
  const [error,        setError]        = useState(null)

  useEffect(() => {
    getDateRange().then(setDateRange).catch(() => {})
  }, [])

  function handleModelChange(m) {
    setModel(m)
    const defaults = Object.fromEntries(
      Object.entries(m.params).map(([k, v]) => [k, v.default])
    )
    setParams(defaults)
    setParamMode('manual')
    setOptimalMeta(null)
  }

  // Khi chuyển sang "Tham số tối ưu" (hoặc đổi model trong khi đang ở chế
  // độ này) → gọi best-params/{model_id}, merge vào params (giữ nguyên
  // horizon người dùng đã chọn vì horizon không nằm trong không gian tuning).
  useEffect(() => {
    if (paramMode !== 'optimal' || !model) return

    let cancelled = false
    setOptimalLoading(true)

    getBestParams(model.id).then(entry => {
      if (cancelled) return
      setOptimalMeta(entry)
      if (entry?.params) {
        setParams(prev => ({ ...prev, ...entry.params }))
      }
    }).finally(() => {
      if (!cancelled) setOptimalLoading(false)
    })

    return () => { cancelled = true }
  }, [paramMode, model])

  function handleParamModeChange(newMode) {
    setParamMode(newMode)
    if (newMode === 'manual' && model) {
      const defaults = Object.fromEntries(
        Object.entries(model.params).map(([k, v]) => [k, v.default])
      )
      setParams(defaults)
    }
  }

  const isPretrainedModel = model?.id === 'lgbm'

  async function handleRun() {
    if (!series || !model) return
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const res = await runForecast({
        item_id:    series.item_id,
        store_id:   series.store_id,
        model_id:   model.id,
        train_end:  trainEnd,
        params,
        param_mode: paramMode,
      })
      setResult(res)
    } catch (e) {
      const msg = e.response?.data?.detail ?? e.message ?? 'Lỗi không xác định'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  const canRun = series && model && !loading

  // Khi ở chế độ optimal, khoá mọi param TRỪ horizon (horizon không thuộc
  // không gian tuning — xem benchmark/tune_params.py)
  // Nếu là model pre-train, cũng khoá mọi param TRỪ horizon.
  const readOnlyKeys = (paramMode === 'optimal' || isPretrainedModel) && model
    ? Object.keys(model.params).filter(k => k !== 'horizon')
    : []

  return (
    <div className="flex flex-1 overflow-hidden">

      {/* ── Sidebar ──────────────────────────────────────────────────────── */}
      <aside className="w-72 bg-gray-900 border-r border-gray-800
                        flex flex-col overflow-y-auto flex-shrink-0">
        <div className="flex flex-col gap-5 p-4 flex-1">
          <SeriesSelector onChange={setSeries} />
          <ModelSelector  onChange={handleModelChange} />
          <TrainEndSelector
            value={trainEnd}
            onChange={setTrainEnd}
            dateRange={dateRange}
          />
          {model && (
            <ParamModeToggle
              mode={isPretrainedModel ? 'pretrained' : paramMode}
              onChange={handleParamModeChange}
              optimalMeta={optimalMeta}
              optimalLoading={optimalLoading}
              isPretrained={isPretrainedModel}
            />
          )}
          {/* Model có bucket (LightGBM) + đang ở chế độ optimal → hiển thị
              tóm tắt tham số RIÊNG theo bucket, KHÔNG dùng ParamPanel (gây
              hiểu nhầm vì mỗi bucket 1 giá trị khác nhau, không thể gộp
              thành 1 slider chung) */}
          {model && paramMode === 'optimal' && optimalMeta?.mode === 'per_bucket' && !isPretrainedModel && (
            <BucketParamsSummary bucketOverrides={optimalMeta.bucket_overrides} />
          )}
          {model && Object.keys(model.params).length > 0
            && !(paramMode === 'optimal' && optimalMeta?.mode === 'per_bucket' && !isPretrainedModel) && (
            <ParamPanel
              schema={model.params}
              values={params}
              onChange={setParams}
              readOnlyKeys={readOnlyKeys}
            />
          )}
        </div>

        <div className="p-4 border-t border-gray-800">
          <button
            onClick={handleRun}
            disabled={!canRun}
            className={`w-full flex items-center justify-center gap-2 py-3 rounded-lg
                        font-semibold text-sm transition-all ${
              canRun
                ? 'bg-blue-600 hover:bg-blue-500 text-white shadow-lg shadow-blue-900/30'
                : 'bg-gray-800 text-gray-500 cursor-not-allowed'
            }`}
          >
            {loading
              ? <>
                  <div className="w-4 h-4 border-2 border-white border-t-transparent
                                  rounded-full animate-spin" />
                  Đang chạy...
                </>
              : <>
                  <Play className="w-4 h-4" />
                  {isPretrainedModel ? 'Instant Predict' : 'Run Forecast'}
                </>
            }
          </button>

          {!series && (
            <p className="text-gray-500 text-xs mt-2 text-center">
              Chọn series để bắt đầu
            </p>
          )}
        </div>
      </aside>

      {/* ── Main ─────────────────────────────────────────────────────────── */}
      <main className="flex-1 overflow-y-auto p-6">
        {loading  && <LoadingState modelName={model?.name} />}
        {error    && !loading && <ErrorState message={error} />}
        {result   && !loading && <ForecastChart data={result} />}
        {!result  && !loading && !error && <EmptyState />}
      </main>
    </div>
  )
}