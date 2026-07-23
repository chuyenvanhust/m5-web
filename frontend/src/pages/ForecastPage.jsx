import { useState, useEffect } from 'react'
import SeriesSelector from '../components/SeriesSelector'
import ModelSelector  from '../components/ModelSelector'
import ParamPanel     from '../components/ParamPanel'
import ForecastChart  from '../components/ForecastChart'
import { runForecast, getDateRange } from '../api/client'
import { Play, AlertCircle, Info, Sparkles } from 'lucide-react'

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
        <p>3. Chọn model dự báo (LightGBM = pretrained, tức thì; ARIMA = tự train)</p>
        <p>4. Nhấn <strong className="text-white">Run Forecast</strong></p>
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
        LightGBM (pretrained) thường dưới 1 giây · ARIMA có thể mất 5–30 giây
      </p>
    </div>
  )
}

// TrainEndSelector has been removed as we use fixed splits (Public/Validation/Private)
// ── Ghi chú chế độ tham số: LightGBM luôn pretrained, ARIMA luôn tự điều chỉnh ──
function ParamModeNote({ isPretrained }) {
  if (!isPretrained) return null
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
        Chế độ tham số
      </h3>
      <div className="bg-blue-900/30 border border-blue-800 rounded-lg p-3 text-xs">
        <p className="text-blue-400 font-medium mb-1 flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5" />
          Pretrained Model
        </p>
        <p className="text-gray-400">
          Model đã được train sẵn (offline, ngoài app này — xem models/pretrained/README.md)
          và nạp trực tiếp để dự báo tức thì, không cần tự điều chỉnh tham số.
        </p>
      </div>
    </div>
  )
}

// ── Forecast page ─────────────────────────────────────────────────────────────
export default function ForecastPage() {
  const [series,       setSeries]       = useState(null)
  const [model,        setModel]        = useState(null)
  const [params,       setParams]       = useState({})
  const [trainEnd,     setTrainEnd]     = useState('2016-05-22')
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
  }

  const isPretrainedModel = model?.id === 'lgbm'

  async function handleRun() {
    if (!series || !model) return
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const res = await runForecast({
        item_id:   series.item_id,
        store_id:  series.store_id,
        model_id:  model.id,
        train_end: trainEnd,
        params,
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

  // LightGBM pretrained: khoá mọi param TRỪ horizon (params khác không có ý
  // nghĩa gì vì model không train lại ở đây).
  const readOnlyKeys = isPretrainedModel && model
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

          {model && <ParamModeNote isPretrained={isPretrainedModel} />}
          {model && Object.keys(model.params).length > 0 && (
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
