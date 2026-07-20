import axios from 'axios'

const api = axios.create({ baseURL: '/api' })

// ── Data ──────────────────────────────────────────────────────────────────────

export const searchSeries = (q = '', storeId = '') =>
  api.get('/data/search', { params: { q, store_id: storeId, limit: 100 } })
    .then(r => r.data.results)

export const getStores = () =>
  api.get('/data/stores').then(r => r.data.stores)

export const getItems = () =>
  api.get('/data/items').then(r => r.data.items)

export const getStoresForItem = (itemId) =>
  api.get(`/data/stores/${itemId}`).then(r => r.data.stores)

export const getSeriesStats = (itemId, storeId) =>
  api.get(`/data/stats/${itemId}/${storeId}`).then(r => r.data)

export const getSeriesPreview = (itemId, storeId, days = 180) =>
  api.get(`/data/preview/${itemId}/${storeId}`, { params: { days } })
    .then(r => r.data)

export const getDateRange = () =>
  api.get('/data/date-range').then(r => r.data)

// ── Forecast ──────────────────────────────────────────────────────────────────

export const getModels = () =>
  api.get('/forecast/models').then(r => r.data.models)

// payload có thể có thêm { param_mode: 'manual' | 'optimal' }
export const runForecast = (payload) =>
  api.post('/forecast/run', payload).then(r => r.data)

// ── Benchmark ─────────────────────────────────────────────────────────────────

export const getBenchmarkSummary = () =>
  api.get('/benchmark/summary').then(r => r.data)

export const getBenchmarkResults = () =>
  api.get('/benchmark/results').then(r => r.data)

// quick: bool, paramMode: 'manual' | 'optimal'
export const runBenchmark = (quick = true, paramMode = 'manual') =>
  api.post('/benchmark/run', { quick, param_mode: paramMode }).then(r => r.data)

export const runOfflineTrainLgbm = () =>
  api.post('/benchmark/train-offline/lgbm').then(r => r.data)

export const runArimaBenchmark = () =>
  api.post('/benchmark/run-arima').then(r => r.data)

export const getStorageBenchmark = () =>
  api.get('/benchmark/storage').then(r => r.data)

export const runStorageBenchmark = () =>
  api.post('/benchmark/storage/run').then(r => r.data)

// ── Optuna hyperparameter tuning ────────────────────────────────────────────────

// Trả về null (thay vì throw) nếu model chưa được tune — tiện dùng trực tiếp
// trong ForecastPage mà không cần try/catch ở nơi gọi.
export const getBestParams = (modelId) =>
  api.get(`/benchmark/best-params/${modelId}`)
    .then(r => r.data)
    .catch(() => null)

export const getAllBestParams = () =>
  api.get('/benchmark/best-params').then(r => r.data).catch(() => ({}))

// options: { models?: string[], n_trials?: number, n_series?: number, n_folds?: number }
export const runTuning = (options = {}) =>
  api.post('/benchmark/tune', options).then(r => r.data)

// { running: bool, models?, n_trials?, n_series?, n_folds?, pid?, started_at?, last_run? }
export const getTuningStatus = () =>
  api.get('/benchmark/tune/status').then(r => r.data)