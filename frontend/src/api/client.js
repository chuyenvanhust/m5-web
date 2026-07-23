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

// LightGBM luôn dùng model pretrained (bỏ param_mode "optimal"/Optuna)
export const runForecast = (payload) =>
  api.post('/forecast/run', payload).then(r => r.data)

// ── Benchmark ─────────────────────────────────────────────────────────────────
// Chấm điểm LightGBM (pretrained) + ARIMA (tự train) trên 100 series đã chọn.

export const getBenchmarkSummary = () =>
  api.get('/benchmark/summary').then(r => r.data)

export const getBenchmarkResults = () =>
  api.get('/benchmark/results').then(r => r.data)

// quick=true → 5 series demo nhanh; quick=false → đủ 100 series
export const runBenchmark = (size = 100) =>
  api.post('/benchmark/run', { size }).then(r => r.data)

export const getStorageBenchmark = () =>
  api.get('/benchmark/storage').then(r => r.data)

export const runStorageBenchmark = () =>
  api.post('/benchmark/storage/run').then(r => r.data)
