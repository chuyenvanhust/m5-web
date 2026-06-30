import axios from 'axios'

const api = axios.create({ baseURL: '/api' })

// ── Data ──────────────────────────────────────────────────────────────────────

export const searchSeries = (q = '', storeId = '') =>
  api.get('/data/search', { params: { q, store_id: storeId, limit: 100 } })
    .then(r => r.data.results)

export const getStores = () =>
  api.get('/data/stores').then(r => r.data.stores)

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

export const runForecast = (payload) =>
  api.post('/forecast/run', payload).then(r => r.data)
