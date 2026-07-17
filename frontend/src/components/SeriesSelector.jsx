import { useState, useEffect, useRef } from 'react'
import { Search, ChevronDown } from 'lucide-react'
import { searchSeries, getStores, getSeriesStats } from '../api/client'

export default function SeriesSelector({ onChange }) {
  const [query,    setQuery]    = useState('')
  const [stores,   setStores]   = useState([])
  const [selStore, setSelStore] = useState('')
  const [results,  setResults]  = useState([])
  const [selected, setSelected] = useState(null)
  const [stats,    setStats]    = useState(null)
  const [open,     setOpen]     = useState(false)
  const [loading,  setLoading]  = useState(false)
  const ref = useRef()

  // Load stores on mount
  useEffect(() => {
    getStores().then(setStores).catch(() => {})
  }, [])

  // Search when query or store changes
  useEffect(() => {
    if (query.length < 2 && !selStore) { setResults([]); return }
    setLoading(true)
    const timer = setTimeout(() => {
      searchSeries(query, selStore)
        .then(r => { setResults(r); setLoading(false) })
        .catch(() => setLoading(false))
    }, 300)
    return () => clearTimeout(timer)
  }, [query, selStore])

  // Close dropdown on outside click
  useEffect(() => {
    const handler = (e) => { if (!ref.current?.contains(e.target)) setOpen(false) }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  function select(item) {
    setSelected(item)
    setOpen(false)
    setQuery(item.item_id)
    onChange(item)
    // Load stats
    getSeriesStats(item.item_id, item.store_id)
      .then(setStats)
      .catch(() => setStats(null))
  }

  return (
    <div className="flex flex-col gap-3">
      <h3 className="text-white font-semibold text-sm uppercase tracking-wider">
        Series
      </h3>

      {/* Store filter */}
      <div className="relative">
        <ChevronDown className="absolute right-2 top-2 text-gray-400 w-4 h-4 pointer-events-none" />
        <select
          value={selStore}
          onChange={e => setSelStore(e.target.value)}
          className="w-full bg-gray-800 text-gray-200 text-sm rounded px-3 py-2
                     border border-gray-700 appearance-none focus:outline-none
                     focus:border-blue-500"
        >
          <option value="">Tất cả stores</option>
          {stores.map(s => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
      </div>

      {/* Item search */}
      <div className="relative" ref={ref}>
        <Search className="absolute left-2.5 top-2.5 text-gray-400 w-4 h-4 pointer-events-none" />
        <input
          type="text"
          placeholder="Nhập item_id (vd: FOODS_1_001)"
          value={query}
          onChange={e => { setQuery(e.target.value); setOpen(true) }}
          onFocus={() => setOpen(true)}
          className="w-full bg-gray-800 text-gray-200 text-sm rounded pl-8 pr-3 py-2
                     border border-gray-700 focus:outline-none focus:border-blue-500"
        />

        {open && (results.length > 0 || loading) && (
          <div className="absolute z-50 w-full mt-1 bg-gray-800 border border-gray-700
                          rounded shadow-xl max-h-52 overflow-y-auto">
            {loading && (
              <div className="px-3 py-2 text-gray-400 text-xs">Đang tìm...</div>
            )}
            {results.map((item, i) => (
              <button
                key={i}
                onClick={() => select(item)}
                className="w-full text-left px-3 py-2 text-sm text-gray-200
                           hover:bg-gray-700 flex justify-between items-center"
              >
                <span className="font-mono">{item.item_id}</span>
                <span className="text-gray-400 text-xs">{item.store_id}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Stats card */}
      {selected && stats && (
        <div className="bg-gray-800 rounded-lg p-3 border border-gray-700 text-xs">
          <div className="flex justify-between mb-2">
            <span className="text-gray-400">Item</span>
            <span className="text-white font-mono">{selected.item_id}</span>
          </div>
          <div className="flex justify-between mb-2">
            <span className="text-gray-400">Store</span>
            <span className="text-white">{selected.store_id}</span>
          </div>
          <div className="flex justify-between mb-2">
            <span className="text-gray-400">Demand type</span>
            <span className={`font-medium ${
              stats.demand_type === 'regular'
                ? 'text-green-400' : 'text-yellow-400'
            }`}>
              {stats.demand_type}
            </span>
          </div>
          <div className="flex justify-between mb-2">
            <span className="text-gray-400">Mean sales</span>
            <span className="text-white">{stats.mean_sales?.toFixed(2)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-400">Zero ratio</span>
            <span className="text-white">{(stats.zero_ratio * 100).toFixed(1)}%</span>
          </div>
        </div>
      )}
    </div>
  )
}
