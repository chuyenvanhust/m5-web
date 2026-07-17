import { Routes, Route } from 'react-router-dom'
import Navbar from './components/Navbar'
import HomePage from './pages/HomePage'
import ForecastPage from './pages/ForecastPage'
import BenchmarkPage from './pages/BenchmarkPage'
import DataExplorerPage from './pages/DataExplorerPage'

export default function App() {
  return (
    <div className="flex flex-col h-screen bg-gray-950 text-white overflow-hidden">
      <Navbar />
      <Routes>
        <Route path="/"          element={<HomePage />} />
        <Route path="/forecast"  element={<ForecastPage />} />
        <Route path="/benchmark" element={<BenchmarkPage />} />
        <Route path="/data"      element={<DataExplorerPage />} />
      </Routes>
    </div>
  )
}
