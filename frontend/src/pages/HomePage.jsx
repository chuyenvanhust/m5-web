import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { LineChart, BarChart3, Database, Cpu, Calendar, ArrowRight } from 'lucide-react'
import { getDateRange, getItems, getStores } from '../api/client'

function StatCard({ icon: Icon, label, value, color }) {
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex items-center gap-3">
      <div className={`w-10 h-10 rounded-lg flex items-center justify-center bg-${color}-900/30`}>
        <Icon className={`w-5 h-5 text-${color}-400`} />
      </div>
      <div>
        <div className="text-gray-400 text-xs">{label}</div>
        <div className="text-white font-bold text-lg font-mono">{value ?? '—'}</div>
      </div>
    </div>
  )
}

function FeatureCard({ to, icon: Icon, title, desc, color }) {
  return (
    <Link
      to={to}
      className="group bg-gray-900 border border-gray-800 hover:border-blue-600/60
                 rounded-xl p-5 flex flex-col gap-3 transition-colors"
    >
      <div className={`w-10 h-10 rounded-lg flex items-center justify-center bg-${color}-900/30`}>
        <Icon className={`w-5 h-5 text-${color}-400`} />
      </div>
      <div>
        <h3 className="text-white font-semibold text-sm flex items-center gap-1.5">
          {title}
          <ArrowRight className="w-3.5 h-3.5 opacity-0 group-hover:opacity-100 transition-opacity" />
        </h3>
        <p className="text-gray-400 text-xs mt-1 leading-relaxed">{desc}</p>
      </div>
    </Link>
  )
}

export default function HomePage() {
  const [dateRange, setDateRange] = useState(null)
  const [itemCount,  setItemCount]  = useState(null)
  const [storeCount, setStoreCount] = useState(null)

  useEffect(() => {
    getDateRange().then(setDateRange).catch(() => {})
    getItems().then(l => setItemCount(l.length)).catch(() => {})
    getStores().then(l => setStoreCount(l.length)).catch(() => {})
  }, [])

  return (
    <main className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto flex flex-col gap-6">

        {/* Header */}
        <div>
          <h1 className="text-white font-bold text-2xl mb-2">
            Hệ thống xử lý Dữ liệu lớn cho dự báo nhu cầu bán lẻ
          </h1>
          <p className="text-gray-400 text-sm leading-relaxed max-w-3xl">
            Đánh giá hiệu năng và độ chính xác của các thuật toán dự báo chuỗi thời gian
            (ARIMA, LightGBM, LSTM) trên nền tảng dữ liệu bán lẻ quy mô lớn — dataset
            M5 Forecasting (Walmart, Kaggle), ~59 triệu dòng, 30.490 series.
          </p>
        </div>

        {/* Quick stats */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <StatCard icon={Calendar} label="Khoảng thời gian"
            value={dateRange ? `${dateRange.start} → ${dateRange.end}` : '...'} color="blue" />
          <StatCard icon={Database} label="Số sản phẩm (item_id)" value={itemCount} color="emerald" />
          <StatCard icon={Database} label="Số cửa hàng (store_id)" value={storeCount} color="amber" />
          <StatCard icon={Cpu} label="Models" value="3 (ARIMA / LGBM / LSTM)" color="purple" />
        </div>

        {/* Feature navigation */}
        <div>
          <h2 className="text-white font-semibold text-sm uppercase tracking-wider mb-3">
            Chức năng
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <FeatureCard
              to="/forecast" icon={LineChart} color="blue"
              title="Dự báo theo series"
              desc="Chọn 1 cặp item_id/store_id, chạy ARIMA / LightGBM / LSTM, xem chart và so sánh actual vs forecast."
            />
            <FeatureCard
              to="/benchmark" icon={BarChart3} color="indigo"
              title="Benchmark mô hình"
              desc="So sánh accuracy (MAE/RMSE) cùng thời gian train, CPU và RAM tiêu thụ giữa 3 thuật toán trên 100 series mẫu."
            />
            <FeatureCard
              to="/data" icon={Database} color="emerald"
              title="Khám phá dữ liệu"
              desc="Tìm kiếm series, xem thống kê (demand type, mean sales, zero ratio) và preview lịch sử bán hàng."
            />
          </div>
        </div>

        {/* Spec summary */}
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-5">
          <h2 className="text-white font-semibold text-sm uppercase tracking-wider mb-3">
            Trọng tâm kỹ thuật
          </h2>
          <ul className="text-gray-400 text-sm space-y-2 leading-relaxed list-disc list-inside">
            <li>
              <span className="text-gray-300">Khoa học máy tính:</span> so sánh không chỉ accuracy
              mà cả thời gian huấn luyện và tài nguyên CPU/RAM của ARIMA (thống kê) so với LSTM
              (Deep Learning) và LightGBM (gradient boosting).
            </li>
            <li>
              <span className="text-gray-300">Dữ liệu:</span> ETL pipeline xử lý dataset M5 (Walmart,
              Kaggle, ~59 triệu dòng); truy vấn tối ưu qua DuckDB (columnar, đọc thẳng Parquet) có
              benchmark so sánh với SQLite.
            </li>
            <li>
              <span className="text-gray-300">Phần mềm:</span> script automation testing tự động chạy
              cả 3 model trên 100 series × 8 fold walk-forward, kết quả hiển thị tại trang Benchmark.
            </li>
          </ul>
        </div>
      </div>
    </main>
  )
}
