import React, { useEffect, useState } from 'react';

export default function BenchmarkDashboard() {
  const [metrics, setMetrics] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch('http://localhost:8000/api/benchmark/summary')
      .then(res => {
        if (!res.ok) throw new Error("Chưa có dữ liệu thống kê.");
        return res.json();
      })
      .then(data => { setMetrics(data); setLoading(false); })
      .catch(err => { console.error(err); setLoading(false); });
  }, []);

  if (loading) return <div className="p-6 text-gray-600">⏳ Đang tải thông tin phân tích tài nguyên Big Data...</div>;

  return (
    <div className="p-6 bg-gray-50 min-h-screen font-sans">
      <div className="max-w-6xl mx-auto bg-white p-6 rounded-xl shadow-md">
        <h2 className="text-2xl font-bold text-slate-800 border-b pb-3 mb-4">
          📊 Bảng Phân Tích Hiệu Năng & Độ Chính Xác Tổng Hợp
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-slate-800 text-white text-sm">
                <th className="p-3 rounded-l">Thuật Toán</th>
                <th className="p-3">Trung Bình MAE</th>
                <th className="p-3">Trung Bình RMSE</th>
                <th className="p-3">Thời Gian Học (s)</th>
                <th className="p-3 rounded-r">Bộ Nhớ Đỉnh (MB)</th>
              </tr>
            </thead>
            <tbody className="text-sm text-slate-700">
              {metrics.map((item, index) => (
                <tr key={index} className="border-b hover:bg-slate-50 transition-colors">
                  <td className="p-3 font-semibold uppercase text-indigo-600">{item.model}</td>
                  <td className="p-3">{item.mae}</td>
                  <td className="p-3 font-bold text-emerald-600">{item.rmse}</td>
                  <td className="p-3 text-amber-600">{item.train_time_sec}s</td>
                  <td className="p-3">{item.peak_memory_mb} MB</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}