import { NavLink } from 'react-router-dom'
import { LayoutDashboard, LineChart, BarChart3, Database } from 'lucide-react'

const links = [
  { to: '/',          label: 'Tổng quan',     icon: LayoutDashboard, end: true },
  { to: '/forecast',  label: 'Dự báo',        icon: LineChart },
  { to: '/benchmark', label: 'Benchmark',     icon: BarChart3 },
  { to: '/data',      label: 'Dữ liệu',       icon: Database },
]

export default function Navbar() {
  return (
    <nav className="h-12 bg-gray-900 border-b border-gray-800 flex items-center
                     px-4 gap-1 flex-shrink-0 z-10">
      <div className="font-bold text-white text-sm mr-4 flex items-center gap-1.5">
        <BarChart3 className="w-4 h-4 text-blue-400" />
        M5 Forecasting
      </div>
      {links.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          className={({ isActive }) =>
            `flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-md font-medium transition-colors ${
              isActive
                ? 'bg-blue-600 text-white'
                : 'text-gray-400 hover:text-gray-200 hover:bg-gray-800'
            }`
          }
        >
          <Icon className="w-3.5 h-3.5" />
          {label}
        </NavLink>
      ))}
    </nav>
  )
}
