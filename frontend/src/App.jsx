// src/App.jsx — research dashboard
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import Sidebar                   from './components/Sidebar';
import DashboardPage             from './pages/DashboardPage';
import MethodologyPage           from './pages/MethodologyPage';
import ModelPage                 from './pages/ModelPage';
import ResultsPage               from './pages/ResultsPage';
import RealWorldDatasetPage      from './pages/RealWorldDatasetPage';
import TrainingPage              from './pages/TrainingPage';
import ModelComparisonPage       from './pages/ModelComparisonPage';
import FindingsPage              from './pages/FindingsPage';
import WhatIfPage                from './pages/WhatIfPage';
import ReportPage                from './pages/ReportPage';
import MetricsPage               from './pages/MetricsPage';
import LogsPage                  from './pages/LogsPage';
import AnomalyLogPage            from './pages/AnomalyLogPage';
import './styles/global.css';

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <Sidebar />
        <main className="main-content">
          <Routes>
            <Route path="/"                       element={<DashboardPage />} />
            <Route path="/methodology"            element={<MethodologyPage />} />
            <Route path="/model"                  element={<ModelPage />} />
            <Route path="/results"                element={<ResultsPage />} />
            <Route path="/report"                 element={<ReportPage />} />
            <Route path="/real-world"             element={<RealWorldDatasetPage />} />
            <Route path="/training"               element={<TrainingPage />} />
            <Route path="/comparison"             element={<ModelComparisonPage />} />
            <Route path="/findings"               element={<FindingsPage />} />
            <Route path="/what-if"                element={<WhatIfPage />} />
            <Route path="/metrics"                element={<MetricsPage />} />
            <Route path="/logs"                   element={<LogsPage />} />
            <Route path="/anomaly"                element={<AnomalyLogPage />} />
          </Routes>
        </main>
      </div>
      <Toaster
        position="top-right"
        toastOptions={{
          style: {
            background: '#111', color: '#e5e5e5', border: '1px solid #2a2a2a',
            fontSize: '13px', fontFamily: 'Inter, sans-serif',
          },
        }}
      />
    </BrowserRouter>
  );
}
