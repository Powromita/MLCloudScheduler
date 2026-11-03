// src/components/Sidebar.jsx — research navigation
import { useEffect, useState } from 'react';
import { NavLink } from 'react-router-dom';
import { healthAPI } from '../services/api';

const NAV = [
  { section: 'Research', items: [
    { to: '/',            label: 'Overview'     },
    { to: '/methodology', label: 'Methodology'  },
    { to: '/model',       label: 'CNN-BiLSTM'   },
    { to: '/results',     label: 'Results'      },
    { to: '/report',      label: 'Report'       },
  ]},
  { section: 'Data & Models', items: [
    { to: '/real-world',  label: 'Dataset'          },
    { to: '/training',    label: 'Model Training'   },
    { to: '/comparison',  label: 'Model Comparison' },
  ]},
  { section: 'Experiments', items: [
    { to: '/findings',    label: 'Scheduler Lab' },
    { to: '/what-if',     label: 'What-if Simulator' },
  ]},
  // Debugging views — not part of the presentation, so shown muted.
  { section: 'Logs', muted: true, items: [
    { to: '/metrics',  label: 'Metrics'     },
    { to: '/logs',     label: 'Run Logs'    },
    { to: '/anomaly',  label: 'Anomaly Log' },
  ]},
];

function useBackendHealth(intervalMs = 30000) {
  const [online, setOnline] = useState(null);
  useEffect(() => {
    let alive = true;
    const check = () => healthAPI.get()
      .then(() => alive && setOnline(true))
      .catch(() => alive && setOnline(false));
    check();
    const id = setInterval(check, intervalMs);
    return () => { alive = false; clearInterval(id); };
  }, [intervalMs]);
  return online;
}

export default function Sidebar() {
  const online = useBackendHealth();
  const statusText = online == null ? 'Checking backend…' : online ? 'Backend online' : 'Backend offline';
  const statusColor = online == null ? 'var(--text-muted)' : online ? 'var(--green)' : 'var(--red)';

  return (
    <aside className="sidebar">
      <div className="sidebar-logo">
        <div className="logo-badge">Research Project</div>
        <h2>ML-Based Adaptive<br/>Cloud Resource Scheduling</h2>
        <span>Major Project — Phase 3</span>
      </div>

      <nav className="sidebar-nav">
        {NAV.map(({ section, items, muted }) => (
          <div key={section} className={muted ? 'nav-muted' : undefined}>
            <div className="nav-section-label">{section}</div>
            {items.map(({ to, label }) => (
              <NavLink key={to} to={to} end={to === '/'}
                className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}>
                <span className="nav-icon">▸</span>
                {label}
              </NavLink>
            ))}
          </div>
        ))}
      </nav>

      <div style={{ padding: '16px 20px', borderTop: '1px solid var(--border)' }}>
        <div style={{ fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.7 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            {online && <span className="pulse-dot" />}
            <span style={{ color: statusColor, fontWeight: 600, fontSize: 11 }}>{statusText}</span>
          </div>
          <div className="mono" style={{ fontSize: 10 }}>Bitbrains GWA-T-12 · 5-min steps</div>
          <div className="mono" style={{ fontSize: 10 }}>CPU · Memory · Network · Disk</div>
        </div>
      </div>
    </aside>
  );
}
