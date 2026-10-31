// src/components/ui.jsx — small shared building blocks
import { ROLE_META, roleOf } from '../constants/modelConfig';

export function StatBox({ label, value, sub, color }) {
  return (
    <div className="stat-box">
      <div className="stat-label">{label}</div>
      <div className="stat-value" style={color ? { color } : undefined}>{value ?? '—'}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

export function PageHeader({ title, subtitle }) {
  return (
    <div className="page-header">
      <div className="page-title">{title}</div>
      {subtitle && <div className="page-subtitle">{subtitle}</div>}
    </div>
  );
}

export function Callout({ tone, children }) {
  return <div className={`callout${tone ? ` callout-${tone}` : ''}`}>{children}</div>;
}

export function Empty({ children }) {
  return (
    <div className="empty-state">
      <span className="empty-state-icon">—</span>
      <span>{children}</span>
    </div>
  );
}

export function Loading() {
  return <div className="empty-state"><span className="loading-spinner" /></div>;
}

export function RoleBadge({ model }) {
  const role = ROLE_META[roleOf(model)];
  return <span className={`badge ${role.badge}`} style={{ marginLeft: 6, fontSize: 10 }}>{role.label}</span>;
}
