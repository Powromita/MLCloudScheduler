import { MODEL_META, RESOURCE_CONFIG } from '../constants/modelConfig';

export default function ModelStatusCard({ model, metrics }) {
  const metadata = MODEL_META[model];
  const data = metrics?.[model];
  const ready = Boolean(
    data &&
    (data.ready !== false || data.r2 != null || data.rmse != null ||
      data.mae != null || data.accuracy != null),
  );

  return (
    <div className="card" style={{ borderTop: `3px solid ${metadata.color}` }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
        <span style={{ fontSize: 22 }}>{metadata.icon}</span>
        <div>
          <div style={{ fontWeight: 800, fontSize: 15, color: 'var(--text-primary)' }}>
            {metadata.label}
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{metadata.desc}</div>
        </div>
        <span className={`badge ${metadata.badge}`} style={{ marginLeft: 'auto' }}>
          {ready ? '✓ Ready' : '⚠ Not Ready'}
        </span>
      </div>
      {ready ? (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
          {[
            ['R²', data.r2, metadata.color],
            ['RMSE', data.rmse, 'var(--text-secondary)'],
            ['MAE', data.mae, 'var(--text-muted)'],
            ['Accuracy', data.accuracy != null ? data.accuracy * 100 : null, 'var(--text-primary)'],
          ].map(([label, value, color]) => (
            <div key={label} style={{ textAlign: 'center', background: 'var(--bg-input)', borderRadius: 'var(--radius-sm)', padding: '8px 4px' }}>
              <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.07em' }}>{label}</div>
              <div style={{ fontSize: 18, fontWeight: 800, color, fontVariantNumeric: 'tabular-nums' }}>
                {value == null ? '—' : label === 'Accuracy' ? `${value.toFixed(2)}%` : value.toFixed(4)}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div style={{ textAlign: 'center', padding: '16px 0', color: 'var(--text-muted)', fontSize: 13 }}>
          Train this model to see metrics
        </div>
      )}
      {RESOURCE_CONFIG.some(({ field }) => data?.[field] != null) && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8, marginTop: 12 }}>
          {RESOURCE_CONFIG.map(({ label, field }) => (
            <div key={field} style={{ textAlign: 'center', background: 'var(--bg-input)', borderRadius: 'var(--radius-sm)', padding: '8px 4px' }}>
              <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.07em' }}>{label} R²</div>
              <div style={{ fontSize: 16, fontWeight: 800, color: 'var(--text-primary)', fontVariantNumeric: 'tabular-nums' }}>
                {data[field]?.toFixed(4) ?? '—'}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
