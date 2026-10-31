// src/charts/ArchitectureDiagram.jsx — CNN-BiLSTM architecture as inline SVG
// Two rows read left → right, then the second row continues from the right edge.

const STAGES_TOP = [
  { title: 'History window', lines: ['last 45 steps × 4', 'CPU · MEM · NET · DISK'], kind: 'io' },
  { title: 'Per-window norm', lines: ['RevIN: subtract mean,', 'divide by std'], kind: 'norm' },
  { title: 'Feature eng.', lines: ['value · 5 lags', 'roll mean/std → 32/step'], kind: 'feat' },
  { title: 'Conv1D + Pool', lines: ['64 filters, k=3', 'MaxPool(2)'], kind: 'layer' },
  { title: 'BiLSTM ×2', lines: ['64 → Dropout 0.2', '→ 32 (bidirectional)'], kind: 'layer' },
];

const STAGES_BOTTOM = [
  { title: 'Temporal attention', lines: ['additive (Bahdanau)', 'weights over time'], kind: 'layer' },
  { title: 'Dense(32)', lines: ['ReLU'], kind: 'layer' },
  { title: 'Quantile heads', lines: ['P50 and P90', '5 steps × 4 resources'], kind: 'head' },
  { title: 'De-normalise', lines: ['change × window std', '(undo RevIN)'], kind: 'norm' },
  { title: 'Forecast', lines: ['last value + change', 't+5 … t+25 min'], kind: 'io' },
];

const FILL = {
  io: '#1d2433', norm: '#2a2238', feat: '#22302a', layer: '#1b1b1b', head: '#33291b',
};
const STROKE = {
  io: '#60a5fa', norm: '#a78bfa', feat: '#4ade80', layer: '#5a5a5a', head: '#fbbf24',
};

const W = 150, H = 66, GAP = 30, X0 = 10, ROW1 = 20, ROW2 = 150;
const x = (i) => X0 + i * (W + GAP);

function Box({ s, cx, cy }) {
  return (
    <g>
      <rect x={cx} y={cy} width={W} height={H} rx={8} fill={FILL[s.kind]} stroke={STROKE[s.kind]} strokeWidth={1.4} />
      <text x={cx + W / 2} y={cy + 22} textAnchor="middle" fill="#e5e5e5" fontSize={12.5} fontWeight={700}
            fontFamily="Inter, sans-serif">{s.title}</text>
      {s.lines.map((l, i) => (
        <text key={l} x={cx + W / 2} y={cy + 40 + i * 14} textAnchor="middle" fill="#9a9a9a" fontSize={10.5}
              fontFamily="JetBrains Mono, monospace">{l}</text>
      ))}
    </g>
  );
}

function Arrow({ x1, y1, x2, y2 }) {
  return <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#777" strokeWidth={1.4} markerEnd="url(#arrow)" />;
}

export default function ArchitectureDiagram() {
  const width = x(STAGES_TOP.length - 1) + W + X0;
  const height = ROW2 + H + 16;
  const bottomX = (i) => x(STAGES_BOTTOM.length - 1 - i); // second row runs right → left
  return (
    <div style={{ overflowX: 'auto' }}>
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" style={{ minWidth: 760, display: 'block' }}
           role="img" aria-label="CNN-BiLSTM architecture diagram">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#777" />
          </marker>
        </defs>

        {STAGES_TOP.map((s, i) => <Box key={s.title} s={s} cx={x(i)} cy={ROW1} />)}
        {STAGES_TOP.slice(0, -1).map((_, i) => (
          <Arrow key={i} x1={x(i) + W} y1={ROW1 + H / 2} x2={x(i + 1) - 2} y2={ROW1 + H / 2} />
        ))}

        {/* turn down from the last top box to the first bottom box */}
        <Arrow x1={x(STAGES_TOP.length - 1) + W / 2} y1={ROW1 + H} x2={bottomX(0) + W / 2} y2={ROW2 - 2} />

        {STAGES_BOTTOM.map((s, i) => <Box key={s.title} s={s} cx={bottomX(i)} cy={ROW2} />)}
        {STAGES_BOTTOM.slice(0, -1).map((_, i) => (
          <Arrow key={i} x1={bottomX(i)} y1={ROW2 + H / 2} x2={bottomX(i + 1) + W + 2} y2={ROW2 + H / 2} />
        ))}

        {/* residual path: the last observed value is added back to the predicted change */}
        <line x1={x(0) + W / 2} y1={ROW1 + H} x2={x(0) + W / 2} y2={ROW2 - 2}
              stroke="#60a5fa" strokeDasharray="5 4" strokeWidth={1.3} markerEnd="url(#arrow)" />
        <text x={x(0) + W / 2 + 8} y={(ROW1 + H + ROW2) / 2 + 4} fill="#60a5fa" fontSize={10.5}
              fontFamily="Inter, sans-serif">last observed value (residual target)</text>
      </svg>
    </div>
  );
}
