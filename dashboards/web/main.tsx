import { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  arc,
  area,
  curveMonotoneX,
  group,
  line,
  pie,
  scaleLinear,
  sum,
} from "d3";
import {
  Zap,
  Download,
  Sun,
  House,
  ArrowUpRight,
  ArrowDownRight,
  Wallet,
  UtilityPole,
  CalendarDays,
} from "lucide-react";
import raw from "../solar.csv?raw";
import {
  parse,
  select,
  labels,
  fmt,
  range,
  stamp,
  download,
  totals,
} from "./metrics";
import "./style.css";

const rows = parse(raw);
const sites = Array.from(new Set(rows.map((r) => r.site)));
const colors = ["#07877e", "#7670db", "#f3b454", "#65cbb4"];
const icons = [Sun, House, UtilityPole, Wallet];
type Data = ReturnType<typeof select>;
function LineChart({ data, i }: { data: Data; i: number }) {
  const [idx, hover] = useState<number | null>(null);
  const a = data.current.map((d) => d.v[i]),
    b = data.prior.map((d) => d.v[i]);
  const x = scaleLinear([0, a.length - 1], [52, 690]);
  const y = scaleLinear([0, Math.max(...a, ...b, 1)], [228, 12]).nice(4);
  const path = line<number>()
    .x((_, j) => x(j))
    .y((v) => y(v))
    .curve(curveMonotoneX);
  const fill = area<number>()
    .x((_, j) => x(j))
    .y0(228)
    .y1((v) => y(v))
    .curve(curveMonotoneX);
  const j = idx ?? a.length - 1;
  return (
    <section className="panel">
      <div className="between">
        <h2>{labels[i]} trend</h2>
        <small>{i === 3 ? "USD" : "kWh"}</small>
      </div>
      <div className="legend">
        <span>Current period</span>
        <span>Previous period</span>
      </div>
      <div className="scroll">
        <svg
          className="trend"
          viewBox="0 0 706 265"
          role="img"
          aria-label={labels[i] + " by day, current and previous periods"}
          onPointerLeave={() => hover(null)}
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            hover(
              Math.round(
                x
                  .clamp(true)
                  .invert(((e.clientX - box.left) * 706) / box.width),
              ),
            );
          }}
        >
          <defs>
            <linearGradient id="wash" x2="0" y2="1">
              <stop stopColor="#16ae96" stopOpacity=".25" />
              <stop offset="1" stopColor="#16ae96" stopOpacity=".01" />
            </linearGradient>
          </defs>
          {y.ticks(4).map((v) => (
            <g key={v}>
              <line
                x1={52}
                x2={690}
                y1={y(v)}
                y2={y(v)}
                stroke="#dae4e4"
                strokeDasharray="4 4"
              />
              <text x={42} y={y(v) + 4} textAnchor="end">
                {fmt(v, i)}
              </text>
            </g>
          ))}
          {Array.from({ length: 6 }, (_, k) =>
            Math.round((k * (a.length - 1)) / 5),
          ).map((k) => (
            <text
              key={k}
              x={x(k)}
              y={254}
              textAnchor={k === a.length - 1 ? "end" : "middle"}
            >
              {stamp(data.current[k].date)}
            </text>
          ))}
          <path d={fill(a)!} fill="url(#wash)" />
          <path
            d={path(b)!}
            stroke="#9595ce"
            fill="none"
            strokeWidth="2.3"
            strokeDasharray="6 5"
          />
          <path d={path(a)!} stroke={colors[0]} fill="none" strokeWidth="3" />
          <circle
            cx={x(j)}
            cy={y(a[j])}
            r="5"
            fill={colors[0]}
            stroke="white"
            strokeWidth="2"
          />
          {idx !== null && (
            <g
              transform={
                "translate(" + Math.max(50, Math.min(x(j) - 85, 510)) + ",5)"
              }
            >
              <rect width="185" height="58" rx="8" fill="#152e36" />
              {[data.current, data.prior].map((d, k) => (
                <text key={k} x="12" y={22 + k * 22} style={{ fill: "white" }}>
                  {stamp(d[j].date)} · {fmt(d[j].v[i], i)}{" "}
                  {i === 3 ? "" : "kWh"}
                </text>
              ))}
            </g>
          )}
        </svg>
      </div>
    </section>
  );
}
function App() {
  const [n, setN] = useState(30),
    [site, setSite] = useState("All sites"),
    [metric, setMetric] = useState(0);
  const data = select(rows, n, site);
  const mix = Array.from(
    group(data.items, (r) => r.site),
    ([name, items]) => ({ name, value: sum(items, (r) => r.generation) }),
  );
  const arcs = pie<(typeof mix)[number]>()
    .sort(null)
    .value((d) => d.value)
    .padAngle(0.028)(mix);
  const ring = arc<(typeof arcs)[number]>()
    .innerRadius(68)
    .outerRadius(88)
    .cornerRadius(5);
  return (
    <>
      <header>
        <nav>
          <b>
            <i>
              <Zap fill="white" size={21} />
            </i>
            Current
          </b>
          <a aria-current="page" href="./">
            Overview
          </a>
          <a href="./matrix.html">Daily matrix</a>
          <a href="./flows.html">Flows</a>
          <small>Synthetic data</small>
        </nav>
      </header>
      <main>
        <div className="between heading">
          <div>
            <h1>Solar overview</h1>
            <small>
              <CalendarDays size={15} />
              {range(data.current)}
            </small>
          </div>
          <div className="actions">
            <select
              aria-label="Site"
              value={site}
              onChange={(e) => setSite(e.target.value)}
            >
              {["All sites", ...sites].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
            <div className="tabs">
              {[7, 30, 90].map((d) => (
                <button key={d} aria-pressed={n === d} onClick={() => setN(d)}>
                  {d}D
                </button>
              ))}
            </div>
            <button className="export" onClick={() => download(data.items)}>
              <Download size={16} />
              Export CSV
            </button>
          </div>
        </div>
        <div className="cards">
          {data.now.map((v, i) => {
            const Icon = icons[i],
              diff = data.before[i] ? 100 * (v / data.before[i] - 1) : null;
            const spark = data.current.map((d) => d.v[i]);
            const y = scaleLinear(
              [Math.min(...spark), Math.max(...spark)],
              [31, 3],
            );
            const curve = line<number>()
              .x((_, k) => (k * 96) / (n - 1))
              .y((q) => y(q))
              .curve(curveMonotoneX);
            return (
              <button
                key={i}
                aria-pressed={metric === i}
                onClick={() => setMetric(i)}
                className="card"
              >
                <span>
                  <Icon size={17} />
                  {labels[i]}
                </span>
                <strong>
                  {fmt(v, i)} <small>{i !== 3 && "kWh"}</small>
                </strong>
                <div className="between">
                  <em className={(diff ?? 0) < 0 ? "down" : ""}>
                    {diff === null ? (
                      "N/A"
                    ) : (
                      <>
                        {diff < 0 ? (
                          <ArrowDownRight size={15} />
                        ) : (
                          <ArrowUpRight size={15} />
                        )}
                        {Math.abs(diff).toFixed(1)}%
                      </>
                    )}
                  </em>
                  <svg width="98" height="35" aria-hidden>
                    <path
                      d={curve(spark)!}
                      stroke={colors[i]}
                      strokeWidth={2}
                      fill="none"
                    />
                  </svg>
                </div>
              </button>
            );
          })}
        </div>
        <div className="charts">
          <LineChart key={metric + n + site} data={data} i={metric} />
          <section className="panel">
            <h2>Generation by site</h2>
            <svg className="ring" viewBox="-94 -94 188 188" aria-hidden>
              {arcs.map((p) => (
                <path
                  key={p.data.name}
                  d={ring(p)!}
                  fill={colors[sites.indexOf(p.data.name) % colors.length]}
                />
              ))}
              <text
                textAnchor="middle"
                y="2"
                style={{ fontSize: 24, fontWeight: 800, fill: "#172f39" }}
              >
                {fmt(data.now[0])}
              </text>
              <text textAnchor="middle" y="23">
                kWh
              </text>
            </svg>
            {mix.map((m) => (
              <div key={m.name} className="site">
                <i
                  style={{
                    background: colors[sites.indexOf(m.name) % colors.length],
                  }}
                />
                {m.name}
                <b>{fmt(m.value)} kWh</b>
                <small>
                  {data.now[0]
                    ? ((m.value * 100) / data.now[0]).toFixed(1) + "%"
                    : "—"}
                </small>
              </div>
            ))}
          </section>
        </div>
        <section className="panel" id="ledger">
          <div className="between">
            <h2>Daily totals</h2>
            <small>Compared with {range(data.prior)}</small>
          </div>
          <div className="scroll table">
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  {labels.map((s, i) => (
                    <th key={s}>
                      {s} ({i === 3 ? "USD" : "kWh"})
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...data.current].reverse().map((d) => (
                  <tr key={d.date}>
                    <td>{d.date}</td>
                    {totals(d.items).map((v, i) => (
                      <td key={i}>{i === 3 ? (v / 100).toFixed(2) : fmt(v)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <footer>
          Changes compare equal periods. Value assumes $0.18/kWh used on site
          and $0.07/kWh exported.
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
