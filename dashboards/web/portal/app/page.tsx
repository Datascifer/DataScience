import { readFile } from "node:fs/promises";
import { group, sum } from "d3";
import { parse, select, fmt, range } from "../../metrics.js";
import { Card } from "../components/card";
export default async function Report({
  searchParams,
}: {
  searchParams: Promise<{ days?: string }>;
}) {
  const requested = Number((await searchParams).days);
  const days = [7, 30, 90].includes(requested) ? requested : 30;
  const rows = parse(await readFile("../solar.csv", "utf8"));
  const { current, items, now } = select(rows, days);
  const peak = Math.max(1, ...current.map((row) => row.v[3]));
  const sites = Array.from(
    group(items, (r) => r.site),
    ([site, records]) => ({
      site,
      energy: sum(records, (r) => r.generation),
      value: sum(records, (r) => r.cents),
    }),
  ).sort((a, b) => b.value - a.value);
  return (
    <main className="mx-auto max-w-5xl px-5 py-12">
      <p className="text-xs font-bold tracking-widest text-teal-700">
        CURRENT / SYNTHETIC SOLAR
      </p>
      <div className="my-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">
            Portfolio report
          </h1>
          <p className="mt-1 text-slate-600">{range(current)}</p>
        </div>
        <nav className="flex gap-2">
          {[7, 30, 90].map((n) => (
            <a
              key={n}
              href={"?days=" + n}
              aria-current={n === days ? "page" : undefined}
              className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-sm font-semibold hover:border-teal-600 aria-[current]:bg-teal-700 aria-[current]:text-white"
            >
              {n} days
            </a>
          ))}
        </nav>
      </div>
      <div className="grid gap-5 md:grid-cols-3">
        <Card className="border-teal-900 bg-teal-900 text-white">
          <h2>Energy value</h2>
          <strong className="text-4xl">{fmt(now[3], 3)}</strong>
          <div className="flex h-32 items-end gap-0.5" aria-hidden>
            {current.map((d) => (
              <div
                key={d.date}
                className="flex-1 rounded-t bg-teal-300"
                style={{ height: (100 * d.v[3]) / peak + "%" }}
              />
            ))}
          </div>
          <p className="text-sm text-teal-100">
            {fmt(now[0])} kWh over {days} days
          </p>
        </Card>
        <Card className="md:col-span-2">
          <h2 className="text-lg font-semibold">Value by site</h2>
          {sites.map((s) => (
            <div key={s.site}>
              <div className="mb-1 flex justify-between gap-1">
                <b>{s.site}</b>
                <span>{fmt(s.value, 3)}</span>
              </div>
              <div className="h-2 rounded bg-slate-100">
                <div
                  className="h-2 rounded bg-teal-600"
                  style={{ width: (100 * s.value) / (now[3] || 1) + "%" }}
                />
              </div>
              <small className="text-slate-600">{fmt(s.energy)} kWh</small>
            </div>
          ))}
        </Card>
      </div>
      <p className="mt-5 text-sm text-slate-600">
        Estimated value assumes 18¢ per kWh used on site and 7¢ per kWh
        exported. USD totals are rounded independently.
      </p>
    </main>
  );
}
