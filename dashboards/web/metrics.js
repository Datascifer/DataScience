import { csvParse, csvFormat, group, sum } from "d3";
const integer = (v) => (/^\d+$/.test(v) ? Number(v) : NaN);
export function parse(raw) {
  const rows = csvParse(raw, (r) => ({
    date: r.date,
    site: r.site,
    generation: integer(r.generation),
    consumed: integer(r.consumed),
    exported: integer(r.exported),
    cents: integer(r.cents),
  }));
  const sites = new Set(rows.map((r) => r.site));
  const days = group(rows, (r) => r.date);
  if (days.size < 180) throw Error("Need at least 180 days");
  let last;
  for (const [day, data] of days) {
    if (
      !/^\d{4}-\d{2}-\d{2}$/.test(day) ||
      new Date(day).toISOString().slice(0, 10) !== day ||
      (last && Date.parse(day) - last !== 86400000) ||
      data.length !== sites.size ||
      new Set(data.map((r) => r.site)).size !== sites.size
    )
      throw Error("Incomplete daily series");
    last = Date.parse(day);
    for (const r of data)
      if (
        !/^[A-Za-z][A-Za-z0-9 _-]*$/.test(r.site) ||
        r.site === "All sites" ||
        ![r.generation, r.consumed, r.exported, r.cents].every(
          (v) => Number.isSafeInteger(v) && v >= 0,
        ) ||
        r.generation !== r.consumed + r.exported ||
        r.cents !== 18 * r.consumed + 7 * r.exported
      )
        throw Error("Invalid energy ledger");
  }
  return rows;
}
export const fields = ["generation", "consumed", "exported", "cents"];
export const labels = [
  "Generation",
  "On-site use",
  "Grid export",
  "Energy value",
];
export function totals(rows) {
  return fields.map((k) => sum(rows, (r) => r[k]));
}
export function select(rows, n, site = "All sites") {
  const filtered = rows.filter((r) => site === "All sites" || r.site === site);
  const days = Array.from(
    group(filtered, (r) => r.date),
    ([date, items]) => ({ date, items, v: totals(items) }),
  );
  if (![7, 30, 90].includes(n) || days.length < 2 * n)
    throw Error("Invalid selection");
  const current = days.slice(-n),
    prior = days.slice(-2 * n, -n),
    items = current.flatMap((d) => d.items);
  return {
    current,
    prior,
    items,
    now: totals(items),
    before: totals(prior.flatMap((d) => d.items)),
  };
}
export const fmt = (v, i = 0) =>
  i === 3
    ? "$" + (v / 100).toLocaleString("en-US", { maximumFractionDigits: 0 })
    : v.toLocaleString("en-US");
export const stamp = (s) =>
  new Date(s).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
export const range = (days) =>
  stamp(days[0].date) +
  " – " +
  stamp(days.at(-1).date) +
  ", " +
  days.at(-1).date.slice(0, 4);
export function download(items) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([csvFormat(items)], { type: "text/csv" }),
  );
  a.download = "current-solar.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
