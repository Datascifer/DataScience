import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parse, select } from "../metrics.js";
const raw = readFileSync(new URL("../../solar.csv", import.meta.url), "utf8");
const rows = parse(raw);
test("Periods are adjacent, equal and disjoint", () => {
  for (const n of [7, 30, 90]) {
    const d = select(rows, n);
    assert.equal(d.items.length, n * 4);
    assert.equal(d.prior.length, n);
    assert.equal(
      Date.parse(d.current[0].date) - Date.parse(d.prior.at(-1).date),
      86400000,
    );
    assert.equal(d.now[0], d.now[1] + d.now[2]);
  }
});
test("Harbor and portfolio agree with Streamlit", () => {
  assert.deepEqual(
    select(rows, 7, "Harbor").now.slice(0, 3),
    [15021, 9482, 5539],
  );
  assert.deepEqual(select(rows, 30).now.slice(0, 3), [171339, 102873, 68466]);
});
test("Reject missing, duplicate and unbalanced rows", () => {
  const lines = raw.trim().split("\n");
  assert.throws(() => parse(lines.slice(0, -1).join("\n")));
  assert.throws(() => parse([...lines, lines.at(-1)].join("\n")));
  assert.throws(() => parse(raw.replace(/Harbor,\d+,/, "Harbor,0,")));
  assert.throws(() => parse(raw.replace(/Harbor,\d+,/, "Harbor,,")));
});
