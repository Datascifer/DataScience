import * as Plot from "@observablehq/plot";
import { init, use } from "echarts/core";
import { BarChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
} from "echarts/components";
import { SVGRenderer } from "echarts/renderers";
import raw from "../solar.csv?raw";
import { parse, select, fmt, stamp, range, download } from "./metrics";
import "./style.css";

use([BarChart, GridComponent, TooltipComponent, LegendComponent, SVGRenderer]);
const rows = parse(raw);
const site = document.querySelector("#site"),
  days = document.querySelector("#days");
for (const name of ["All sites", ...new Set(rows.map((r) => r.site))])
  site.add(new Option(name, name));
const bars = init(document.querySelector("#bars"), null, { renderer: "svg" });
const scatter = document.querySelector("#scatter");
function draw() {
  const { current, now, items } = select(rows, +days.value, site.value);
  document.querySelector("#period").textContent = range(current);
  document.querySelector("#summary").textContent =
    fmt(now[0]) + " kWh generated";
  document.querySelector(".export").onclick = () => download(items);
  bars.resize();
  bars.setOption({
    color: ["#07877e", "#8178da"],
    tooltip: { trigger: "axis" },
    legend: { bottom: 0 },
    grid: { left: 58, top: 30, right: 18, bottom: 65 },
    xAxis: {
      type: "category",
      data: current.map((d) => stamp(d.date)),
      axisLabel: { hideOverlap: true },
    },
    yAxis: { type: "value" },
    series: ["On-site use", "Grid export"].map((name, k) => ({
      name,
      type: "bar",
      stack: "generation",
      data: current.map((d) => d.v[k + 1]),
    })),
  });
  scatter.replaceChildren(
    Plot.plot({
      width: scatter.clientWidth,
      height: 340,
      marginLeft: 56,
      marginRight: 20,
      marginBottom: 48,
      x: { label: "On-site use", ticks: 4, grid: true },
      y: { label: "Grid export", grid: true },
      marks: [
        Plot.dot(current, {
          x: (d) => d.v[1],
          y: (d) => d.v[2],
          fill: "#07877e",
          fillOpacity: 0.72,
          r: 5,
          title: (d) =>
            stamp(d.date) +
            " · " +
            fmt(d.v[1]) +
            " used / " +
            fmt(d.v[2]) +
            " exported",
        }),
      ],
    }),
  );
}
site.onchange = days.onchange = draw;
draw();
new ResizeObserver(draw).observe(document.querySelector("main"));
