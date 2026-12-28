import * as d3 from "d3";
import raw from "../solar.csv?raw";
import { parse, labels, totals, fmt, stamp, range, download } from "./metrics";
import "./style.css";
const source = parse(raw);
const rows = source.slice(-180 * new Set(source.map((r) => r.site)).size);
const site = d3.select("#site"),
  metric = d3.select("#field");
site
  .selectAll("option")
  .data(["All sites", ...new Set(rows.map((r) => r.site))])
  .join("option")
  .text((d) => d);
metric
  .selectAll("option")
  .data(labels)
  .join("option")
  .text((d) => d);
let selected = rows.at(-1).date;
function draw() {
  const i = labels.indexOf(metric.property("value")),
    filter = site.property("value");
  const items = rows.filter((r) => filter === "All sites" || filter === r.site);
  const days = Array.from(
    d3.group(items, (r) => r.date),
    ([date, entries]) => ({ date, entries, v: totals(entries)[i] }),
  );
  const monday = d3.utcMonday.floor(new Date(days[0].date));
  const week = (d) => d3.utcMonday.count(monday, new Date(d.date));
  const weekday = (d) => (new Date(d.date).getUTCDay() + 6) % 7;
  const unit = i === 3 ? "" : " kWh",
    value = (v) => fmt(v, i) + unit;
  const [min, max] = d3.extent(days, (d) => d.v);
  const color = d3
    .scaleSequential(
      d3.interpolateRgbBasis(["#e4f6ee", "#93e0bb", "#12a69a", "#005056"]),
    )
    .domain([min, max]);
  d3.select("#dates").text(range(days));
  d3.select(".export").on("click", () => download(items));
  const svg = d3
    .select("#heat")
    .html("")
    .append("svg")
    .attr("viewBox", "0 0 1140 326")
    .style("min-width", "820px")
    .style("width", "100%");
  svg
    .selectAll("text.day")
    .data(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    .join("text")
    .attr("x", 2)
    .attr("y", (_, j) => 62 + 39 * j)
    .text((d) => d);
  svg
    .selectAll("text.month")
    .data(days.filter((d) => d.date.endsWith("-01")))
    .join("text")
    .attr("x", (d) => 54 + 40 * week(d))
    .attr("y", 26)
    .text((d) => stamp(d.date).split(" ")[0]);
  function inspect(_, d) {
    selected = d.date;
    cells.attr("stroke", (r) => (r === d ? "#122e38" : "none"));
    d3.select("#selected").text(stamp(d.date) + " · " + labels[i]);
    d3.select("#sum").text(value(d.v));
    const bars = d3
      .select("#bars")
      .html("")
      .selectAll("div")
      .data([...d.entries].sort((a, b) => totals([b])[i] - totals([a])[i]))
      .join("div")
      .attr("class", "site")
      .style("margin", "12px 0");
    bars
      .append("span")
      .style("width", "65px")
      .text((r) => r.site);
    bars
      .append("div")
      .style("flex", "1")
      .style("background", "#eff4f5")
      .append("div")
      .style("background", "#07877e")
      .style("height", "13px")
      .style("border-radius", "4px")
      .style("width", (r) => (100 * totals([r])[i]) / (d.v || 1) + "%");
    bars
      .append("b")
      .style("width", "96px")
      .style("text-align", "right")
      .text((r) => value(totals([r])[i]));
  }
  const cells = svg
    .selectAll("rect")
    .data(days)
    .join("rect")
    .attr("x", (d) => 54 + 40 * week(d))
    .attr("y", (d) => 40 + 39 * weekday(d))
    .attr("width", 35)
    .attr("height", 34)
    .attr("rx", 6)
    .attr("fill", (d) => color(d.v))
    .attr("stroke-width", 3)
    .attr("tabindex", 0)
    .attr("role", "button")
    .attr("aria-label", (d) => d.date + " " + value(d.v))
    .style("cursor", "pointer")
    .on("pointerenter focus click", inspect)
    .on("keydown", (e, d) => {
      if (["Enter", " "].includes(e.key)) {
        e.preventDefault();
        inspect(e, d);
      }
    });
  const key = d3.select("#key").html("").text(value(min));
  key
    .append("i")
    .style("width", "125px")
    .style("height", "11px")
    .style(
      "background",
      "linear-gradient(90deg," +
        d3
          .range(6)
          .map((j) => color(min + ((max - min) * j) / 5))
          .join(",") +
        ")",
    );
  key.append("span").text(value(max));
  inspect(
    null,
    days.find((d) => d.date === selected),
  );
}
site.on("change", draw);
metric.on("change", draw);
draw();
