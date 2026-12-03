// Chart.js theme and small chart builders. Chart.js is loaded as a vendored UMD script
// (/static/vendor/chart.umd.min.js) so the global `Chart` exists before modules run.

export const COLORS = {
  entries: "#FFFFFF",
  exits: "#FF7518",
  occupancy: "#29C76F",
  grid: "#262626",
  text: "#BABABA",
};

let themed = false;
export function theme() {
  if (themed || !window.Chart) return;
  themed = true;
  const C = window.Chart;
  C.defaults.color = COLORS.text;
  C.defaults.font.family = "'Space Grotesk', system-ui, sans-serif";
  C.defaults.font.size = 12;
  C.defaults.borderColor = COLORS.grid;
  C.defaults.maintainAspectRatio = false;
  C.defaults.plugins.legend.display = false;
  C.defaults.plugins.tooltip.backgroundColor = "#222222";
  C.defaults.plugins.tooltip.borderColor = "#3d3d3d";
  C.defaults.plugins.tooltip.borderWidth = 1;
  C.defaults.plugins.tooltip.padding = 10;
  C.defaults.plugins.tooltip.titleFont = { family: "'JetBrains Mono', monospace", size: 12 };
  C.defaults.animation.duration = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 350;
}

const intTicks = { precision: 0, beginAtZero: true };

/** Grouped bars: entries (white) and exits (orange) per label. */
export function crossingsChart(canvas, { stacked = false } = {}) {
  theme();
  return new window.Chart(canvas, {
    type: "bar",
    data: {
      labels: [],
      datasets: [
        { label: "Entries", data: [], backgroundColor: COLORS.entries, borderRadius: 3, maxBarThickness: 22 },
        { label: "Exits", data: [], backgroundColor: COLORS.exits, borderRadius: 3, maxBarThickness: 22 },
      ],
    },
    options: {
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { stacked, grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 8 } },
        y: { stacked, ticks: intTicks, grid: { color: COLORS.grid } },
      },
    },
  });
}

export function setCrossings(chart, labels, entries, exits) {
  chart.data.labels = labels;
  chart.data.datasets[0].data = entries;
  chart.data.datasets[1].data = exits;
  chart.update();
}

export function lineChart(canvas, label, color = COLORS.occupancy) {
  theme();
  return new window.Chart(canvas, {
    type: "line",
    data: { labels: [], datasets: [{ label, data: [], borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 2, tension: 0.25 }] },
    options: {
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 12 } },
        y: { ticks: intTicks, grid: { color: COLORS.grid } },
      },
    },
  });
}
