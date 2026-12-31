// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Draws the mean-intensity debug plot (Python: plot_global_threshold) with Chart.js.
import {
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  Legend,
  LinearScale,
  LineController,
  LineElement,
  PointElement,
  Title,
  Tooltip,
} from "chart.js";

import type { ThresholdChartConfig } from "../src/app/threshold_chart.js";

Chart.register(
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Legend,
  Title,
  Tooltip,
);

// Replaces the chart on the canvas each time a sheet runs, so the page keeps one plot.
let current: Chart | null = null;

export function drawThresholdChart(
  canvas: HTMLCanvasElement,
  config: ThresholdChartConfig,
): void {
  current?.destroy();
  const labels = config.barLabels;
  const flat = (y: number): number[] => labels.map(() => y);
  const [threshold, debugThreshold] = config.lines;
  current = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          type: "bar",
          label: "Mean intensity",
          data: config.bars,
          backgroundColor: "#9ec5fe",
        },
        {
          type: "line",
          label: threshold?.label ?? "Global Threshold",
          data: flat(threshold?.y ?? 0),
          borderColor: "green",
          borderDash: [6, 4],
          pointRadius: 0,
        },
        {
          type: "line",
          label: debugThreshold?.label ?? "THR2 Line",
          data: flat(debugThreshold?.y ?? 0),
          borderColor: "red",
          borderDash: [2, 3],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      animation: false,
      plugins: { title: { display: true, text: config.title } },
      scales: {
        x: { title: { display: true, text: "Position" }, ticks: { display: false } },
        y: {
          title: { display: true, text: "Values" },
          min: config.ylim[0],
          max: config.ylim[1],
        },
      },
    },
  });
}
