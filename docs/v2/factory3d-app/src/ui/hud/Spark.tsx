import type { SparkModel } from "../sparkModel.ts";

export function SparkBars({ spark }: { spark: SparkModel | null }) {
  return spark?.bars.map((bar, index) => (
    <span key={index} style={{ height: `${bar.height}%` }} title={bar.title} />
  ));
}

export function SparkLabels({ spark }: { spark: SparkModel | null }) {
  return spark?.labels.map((label, index) => <span key={index}>{label}</span>);
}
