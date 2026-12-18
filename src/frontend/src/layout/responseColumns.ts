const FIELD_RANGE = /^([^\d.]+)(\d+)\.{2,3}(\d+)$/;
const ALPHANUMERIC_COLLATOR = new Intl.Collator('en', {
  numeric: true,
  sensitivity: 'base',
});

function expandColumn(column: string): string[] {
  const match = FIELD_RANGE.exec(column);
  if (!match) return [column];
  const start = Number.parseInt(match[2], 10);
  const end = Number.parseInt(match[3], 10);
  if (start >= end) return [column];
  return Array.from(
    { length: end - start + 1 },
    (_, index) => `${match[1]}${start + index}`,
  );
}

export function readResponseColumnOrder(
  template: Record<string, unknown> | null,
): string[] {
  if (!template) return [];
  const outputColumns = template.outputColumns;
  if (
    !outputColumns ||
    typeof outputColumns !== 'object' ||
    Array.isArray(outputColumns)
  )
    return [];
  const customOrder = (outputColumns as Record<string, unknown>).customOrder;
  if (!Array.isArray(customOrder)) return [];

  return [
    ...new Set(
      customOrder
        .filter((column): column is string => typeof column === 'string')
        .flatMap(expandColumn),
    ),
  ];
}

export function orderResponseEntries(
  response: Record<string, unknown>,
  preferredOrder: readonly string[] = [],
): Array<[string, unknown]> {
  const remaining = new Map(Object.entries(response));
  const ordered: Array<[string, unknown]> = [];
  for (const label of preferredOrder) {
    if (!remaining.has(label)) continue;
    ordered.push([label, remaining.get(label)]);
    remaining.delete(label);
  }
  return [
    ...ordered,
    ...[...remaining].sort(([left], [right]) =>
      ALPHANUMERIC_COLLATOR.compare(left, right),
    ),
  ];
}
