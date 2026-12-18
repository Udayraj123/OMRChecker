import { describe, expect, it } from 'vitest';
import {
  orderResponseEntries,
  readResponseColumnOrder,
} from './responseColumns';

describe('response column ordering', () => {
  it('expands and respects template outputColumns.customOrder', () => {
    const template = {
      outputColumns: {
        sortType: 'CUSTOM',
        customOrder: ['Roll', 'q3..4', 'q1'],
      },
    };

    expect(readResponseColumnOrder(template)).toEqual([
      'Roll',
      'q3',
      'q4',
      'q1',
    ]);
  });

  it('puts configured columns first and preserves unknown fields', () => {
    const entries = orderResponseEntries(
      { q10: 'A', q2: 'B', Roll: '7', Extra: 'x' },
      ['Roll', 'q10', 'q2'],
    );

    expect(entries.map(([label]) => label)).toEqual([
      'Roll',
      'q10',
      'q2',
      'Extra',
    ]);
  });

  it('sorts response labels alphanumerically without a custom order', () => {
    const entries = orderResponseEntries({
      q10: 'A',
      q2: 'B',
      q1: 'C',
    });

    expect(entries.map(([label]) => label)).toEqual(['q1', 'q2', 'q10']);
  });
});
