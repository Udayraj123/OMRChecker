import { describe, expect, it } from 'vitest';
import {
  assertSafeRelativePath,
  basename,
  csvEscape,
  decodeBase64ToText,
  resultsCsvFromSheets,
} from './util';

describe('grade util', () => {
  it('basename handles nested paths', () => {
    expect(basename('a/b/c.jpg')).toBe('c.jpg');
    expect(basename('c.jpg')).toBe('c.jpg');
  });

  it('rejects unsafe relative paths', () => {
    expect(() => assertSafeRelativePath('../x', 'sample')).toThrow(/Unsafe/);
    expect(() => assertSafeRelativePath('/abs', 'sample')).toThrow(/Unsafe/);
    expect(() => assertSafeRelativePath('a//b', 'sample')).toThrow(/Unsafe/);
    expect(() =>
      assertSafeRelativePath('1-mobile-camera', 'sample'),
    ).not.toThrow();
  });

  it('escapes CSV fields', () => {
    expect(csvEscape('plain')).toBe('plain');
    expect(csvEscape('a,b')).toBe('"a,b"');
    expect(csvEscape('say "hi"')).toBe('"say ""hi"""');
  });

  it('adds an error column only when needed', () => {
    const ok = resultsCsvFromSheets([
      { file_id: 'a.jpg', score: 1, response: { q1: 'A' } },
    ]);
    expect(ok).toBe('file_id,score,q1\na.jpg,1,A\n');

    const mixed = resultsCsvFromSheets([
      { file_id: 'a.jpg', score: 1, response: { q1: 'A' } },
      { file_id: 'b.jpg', error: 'boom' },
    ]);
    expect(mixed).toContain('file_id,score,error,q1');
    expect(mixed).toContain('b.jpg,,boom,');
  });

  it('decodes base64 text without spreading into a giant array', () => {
    expect(decodeBase64ToText(btoa('hello'))).toBe('hello');
  });
});
