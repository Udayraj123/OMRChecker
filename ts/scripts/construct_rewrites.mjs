// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Rewrites for Python constructs that python2ts emits without the TypeScript call or keyword.

// `raise X` with no call is emitted as `throw X`; in TypeScript the thrown value is an instance.
export function rewriteBareRaise(text) {
  return text.replace(/^(\s*)throw (\w+)$/gm, "$1throw new $2()");
}

// Module constants named in capitals (Python's FALLBACK_LOOSENESS = 4) are exported, so a caller imports them.
// The transpiler writes `let`; ESLint's prefer-const turns it into `const` later, so both keywords are matched.
export function exportTopLevelConstants(text) {
  return text.replace(/^(const|let) ([A-Z][A-Z0-9_]*) = /gm, "export $1 $2 = ");
}
