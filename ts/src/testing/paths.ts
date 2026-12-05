// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// Source (src/testing) and compiled (dist/testing) both sit two levels under ts/.
const here = dirname(fileURLToPath(import.meta.url));
export const tsRoot = resolve(here, "../..");
export const repoRoot = resolve(tsRoot, "..");
