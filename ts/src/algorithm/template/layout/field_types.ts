// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Hand-written types for the layout classes the port does not generate yet. Generated modules import
// these names through `declaredTypes` in ts/port_modules.json. Listed under Hand-written exceptions.

export interface ScanBox {
  get_shifted_position(shifts?: [number, number] | null): [number, number];
}

export interface BubblesScanBox extends ScanBox {
  bubble_dimensions: [number, number];
}

export interface Field {
  scan_boxes: ScanBox[];
}

export interface BubbleField extends Field {
  bubble_dimensions: [number, number];
  scan_boxes: BubblesScanBox[];
}
