/**
 * Layout returned by POST /template/layout (snake_case from the Python pipeline).
 */

export interface ScanBox {
  field_label: string;
  bubble_value?: string;
  name: string;
  x: number;
  y: number;
  origin: [number, number];
  dimensions: [number, number];
}

export interface LayoutField {
  direction?: string;
  field_detection_type: string;
  field_label: string;
  id: string;
  scan_boxes: ScanBox[];
}

export interface LayoutFieldBlock {
  name: string;
  bounding_box_origin?: [number, number];
  bounding_box_dimensions?: [number, number];
  bubble_dimensions?: [number, number];
  empty_value?: string;
  fields: LayoutField[];
}

export interface TemplateLayout {
  template_dimensions: [number, number];
  field_blocks: LayoutFieldBlock[];
}

export interface SchemaError {
  key: string;
  message: string;
}
