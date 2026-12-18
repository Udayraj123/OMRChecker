# Right-To-Left (RTL) Custom Fields

## Background

Some OMR sheets used in RTL languages have answer bubbles that read from right to left (e.g. D, C, B, A) instead of the more typical left to right (e.g. A, B, C, D).

## Using Built-in RTL Field Types
OMRChecker includes two built-in RTL field types to be used in your template.

`QTYPE_MCQ4_RTL` - Representing 4 choice questions with reversed bubble values ["D", "C", "B", "A"]

`QTYPE_MCQ5_RTL` - Representing 5 choice questions with reversed bubble values ["E", "D", "C", "B", "A"]

These can be used in your `template.json` via `bubbleFieldType` (this sample exercises `QTYPE_MCQ4_RTL`; `QTYPE_MCQ5_RTL` is the five-choice builtin):

```json
"MCQBlock_RTL": {
  "fieldDetectionType": "BUBBLES_THRESHOLD",
  "bubbleFieldType": "QTYPE_MCQ5_RTL",
  "fieldLabels": ["q1..10"],
  "bubblesGap": 40,
  "labelsGap": 50,
  "origin": [100, 100]
}
```

## Creating Custom RTL Field

Prefer `customBubbleFieldTypes` with a `CUSTOM_*` name (see this sample's `CUSTOM_MCQ7_RTL`).

Reference to Issue #234 for original issue discussion on RTL feature.
