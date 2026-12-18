# How OMR checking works

A walk through one scanned sheet, from photo to answers. Each step names the idea it teaches,
the code that does it, and the debug image you can see when you raise
`outputs.show_image_level` (see [Config](About-Config.md)). The levels are cumulative:

| Level | Name | What you see |
|---|---|---|
| 1 | RESULTS | Final answers, plus failure images |
| 2 | ALIGNMENT | Alignment views |
| 3 | MATCHES | Template match results |
| 4 | STEPS | Each preprocessing step, and the marker search |
| 5 | INTERMEDIATES | Extra intermediate views |
| 6 | ALL | Everything |

## 1. Find the page (CropPage)

**Idea:** a photo is mostly background. Find the one bright rectangle, the paper.

- Threshold to a grey ceiling (`THRESH_TRUNC` at 210, then 200), so the paper's white is flattened.
- Normalize contrast, then close small holes (morphological close, 15×15 by default in the sample).
- Canny edge detection (thresholds 185 and 55) finds the paper's outline.
- Find contours, take the five largest by area, and keep the first one above `MIN_PAGE_AREA` (8000 pixels).
- Simplify each contour with `approxPolyDP` (tolerance 2.5% of the perimeter). A rectangle has four
  corners and near-right angles.

**Insight:** the largest sensible rectangle is a good enough definition of "paper", because nothing else
in the frame is that big and that square.

**Debug images:** "Truncate Threshold" (levels 1, 4, 5, 6), "Morph Page" (3 to 6), "Canny Edges"
(5 to 6), "Bounding Contour" (1 to 6).

## 2. Straighten it (warp)

**Idea:** a phone photo is a perspective view. A perspective transform maps the four corners to a
flat rectangle, like looking down from above.

- `getPerspectiveTransform` builds a 3×3 matrix from four source corners and four destination corners.
- `warpPerspective` resamples every pixel through that matrix.

**Insight:** the transform only needs four correspondences. Everything else in the sheet follows from them.

## 3. Find the markers (CropOnMarkers)

**Idea:** a page can be off by a few pixels, or a few percent in scale. Markers printed on the sheet
give a second, finer alignment.

- For each corner, search the expected patch of the image for the reference marker.
- Try the marker at several sizes, from 80% to 120% of its nominal size (five steps).
- Score each size with `matchTemplate` (`TM_CCOEFF_NORMED`): 1.0 is a perfect match, and 0.3 is the
  minimum accepted (`min_matching_threshold`).
- Keep the best score; its position is the marker's corner.

**Insight:** normalized correlation is insensitive to brightness changes, so a dim photo still matches.
Searching over scales handles a sheet printed or photographed at a slightly different size.

**Debug images:** the match map for each marker, shown at level 4.

## 4. Measure every bubble

**Idea:** a filled bubble is darker than an empty one. The average grey inside the bubble's box is
the whole signal.

- Each bubble's position comes from the template (`x`, `y`, `bubbleDimensions`).
- `cv2.mean` over that rectangle gives one number per bubble. Lower means darker, more likely marked.

**Insight:** the scan is not measured against a fixed black level. Each sheet gives its own spread of
values, and the next step learns the cut-off from that spread.

## 5. Decide: where is the line between marked and empty?

**Idea:** you do not know the threshold in advance, because lighting changes. Learn it from the data.

- **File-level fallback (global):** all bubble means on the sheet are pooled, and a global threshold is
  computed from them. It is the fallback when a single field is ambiguous (for example when all its
  bubbles are blank).
- **Field-level (local):** within one field, sort the means. The largest gap between neighbours is the
  natural boundary. Its midpoint is the local threshold.
- A bubble is *attempted* when `local_threshold > mean`.

**Insight:** this is a one-dimensional clustering problem. Sorting the values turns it into finding the
widest gap. The arithmetic lives in `src/algorithm/template/detection/bubbles_threshold/thresholds.py`, and the
TypeScript port replays it exactly.

**Debug images:** the sorted means with the threshold line (the global threshold plot).

## 6. Read the field

- No attempted bubble: the answer is the field's empty value (usually blank).
- One attempted bubble: that bubble's value.
- More than one: the field is multi-marked. It is recorded in the multi-marked file for review.

A field with several sub-fields (for example `q5_1` and `q5_2`) is written as their answers joined in
template order. Roll numbers are assembled the same way.

## 7. Write the results

One CSV row per sheet, one column per question, plus the score. Images can be saved (`save_image_level`) so every
answer can be checked against the image it came from.

## Ideas for live feedback images

These are not built yet. They reuse what the pipeline already computes.

1. **Gap plot per field:** the sorted bubble means as a bar chart, with the largest gap highlighted and the
   threshold drawn through it. It explains a decision at a glance.
2. **Marker score versus scale:** a curve for each corner, peaking at the chosen scale. It shows how
   sure the alignment is.
3. **Warp overlay:** the source corners on the original photo beside the flat result, so the straightening
   is visible.
4. **Confidence heat map:** for each bubble, how far its mean is from its threshold, coloured from red
   (close call) to green (clear). Close calls are what a human should check.
5. **Stage timing bar:** how long each preprocessor took on this sheet. The run does not record this per
   sheet yet, so it needs a small timing hook first.
