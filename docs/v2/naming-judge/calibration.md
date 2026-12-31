# Calibration examples

Write `good` or `bad` after each `label:`. Judge the name from the snippet, as a reader would.
Do not open `calibration_key.csv` first: it shows which names were deliberately worsened.

## c01 function `_emit_located`

`_emit_located` in `src/core/process_sheet.py`

```python
def _emit_located(trace: EventTrace | None, *, bay: str, junction: str) -> None:
    """Coarse plant bay for factory3d (decision 24); ``attrs.bay`` is a topology id."""
    if trace is None:
        return
    trace.mark_point(KIND_FILE_LOCATED, attrs={"bay": bay, "junction": junction})
```

label:

## c02 class `OracleBlockShiftEstimator`

`OracleBlockShiftEstimator` in `src/algorithm/template/alignment/block_shift_estimator.py`

```python
class OracleBlockShiftEstimator:
    """Training / tests: apply a known shift without looking at the crops."""

    def __init__(self, shift_xy: tuple[int, int]) -> None:
        self.shift_xy = shift_xy

    def estimate_block_shift(self, request: BlockShiftEstimateRequest) -> np.ndarray:
        write_shift_to_scan_boxes(request.field_block, self.shift_xy)
        return np.asarray(self.shift_xy, dtype=np.int32)
```

label:

## c03 function `update_file_level_aggregates_on_processed_field_detection`

`TemplateDetectionPass.update_file_level_aggregates_on_processed_field_detection` in `src/algorithm/template/detection/base/detection_pass.py`

```python
    def update_file_level_aggregates_on_processed_field_detection(
        self, field, _field_detection, field_level_aggregates
    ) -> None:
        super().update_file_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )
        # detection confidence metrics?

    def update_directory_level_aggregates_on_processed_field_detection(
```

label:

## c04 function `is_omr_image_name`

`is_omr_image_name` in `src/utils/folder_plan.py`

```python
def is_omr_image_name(file_name: str) -> bool:
    lowered = file_name.lower()
    # python2ts cannot translate any() over a generator, so the loop stays explicit.
    for suffix in OMR_IMAGE_SUFFIXES:  # noqa: SIM110
        if lowered.endswith(suffix):
            return True
    return False
```

label:

## c05 attribute `selector`

`MarkerZone.selector` in `src/processors/marker_crop.py`

```python
    marker: MatLike
    selector: str


@dataclass(frozen=True)
class MarkerSearch:
    rescale_low: float
    rescale_high: float
    steps: int
    min_score: float
```

label:

## c06 parameter `y`

`MathUtils.get_rectangle_points.y` in `src/utils/math.py`

```python
    @staticmethod
    def get_rectangle_points(x, y, w, h):
        return rectangle_points.get_rectangle_points(x, y, w, h)

    @staticmethod
    def select_edge_from_rectangle(rectangle, edge_type):
        return rectangle_points.select_edge_from_rectangle(rectangle, edge_type)

    MAX_COSINE = MAX_CORNER_COSINE
```

label:

## c07 constant `_ANSWER_PHASES`

`_ANSWER_PHASES` in `src/algorithm/template/detection/schedule/aggregates_bag.py`

```python
_ANSWER_PHASES = ["interpret", "produce"]


@dataclass(frozen=True)
class FieldContribution:
    field_id: str
    field_label: str
    kind: str
    phase: str
```

label:

## c08 function `parse_result_to_standard_form`

`PyZBar.parse_result_to_standard_form` in `src/algorithm/template/detection/barcode/lib/pyzbar.py`

```python
    @staticmethod
    def parse_result_to_standard_form(result) -> TextCandidate:
        rect = result.rect
        bounding_box = MathUtils.get_rectangle_points(
            rect.left, rect.top, rect.width, rect.height
        )
        detected_text = result.data.decode("utf-8", errors="replace")
        score = float(result.quality)
        rotated_rectangle = [[point.x, point.y] for point in result.polygon]
```

label:

## c09 class `PyZBar`

`PyZBar` in `src/algorithm/template/detection/barcode/lib/pyzbar.py`

```python
class PyZBar(TextBarcode):
    decode_barcode: Callable[[Any], list[Any]] | None = None

    @staticmethod
    def initialize() -> Callable[[Any], list[Any]]:
        from pyzbar.pyzbar import decode as decode_barcode  # noqa: PLC0415

        PyZBar.decode_barcode = decode_barcode
        return decode_barcode
```

label:

## c10 class `MorphData`

`MorphData` in `src/processors/internal/line_morphology.py`

```python
@dataclass(frozen=True)
class MorphData:
    darker_image: MatLike
    normalised: MatLike
    white_thresholded: MatLike
    white_normalised: MatLike
    line_morphed: MatLike


def morph_line_zone(
```

label:

## c11 parameter `mw`

`quadrant_zone.mw` in `src/processors/marker_crop.py`

```python
def quadrant_zone(
    quadrant: str, height: int, width: int, mw: int, marker_height: int
) -> ZoneBox:
    bounds = compute_quadrant_bounds(quadrant, height, width)
    origin = compute_quadrant_origin(bounds, mw, marker_height)
    margins = compute_quadrant_margins(bounds, mw, marker_height)
    return ZoneBox(
        origin,
        mw,
```

label:

## c12 function `sheet_score`

`sheet_score` in `src/algorithm/evaluation/sheet_scoring.py`

```python
def sheet_score(  # noqa: PLR0913
    questions: list[str],
    answers: list[list[str]],
    weights: list[list[float]],
    marked: list[str],
    empty_value: str,
    section_questions: list[list[str]],
    section_marks: list[list[float]],
) -> float:
```

label:

## c13 function `insert_file_level_aggregates`

`FilePassAggregates.insert_file_level_aggregates` in `src/algorithm/template/detection/base/common_pass.py`

```python
    def insert_file_level_aggregates(self, next_file_level_aggregates) -> None:
        self.file_level_aggregates = {
            **self.file_level_aggregates,
            **next_file_level_aggregates,
        }

    def update_aggregates_on_processed_file(self, file_path) -> None:
        # Nested access
        self.directory_level_aggregates["file_wise_aggregates"][file_path] = (
```

label:

## c14 function `initialize_directory_level_aggregates`

`FilePassAggregates.initialize_directory_level_aggregates` in `src/algorithm/template/detection/base/common_pass.py`

```python
    def initialize_directory_level_aggregates(self, initial_directory_path) -> None:
        self.directory_level_aggregates = {
            "initial_directory_path": initial_directory_path,
            "file_wise_aggregates": {},
            "files_count": StatsByLabel("processed"),
        }

    def get_directory_level_aggregates(self):
        return self.directory_level_aggregates
```

label:

## c15 attribute `limit`

`PageSheetRules.limit` in `src/processors/page_sheet.py`

```python
    # Approved v2 floor, lower than v1's 80000; see AGENTS.md Last verification.
    limit: float = 8000
    candidate_count: int = 5


@dataclass(frozen=True)
class PageCandidate:
    area: float
    # None unless the contour approximates to four corners. Kept on one line with
    # fmt: skip because python2ts cannot parse a wrapped union annotation.
```

label:

## c16 function `resolve_ocr_read_options`

`resolve_ocr_read_options` in `src/algorithm/template/detection/ocr/lib/easyocr.py`

```python
def resolve_ocr_read_options(tuning_config, field_block) -> dict[str, Any]:
    """Merge ``config.ocr`` with optional per-field-block overrides."""
    config = getattr(tuning_config, "ocr", None)
    overrides = getattr(field_block, "ocr", None) or {}
    options: dict[str, Any] = {}
    for json_key, option_name, cast, default in _OCR_OPTION_SPECS:
        if json_key in overrides:
            value = overrides[json_key]
        elif config is not None:
```

label:

## c17 class `HistoryHolder`

`HistoryHolder` in `src/ml/block_shift_model.py`

```python
@dataclass
class HistoryHolder:
    losses: list[float] = field(default_factory=list)
    smoothed_losses: list[float] = field(default_factory=list)
    eval_steps: list[int] = field(default_factory=list)
    eval_losses: list[float] = field(default_factory=list)


def build_block_shift_model(in_channels: int = 2) -> torch.nn.Module:
    """Three-stride CNN; capacity matters more than photometry on this task."""
```

label:

## c18 attribute `nearest`

`ContourSplit.nearest` in `src/utils/image_ops.py`

```python
    left: list[LayoutPoint]
    nearest: list[NearestEdge]


@dataclass(frozen=True)
class PadBorder:
    top: int
    bottom: int
    left: int
    right: int
```

label:

## c19 parameter `shape2`

`CropOnCustomMarkers.get_quadrant_zone_description.shape2` in `src/processors/internal/CropOnCustomMarkers.py`

```python
    def get_quadrant_zone_description(self, patch_type, image_shape, shape2):
        h, w = image_shape
        marker_h, marker_w = shape2
        zone = quadrant_zone(patch_type, h, w, marker_w, marker_h)
        return {
            "origin": [zone.origin.x, zone.origin.y],
            "dimensions": [marker_w, marker_h],
            "margins": {
                "top": zone.margins.top,
```

label:

## c20 class `FieldTypeInterpretationPass`

`FieldTypeInterpretationPass` in `src/algorithm/template/detection/base/interpretation_pass.py`

```python
class FieldTypeInterpretationPass(FilePassAggregates):
    """Implements interpretation pass for field types, managing the interpretation-related aggregates."""

    def __init__(self, tuning_config, field_detection_type) -> None:
        self.field_detection_type = field_detection_type
        self.field_type_metrics = FieldTypeMetrics()
        super().__init__(tuning_config)

    @abstractmethod
```

label:

## c21 attribute `values`

`FieldMeans.values` in `src/algorithm/template/detection/bubbles_threshold/sheet_decisions.py`

```python
    label: str
    values: list[str]
    means: list[float]


@dataclass(frozen=True)
class FieldDecision:
    label: str
    means: list[float]
    attempted: list[bool]
```

label:

## c22 function `make_default`

`make_default` in `src/utils/display_host.py`

```python
def make_default() -> ScreenHost:
    kind = get_runtime_capabilities().kind.value
    if kind == "pyodide":
        return BrowserViewportScreenHost()
    if get_runtime_capabilities().supports_gui_windows:
        return ScreeninfoScreenHost()
    return FixedScreenHost()
```

label:

## c23 class `OCRMetrics`

`OCRMetrics` in `src/algorithm/template/detection/ocr/metrics.py`

```python
class OCRMetrics(FieldTypeMetrics):
    pass
```

label:

## c24 parameter `match`

`DeclarativeBayActivityStrategy._signals_for_event.match` in `src/visualizers/bay_activity/declarative.py`

```python
    def _signals_for_event(
        self,
        event: dict[str, object],
        match: SignalMatch | None,
        *,
        using_final_plot: bool,
    ) -> list[ActivitySignal]:
        kind = _kind(event)
        attrs = _attrs(event)
```

label:

## c25 parameter `arg1`

`bay_for_kind.arg1` in `src/core/run_log/plant_bays.py`

```python
def bay_for_kind(arg1: str) -> str | None:
    """Return the coarse plant bay for ``arg1``, or ``None`` if it should not move."""
    bay: str | None
    if arg1 in _NO_MOVE_KINDS:
        bay = None
    elif arg1.startswith("omr.file.preprocessor."):
        suffix = arg1.removeprefix("omr.file.preprocessor.").split(".", 1)[0]
        bay = f"pp.{suffix}"
    elif arg1 == KIND_FILE_TEMPLATE_ALIGNMENT or arg1.startswith("omr.file.detection"):
```

label:

## c26 attribute `scan_zone_presets_for_layout`

`CropOnPatchesCommon.scan_zone_presets_for_layout` in `src/processors/internal/CropOnPatchesCommon.py`

```python
    default_points_selector_map: ClassVar = {}
    scan_zone_presets_for_layout: ClassVar = {}

    def find_and_select_points_from_line(
        self, _image, _zone_preset, _zone_description, _file_path
    ) -> tuple[Any, Any, Any]:
        raise NotImplementedError

    def find_dot_corners_from_options(
        self, _image, _zone_description, _file_path
```

label:

## c27 constant `CONFIG_FILENAME`

`CONFIG_FILENAME` in `src/utils/constants.py`

```python
EVALUATION_FILENAME = "evaluation.json"
CONFIG_FILENAME = "config.json"

SUPPORTED_PROCESSOR_NAMES = [
    "AutoRotate",
    "Contrast",
    "CropOnMarkers",
    "CropPage",
    "FeatureBasedAlignment",
    "GaussianBlur",
```

label:

## c28 function `do_update`

`RunMetrics.do_update` in `src/core/metrics/registry.py`

```python
    def do_update(self, destination: str, seconds: float) -> None:
        with self._lock:
            self._in_flight = max(self._in_flight - 1, 0)
            self._processed[destination] = self._processed.get(destination, 0) + 1
            self._bucket_counts[bisect_left(DURATION_BUCKETS, seconds)] += 1
            self._duration_sum += seconds
            self._duration_count += 1

    def get_snapshot(self) -> dict[str, object]:
```

label:

## c29 function `draw_text`

`DrawingUtils.draw_text` in `src/utils/drawing.py`

```python
    @staticmethod
    def draw_text(  # noqa: PLR0913
        image,
        text_value,
        position: Sequence[float] | Callable[[int, int], Sequence[float]],
        text_size=TEXT_SIZE,
        thickness=2,
        centered=False,
        color=CLR_BLACK,
        # available LineTypes: FILLED, LINE_4, LINE_8, LINE_AA
```

label:

## c30 function `update_field_level_aggregates_on_processed_field_interpretation`

`TemplateInterpretationPass.update_field_level_aggregates_on_processed_field_interpretation` in `src/algorithm/template/detection/base/interpretation_pass.py`

```python
    def update_field_level_aggregates_on_processed_field_interpretation(
        self,
        _current_omr_response,
        field: Field,
        _field_interpretation: FieldInterpretation,
        field_type_runner_field_level_aggregates,
    ) -> None:
        read_response_flags = self.file_level_aggregates["read_response_flags"]
```

label:

## c31 attribute `avg_val`

`NumberAggregate.avg_val` in `src/utils/stats.py`

```python
        self.running_sum = 0
        self.avg_val = 0

    def push(self, number_like, label) -> None:
        self.collection.append([number_like, label])
        self.running_sum += number_like
        self.avg_val = self.running_sum / len(self.collection)

    def merge(self, other_aggregate) -> None:
        self.collection += other_aggregate.collection
```

label:

## c32 parameter `errors`

`SchemaValidationError.__init__.errors` in `src/utils/validations.py`

```python
    def __init__(self, message: str, errors: list[tuple[str, str]]) -> None:
        super().__init__(message)
        self.errors = errors


def raise_schema_validation_error(
    message: str, rows: list[tuple[str, str]]
) -> NoReturn:
    errors = [(str(key), error_message) for key, error_message in rows]
```

label:

## c33 class `TextFieldInterpretationDrawing`

`TextFieldInterpretationDrawing` in `src/algorithm/template/detection/text_field/interpretation_drawing.py`

```python
class TextFieldInterpretationDrawing(FieldInterpretationDrawing):
    @override
    def draw_field_interpretation(
        self, marked_image, image_type, evaluation_meta, evaluation_config_for_response
    ) -> None:
        field_label = self.field.field_label
        field_interpretation = self.field_interpretation
        if len(field_interpretation.interpretations) == 0:
            return
```

label:

## c34 class `BarcodeDetectionPass`

`BarcodeDetectionPass` in `src/algorithm/template/detection/barcode/detection_pass.py`

```python
class BarcodeDetectionPass(TextDetectionPass):
    field_detection_class = BarcodeFieldDetection
```

label:

## c35 function `get_value`

`get_value` in `src/processors/marker_crop.py`

```python
def get_value(default_selector: str, zone_preset: str) -> str:
    """The corner of each marker's box that is used as a control point."""
    if default_selector == "CENTERS":
        return "SELECT_CENTER"
    if default_selector == "INNER_WIDTHS":
        return inner_widths_selector(zone_preset)
    if default_selector == "INNER_HEIGHTS":
        return inner_heights_selector(zone_preset)
    if default_selector == "INNER_CORNERS":
```

label:

## c36 function `handle_values`

`handle_values` in `src/algorithm/template/detection/bubbles_threshold/bubble_decisions.py`

```python
def handle_values(
    bubble_values: Sequence[str], attempted: Sequence[bool], empty_value: str
) -> str:
    marked = marked_bubble_values(bubble_values, attempted)
    if len(marked) == 0:
        return empty_value
    return "".join(marked)
```

label:

## c37 constant `FIELDS_ALIASES`

`FIELDS_ALIASES` in `src/core/run_log/plant_bays.py`

```python
FIELDS_BAY: Final = COLLECTOR_BAY
FIELDS_ALIASES: Final = COLLECTOR_ALIASES
ANSWERS_BAY: Final = COLLECTOR_BAY
ANSWERS_ALIASES: Final = COLLECTOR_ALIASES

KIND_TRACK_IDS: Final[tuple[str, ...]] = (
    TRACK_BUBBLES,
    TRACK_OCR,
    TRACK_BARCODE,
)
```

label:

## c38 class `CheckFailure`

`CheckFailure` in `src/utils/validations.py`

```python
class CheckFailure(InputConfigurationError):
    """A template, config or evaluation JSON does not match its schema."""

    def __init__(self, message: str, errors: list[tuple[str, str]]) -> None:
        super().__init__(message)
        self.errors = errors


def raise_schema_validation_error(
```

label:

## c39 attribute `required_modules`

`FieldTypeRunEstimate.required_modules` in `src/algorithm/template/detection/base/estimate.py`

```python
    required_modules: ClassVar[tuple[str, ...]] = ()
    # Boolean flag names on RuntimeCapabilities (e.g. "supports_barcode").
    required_runtime_flags: ClassVar[tuple[str, ...]] = ()

    def find_missing_modules(self) -> list[str]:
        missing_modules = []
        for module_name in self.required_modules:
            try:
                importlib.import_module(module_name)
```

label:

## c40 attribute `gap2`

`FieldBlock.gap2` in `src/algorithm/template/layout/field_block/base.py`

```python
        self.field_detection_type = field_detection_type
        self.gap2 = gap2
        offset_x, offset_y = field_blocks_offset
        self.origin = [origin[0] + offset_x, origin[1] + offset_y]

        self.parsed_field_labels = parse_fields(
            f"Field Block Labels: {self.name}", field_labels
        )
        method_name = setup_method_name(field_detection_type)
        if not method_name:
```

label:

## c41 attribute `white_normalised`

`LineMorphSteps.white_normalised` in `src/processors/internal/line_morphology.py`

```python
    white_thresholded: MatLike
    white_normalised: MatLike
    line_morphed: MatLike


def morph_line_zone(
    zone: MatLike,
    gamma_low: float,
    line_threshold: int,
    line_kernel: MatLike,
```

label:

## c42 parameter `draw_question_verdicts`

`parse_verdict_colors.draw_question_verdicts` in `src/algorithm/evaluation/verdict_style.py`

```python
def parse_verdict_colors(draw_question_verdicts) -> tuple[dict, dict, dict]:
    """Returns BGR (verdict_colors, verdict_symbol_colors, draw_answer_groups)."""
    verdict_colors, verdict_symbol_colors, draw_answer_groups = map(
        draw_question_verdicts.get,
        ["verdict_colors", "verdict_symbol_colors", "draw_answer_groups"],
    )
    parsed_verdict_colors = {
        "correct": MathUtils.convert_to_bgr(verdict_colors["correct"]),
        # Note: neutral value will default to incorrect value
```

label:

## c43 constant `NUMBER_LIST`

`NUMBER_LIST` in `src/core/metrics/registry.py`

```python
# Upper bounds in seconds. The labels are literal strings so both languages print them alike.
NUMBER_LIST: Final[tuple[float, ...]] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
BUCKET_LABELS: Final[tuple[str, ...]] = (
    "0.05",
    "0.1",
    "0.25",
    "0.5",
    "1",
    "2.5",
    "5",
```

label:

## c44 function `push`

`NumberAggregate.push` in `src/utils/stats.py`

```python
    def push(self, number_like, label) -> None:
        self.collection.append([number_like, label])
        self.running_sum += number_like
        self.running_average = self.running_sum / len(self.collection)

    def merge(self, other_aggregate) -> None:
        self.collection += other_aggregate.collection
        self.running_sum += other_aggregate.running_sum
        self.running_average = self.running_sum / len(self.collection)
```

label:

## c45 function `_detect_rendezvous_for_batch`

`_detect_rendezvous_for_batch` in `src/core/directory_runner.py`

```python
def _detect_rendezvous_for_batch(
    tuning_config: DotMap,
    worker_count: int,
    sheet_count: int,
) -> DetectRendezvous | None:
    if worker_count <= 1 or sheet_count <= 1:
        return None
    enabled = bool(tuning_config.processing.get("rendezvous_at_detect", False))
    if not enabled:
```

label:

## c46 attribute `field_interpretation`

`FieldInterpretationDrawing.field_interpretation` in `src/algorithm/template/detection/base/interpretation_drawing.py`

```python
    ) -> None:
        self.field_interpretation = field_interpretation
        self.tuning_config = field_interpretation.tuning_config
        self.field = field_interpretation.field

    @abstractmethod
    def draw_field_interpretation(
        self, marked_image, image_type, evaluation_meta, evaluation_config_for_response
    ) -> Never:
        raise NotImplementedError
```

label:

## c47 parameter `aggs2`

`BubblesFieldInterpretation.__init__.aggs2` in `src/algorithm/template/detection/bubbles_threshold/objects.py`

```python
class BubblesFieldInterpretation(FieldInterpretation):
    def __init__(
        self,
        tuning_config,
        field,
        file_level_detection_aggregates,
        aggs2,
    ) -> None:
        self.bubble_interpretations: list[BubbleInterpretation] = []
        super().__init__(
```

label:

## c48 constant `_MAX_MEAN`

`_MAX_MEAN` in `src/algorithm/template/detection/bubbles_threshold/confidence_score.py`

```python
FILL_GRAYNESS_REACH_MARGINS = 3.0
_MAX_MEAN = 255.0


@dataclass(frozen=True)
class BubbleConfusion:
    """Where a bubble mean sits relative to the threshold actually used to decide it."""

    mark_state: str  # "marked" (darker than threshold) | "unmarked"
    threshold_clarity: float  # 0-1: distance to threshold over the margin, capped at 1
```

label:

## c49 parameter `image_type`

`TemplateDrawingUtils.draw_all_fields.image_type` in `src/algorithm/template/layout/template_drawing.py`

```python
    @staticmethod
    def draw_all_fields(  # noqa: PLR0913
        marked_image,
        image_type,
        template,
        field_id_to_interpretation,
        evaluation_meta,
        evaluation_config_for_response,
    ):
        for field in template.all_fields:
```

label:

## c50 constant `EDGE_TYPES_IN_ORDER`

`EDGE_TYPES_IN_ORDER` in `src/processors/constants.py`

```python
EDGE_TYPES_IN_ORDER = [EdgeType.TOP, EdgeType.RIGHT, EdgeType.BOTTOM, EdgeType.LEFT]


ZonePreset = DotMap(
    {
        "topLeftDot": "topLeftDot",
        "topRightDot": "topRightDot",
        "bottomRightDot": "bottomRightDot",
        "bottomLeftDot": "bottomLeftDot",
```

label:

## c51 parameter `upscale`

`EasyOCR.prepare_ocr_image.upscale` in `src/algorithm/template/detection/ocr/lib/easyocr.py`

```python
    @staticmethod
    def prepare_ocr_image(image, *, use_otsu: bool = False, upscale: float = 1.0):
        """Upscale, then optionally Otsu-binarize. Returns (prepared image, scale)."""
        scale = float(upscale) if upscale is not None and float(upscale) > 1 else 1.0
        prepared = (
            image
            if scale == 1.0
            else cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
```

label:

## c52 parameter `margins`

`zone_from_field_block_geometry.margins` in `src/algorithm/template/alignment/alignment_zone.py`

```python
def zone_from_field_block_geometry(
    bounding_box_origin: tuple[float, float] | list[float],
    bounding_box_dimensions: tuple[float, float] | list[float],
    margins: Mapping[str, float],
) -> AlignmentZone:
    """Margins around the block bbox — same formula as apply_template_alignment."""
    origin_x, origin_y = bounding_box_origin
    width, height = bounding_box_dimensions
    return AlignmentZone(
```

label:
