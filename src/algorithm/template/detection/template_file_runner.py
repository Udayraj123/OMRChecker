# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, ClassVar, override

from src.algorithm.template.detection.barcode.estimate import BarcodeRunEstimate
from src.algorithm.template.detection.barcode.file_runner import BarcodeFileRunner
from src.algorithm.template.detection.barcode.metrics import BarcodeMetrics
from src.algorithm.template.detection.base.detection_pass import TemplateDetectionPass
from src.algorithm.template.detection.base.file_runner import (
    FieldTypeFileLevelRunner,
    FileLevelRunner,
)
from src.algorithm.template.detection.base.interpretation_pass import (
    TemplateInterpretationPass,
)
from src.algorithm.template.detection.base.metrics import (
    FieldTypeMetrics,
    merge_image_metrics_sections,
)
from src.algorithm.template.detection.bubbles_threshold.estimate import (
    BubblesThresholdRunEstimate,
)
from src.algorithm.template.detection.bubbles_threshold.file_runner import (
    BubblesThresholdFileRunner,
)
from src.algorithm.template.detection.bubbles_threshold.metrics import (
    BubblesThresholdMetrics,
)
from src.algorithm.template.detection.ocr.estimate import OCRRunEstimate
from src.algorithm.template.detection.ocr.file_runner import OCRFileRunner
from src.algorithm.template.detection.ocr.metrics import OCRMetrics
from src.algorithm.template.detection.schedule.pass_plan import (
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_PRODUCE,
    PHASE_REDUCE,
    file_wave_schedule,
    pass_plan_for,
)
from src.algorithm.template.detection.signals import (
    detection_signal_attrs,
    interpretation_signal_attrs,
    reduce_signal_attrs,
)
from src.algorithm.template.layout.field.bubble_field import BubbleField
from src.algorithm.template.layout.field.text_field import TextField
from src.core.run_log.kinds import (
    KIND_FILE_DETECTION,
    KIND_FILE_INTERPRETATION,
    KIND_FILE_LOCATED,
    KIND_FILE_THRESHOLD_CALCULATION,
    detection_kind,
    interpretation_kind,
)
from src.core.run_log.plant_bays import track_for_kind
from src.core.run_log.trace import EventTrace
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER, FieldDetectionType
from src.utils.file import PathUtils

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate
    from src.algorithm.template.layout.field.base import Field


@dataclass(frozen=True)
class FieldReaderSpec:
    """Everything the pipeline needs to run one field detection type."""

    field_class: type[Field]
    file_runner: Callable[[Any], FieldTypeFileLevelRunner]
    run_estimate: type[FieldTypeRunEstimate]
    metrics: type[FieldTypeMetrics]


class TemplateFileRunner(
    FileLevelRunner[TemplateDetectionPass, TemplateInterpretationPass]
):
    """Template File Runner.

    It is responsible for running the file level detection and interpretation steps.
    It maintains own template level runners as well as all the field detection type level runners.
    We create one instance of TemplateFileRunner per Template - thus it is reused for all images mapped to that Template.
    Note: a Template may get reused for multiple directories(in nested case).
    """

    field_readers: ClassVar[dict[str, FieldReaderSpec]] = {
        FieldDetectionType.BUBBLES_THRESHOLD: FieldReaderSpec(
            field_class=BubbleField,
            file_runner=BubblesThresholdFileRunner,
            run_estimate=BubblesThresholdRunEstimate,
            metrics=BubblesThresholdMetrics,
        ),
        FieldDetectionType.OCR: FieldReaderSpec(
            field_class=TextField,
            file_runner=OCRFileRunner,
            run_estimate=OCRRunEstimate,
            metrics=OCRMetrics,
        ),
        FieldDetectionType.BARCODE_QR: FieldReaderSpec(
            field_class=TextField,
            file_runner=BarcodeFileRunner,
            run_estimate=BarcodeRunEstimate,
            metrics=BarcodeMetrics,
        ),
    }

    def __init__(self, template) -> None:
        self.template = template
        tuning_config = template.tuning_config
        detection_pass = TemplateDetectionPass(tuning_config)
        interpretation_pass = TemplateInterpretationPass(tuning_config)
        super().__init__(tuning_config, detection_pass, interpretation_pass)
        self.max_parallel_fields = 1
        self.last_field_events: list[dict[str, object]] = []
        self.initialize_field_file_runners(template)
        self.initialize_directory_level_aggregates(template)

    def set_max_parallel_fields(self, worker_count: int) -> None:
        self.max_parallel_fields = max(int(worker_count), 1)

    def initialize_field_file_runners(self, template) -> None:
        self.all_fields: list[Field] = template.all_fields
        self.all_field_detection_types = self.template.all_field_detection_types

        # Create instances of all required field type processors
        self.field_detection_type_file_runners = {
            field_detection_type: self.get_field_detection_type_file_runner(
                field_detection_type
            )
            for field_detection_type in self.all_field_detection_types
        }

    def get_field_detection_type_file_runner(
        self, field_detection_type
    ) -> FieldTypeFileLevelRunner:
        reader = self.field_readers[field_detection_type]
        field_detection_type_file_runner = reader.file_runner(self.tuning_config)
        field_detection_type_file_runner.attach_field_type_metrics(reader.metrics())
        return field_detection_type_file_runner

    def read_omr_and_update_metrics(
        self,
        file_path,
        gray_image,
        colored_image,
        event_trace: EventTrace | None = None,
    ):
        """Drive detection / reduce / interpretation from the merged PassPlan schedule.

        Pass the sheet ``event_trace`` so located bays flush live under parallel workers.
        """
        sheet_id = str(PathUtils.remove_non_utf_characters(Path(file_path).name))
        owns_trace = event_trace is None
        trace = EventTrace(sheet_id=sheet_id) if owns_trace else event_trace
        schedule = file_wave_schedule(list(self.all_field_detection_types))
        phases = {wave.phase for wave in schedule}
        response: dict[str, Any] = {}

        # Plant bays: detect → kind tracks → fields (collector merge) → evaluate.
        # Parallel sheets still rendezvous on detect.
        detections: list[tuple[Any, Any, float]] = []
        if phases & {PHASE_DETECT, PHASE_PRODUCE}:
            trace.mark_point(
                KIND_FILE_LOCATED,
                attrs={"bay": "detect", "junction": "detection"},
            )
            detections = self.run_file_level_detection_map(
                file_path, gray_image, colored_image
            )
            _trace_detection_wave(trace, detections)

        if phases & {PHASE_INTERPRET, PHASE_PRODUCE, PHASE_REDUCE}:
            trace.mark_point(
                KIND_FILE_LOCATED,
                attrs={"bay": "collector", "junction": "collector_assembled"},
            )
            response = self._trace_interpretation_waves(
                trace, phases, file_path, detections
            )

        # Caller already owns the live trace; avoid a second merge of the same events.
        self.last_field_events = trace.get_events() if owns_trace else []
        return response

    def _trace_interpretation_waves(
        self,
        trace: EventTrace,
        phases: set[str],
        file_path,
        detections: list[tuple[Any, Any, float]],
    ) -> dict[str, Any]:
        interpret_parent = trace.start_span(KIND_FILE_INTERPRETATION)
        kind_spans: dict[str, str] = {}
        if PHASE_REDUCE in phases:
            bubbles_kind = interpretation_kind(FieldDetectionType.BUBBLES_THRESHOLD)
            kind_spans[bubbles_kind] = trace.start_span(
                bubbles_kind, parent_id=interpret_parent
            )
            # Thresholds are derived when interpretation file aggregates initialize;
            # keep that work inside this span and publish the real values on finish.
            thr_attrs: dict[str, object] = {}
            with trace.open_span(
                KIND_FILE_THRESHOLD_CALCULATION,
                parent_id=kind_spans[bubbles_kind],
                attrs=thr_attrs,
            ):
                self.update_detection_aggregates_on_processed_file(file_path)
                self.initialize_file_level_interpretation_aggregates(file_path)
                thr_attrs.update(
                    reduce_signal_attrs(FieldDetectionType.BUBBLES_THRESHOLD, self)
                )
        elif PHASE_PRODUCE in phases:
            self.update_detection_aggregates_on_processed_file(file_path)

        response: dict[str, Any] = {}
        if phases & {PHASE_INTERPRET, PHASE_PRODUCE}:
            # REDUCE already initialized aggregates inside the threshold span.
            response, interpret_timings = self.run_file_level_interpretation(
                file_path,
                None,
                None,
                initialize=PHASE_REDUCE not in phases,
            )
            detections_by_label = {
                field.field_label: detection for field, detection, _ in detections
            }
            interpretations_by_label = _interpretations_by_field_label(self)
            _trace_interpretation_fields(
                trace,
                self.all_fields,
                {
                    "parent": interpret_parent,
                    "kind_spans": kind_spans,
                    "timings": interpret_timings,
                    "answers": response,
                    "detections_by_label": detections_by_label,
                    "interpretations_by_label": interpretations_by_label,
                },
            )
        for type_kind, span_id in kind_spans.items():
            trace.finish_span(type_kind, span_id, parent_id=interpret_parent)
        trace.finish_span(KIND_FILE_INTERPRETATION, interpret_parent)
        return response

    def run_file_level_detection(self, file_path, gray_image, colored_image) -> None:
        """Detect all fields, then reduce file-level detection aggregates."""
        self.run_file_level_detection_map(file_path, gray_image, colored_image)
        self.update_detection_aggregates_on_processed_file(file_path)

    def run_file_level_detection_map(
        self, file_path, gray_image, colored_image
    ) -> list[tuple[Any, Any, float]]:
        """Map-wave detect: OpenCV means in parallel; aggregates commit in field order.

        Each tuple is ``(field, detection, duration_s)`` for field.op timing.
        """
        self.initialize_file_level_detection_aggregates(file_path)
        fields = list(self.all_fields)
        if self.max_parallel_fields <= 1 or len(fields) <= 1:
            timed: list[tuple[Any, Any, float]] = []
            for field in fields:
                started = perf_counter()
                detection = self._detect_and_commit_field(
                    field, gray_image, colored_image
                )
                timed.append((field, detection, perf_counter() - started))
            return timed

        def raw_detect(field: Field) -> tuple[object, float]:
            runner = self.field_detection_type_file_runners[field.field_detection_type]
            started = perf_counter()
            detection = runner.detection_pass.get_field_detection(
                field, gray_image, colored_image
            )
            return detection, perf_counter() - started

        with ThreadPoolExecutor(max_workers=self.max_parallel_fields) as pool:
            detections = list(pool.map(raw_detect, fields))
        committed: list[tuple[Any, Any, float]] = []
        for field, (field_detection, duration_s) in zip(
            fields, detections, strict=True
        ):
            self._commit_field_detection(field, field_detection)
            committed.append((field, field_detection, duration_s))
        return committed

    def _detect_and_commit_field(
        self, field: Field, gray_image, colored_image
    ) -> object:
        field_detection_type_file_runner = self.field_detection_type_file_runners[
            field.field_detection_type
        ]
        field_detection = field_detection_type_file_runner.run_field_level_detection(
            field, gray_image, colored_image
        )
        self.detection_pass.initialize_field_level_aggregates(field)
        self.detection_pass.update_aggregates_on_processed_field_detection(
            field, field_detection
        )
        return field_detection

    def _commit_field_detection(self, field: Field, field_detection) -> None:
        runner = self.field_detection_type_file_runners[field.field_detection_type]
        runner.detection_pass.initialize_field_level_aggregates(field)
        runner.detection_pass.update_aggregates_on_processed_field_detection(
            field, field_detection
        )
        self.detection_pass.initialize_field_level_aggregates(field)
        self.detection_pass.update_aggregates_on_processed_field_detection(
            field, field_detection
        )

    def run_field_level_detection(
        self, field: Field, gray_image, colored_image
    ) -> None:
        self._detect_and_commit_field(field, gray_image, colored_image)

    # Overrides
    @override
    def initialize_directory_level_aggregates(self, template) -> None:
        initial_directory_path = template.path.parent

        self.detection_pass.initialize_directory_level_aggregates(
            initial_directory_path, self.all_field_detection_types
        )
        self.interpretation_pass.initialize_directory_level_aggregates(
            initial_directory_path, self.all_field_detection_types
        )

        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.initialize_directory_level_aggregates(
                initial_directory_path
            )

    def initialize_file_level_detection_aggregates(self, file_path) -> None:
        self.detection_pass.initialize_file_level_aggregates(
            file_path, self.all_field_detection_types
        )

        # Setup field type wise metrics
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.initialize_file_level_detection_aggregates(
                file_path
            )

    @override
    def update_detection_aggregates_on_processed_file(self, file_path) -> None:
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.update_detection_aggregates_on_processed_file(
                file_path
            )

        # Note: we update file level after field levels are updated
        self.detection_pass.update_aggregates_on_processed_file(
            file_path, self.field_detection_type_file_runners
        )

    def run_file_level_interpretation(
        self,
        file_path,
        _gray_image,
        _colored_image,
        *,
        initialize: bool = True,
    ) -> tuple[dict[str, Any], list[tuple[Any, float]]]:
        if initialize:
            self.initialize_file_level_interpretation_aggregates(file_path)

        current_omr_response: dict[str, Any] = {}
        timings: list[tuple[Any, float]] = []
        # Perform interpretation step for each field
        for field in self.all_fields:
            started = perf_counter()
            # Intentional arg mutation
            self.run_field_level_interpretation(field, current_omr_response)
            timings.append((field, perf_counter() - started))

        self.update_interpretation_aggregates_on_processed_file(file_path)

        return current_omr_response, timings

    def run_field_level_interpretation(self, field, current_omr_response) -> None:
        self.interpretation_pass.initialize_field_level_aggregates(field)

        field_detection_type_file_runner = self.field_detection_type_file_runners[
            field.field_detection_type
        ]

        field_interpretation = (
            field_detection_type_file_runner.run_field_level_interpretation(field)
        )

        field_type_runner_field_level_aggregates = (
            field_detection_type_file_runner.get_field_level_interpretation_aggregates()
        )
        self.interpretation_pass.run_field_level_interpretation(
            field,
            field_interpretation,
            field_type_runner_field_level_aggregates,
            current_omr_response,
        )

        current_omr_response[field.field_label] = (
            field_interpretation.get_field_interpretation_string()
        )

    # This overrides parent definition -
    def initialize_file_level_interpretation_aggregates(self, file_path) -> None:
        # Note: Interpretation loop needs access to the file level detection aggregates
        all_file_level_detection_aggregates = (
            self.detection_pass.directory_level_aggregates["file_wise_aggregates"][
                file_path
            ]
        )

        field_detection_type_wise_detection_aggregates = (
            all_file_level_detection_aggregates["field_detection_type_wise_aggregates"]
        )
        field_label_wise_detection_aggregates = all_file_level_detection_aggregates[
            "field_label_wise_aggregates"
        ]

        self.interpretation_pass.initialize_file_level_aggregates(
            file_path,
            self.all_field_detection_types,
            field_detection_type_wise_detection_aggregates,
            field_label_wise_detection_aggregates,
        )

        # Setup field type wise metrics
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.initialize_file_level_interpretation_aggregates(
                file_path,
                field_detection_type_wise_detection_aggregates,
                field_label_wise_detection_aggregates,
            )

    @override
    def update_interpretation_aggregates_on_processed_file(self, file_path) -> None:
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.update_interpretation_aggregates_on_processed_file(
                file_path
            )

        # Note: we update file level after field levels are updated
        self.interpretation_pass.update_aggregates_on_processed_file(
            file_path, self.field_detection_type_file_runners
        )

    def get_image_metrics_for_file(self, file_path, field_id_to_interpretation) -> dict:
        template_file_level_aggregates = (
            self.get_directory_level_interpretation_aggregates()[
                "file_wise_aggregates"
            ][file_path]
        )
        field_detection_type_wise_aggregates = template_file_level_aggregates[
            "field_detection_type_wise_aggregates"
        ]
        image_metrics_sections = [
            self.field_detection_type_file_runners[
                field_detection_type
            ].get_image_metrics_section(
                field_detection_type_wise_aggregates[field_detection_type]
            )
            for field_detection_type in FIELD_DETECTION_TYPES_IN_ORDER
            if field_detection_type in self.field_detection_type_file_runners
        ]
        return {
            "is_multi_marked": template_file_level_aggregates["read_response_flags"][
                "is_multi_marked"
            ],
            "field_id_to_interpretation": field_id_to_interpretation,
            **merge_image_metrics_sections(image_metrics_sections),
        }


def _kind_has_phase(field_detection_type: str, phase: str) -> bool:
    return any(
        wave.phase == phase for wave in pass_plan_for(field_detection_type).waves
    )


def _emit_track_located(
    trace: EventTrace,
    type_kind: str,
    *,
    junction: str,
) -> None:
    """Mark the sheet on a kind track so factory3d need not infer from kind strings."""
    track = track_for_kind(type_kind)
    if not track:
        return
    trace.mark_point(
        KIND_FILE_LOCATED,
        attrs={"bay": track, "junction": junction},
    )


def _trace_detection_wave(
    trace: EventTrace,
    detections: list[tuple[Any, Any, float]],
) -> None:
    """Emit detect-phase field points; produce-wave readers attach signals on interpret."""
    with trace.open_span(KIND_FILE_DETECTION) as detection_span:
        kind_spans: dict[str, str] = {}
        for field, detection, duration_s in detections:
            if not _kind_has_phase(field.field_detection_type, PHASE_DETECT):
                continue
            type_kind = detection_kind(field.field_detection_type)
            if type_kind not in kind_spans:
                kind_spans[type_kind] = trace.start_span(
                    type_kind, parent_id=detection_span
                )
                track = track_for_kind(type_kind)
                if track:
                    _emit_track_located(trace, type_kind, junction=f"{track}_detect")
            attrs: dict[str, object] = {"phase": PHASE_DETECT, "pass_index": 0}
            attrs.update(detection_signal_attrs(field.field_detection_type, detection))
            trace.mark_point(
                type_kind,
                parent_id=kind_spans[type_kind],
                duration_s=duration_s,
                field_id=field.field_label,
                attrs=attrs,
            )
        for type_kind, span_id in kind_spans.items():
            trace.finish_span(type_kind, span_id, parent_id=detection_span)


def _interpretations_by_field_label(
    template_file_runner: TemplateFileRunner,
) -> dict[str, Any]:
    by_label: dict[str, Any] = {}
    runners = getattr(template_file_runner, "field_detection_type_file_runners", {})
    for runner in runners.values():
        aggregates = runner.get_file_level_interpretation_aggregates()
        if not isinstance(aggregates, dict):
            continue
        stored = aggregates.get("field_id_to_interpretation") or {}
        if not isinstance(stored, dict):
            continue
        for interpretation in stored.values():
            field = getattr(interpretation, "field", None)
            label = getattr(field, "field_label", None)
            if label is not None:
                by_label[str(label)] = interpretation
    return by_label


def _trace_interpretation_fields(
    trace: EventTrace,
    fields: list[Any],
    ctx: dict[str, Any],
) -> None:
    parent = str(ctx["parent"])
    kind_spans: dict[str, str] = ctx["kind_spans"]
    timings: list[tuple[Any, float]] = ctx["timings"]
    raw_answers = ctx.get("answers") or {}
    values: dict[str, Any] = raw_answers if isinstance(raw_answers, dict) else {}
    detections_by_label = ctx.get("detections_by_label") or {}
    interpretations_by_label = ctx.get("interpretations_by_label") or {}
    timing_by_label = {field.field_label: duration_s for field, duration_s in timings}
    for field in fields:
        if _kind_has_phase(field.field_detection_type, PHASE_INTERPRET):
            phase, pass_index = PHASE_INTERPRET, 2
        elif _kind_has_phase(field.field_detection_type, PHASE_PRODUCE):
            phase, pass_index = PHASE_PRODUCE, 0
        else:
            continue
        type_kind = interpretation_kind(field.field_detection_type)
        if type_kind not in kind_spans:
            kind_spans[type_kind] = trace.start_span(type_kind, parent_id=parent)
            track = track_for_kind(type_kind)
            if track:
                _emit_track_located(trace, type_kind, junction=f"{track}_{phase}")
        attrs: dict[str, object] = {"phase": phase, "pass_index": pass_index}
        if field.field_label in values:
            attrs["value"] = values[field.field_label]
        detection = detections_by_label.get(field.field_label)
        if detection is not None:
            attrs.update(detection_signal_attrs(field.field_detection_type, detection))
        interpretation = interpretations_by_label.get(field.field_label)
        if interpretation is not None:
            attrs.update(
                interpretation_signal_attrs(field.field_detection_type, interpretation)
            )
        trace.mark_point(
            type_kind,
            parent_id=kind_spans[type_kind],
            duration_s=timing_by_label.get(field.field_label, 0.0),
            field_id=field.field_label,
            attrs=attrs,
        )
