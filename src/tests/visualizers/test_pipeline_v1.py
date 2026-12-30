# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.core.run_log.topology import COARSE_SHEET_TOPOLOGY
from src.tests.typed_access import as_dict
from src.visualizers.contract import PluginConfig, TimingPolicy
from src.visualizers.playback import open_playback
from src.visualizers.plugins.factory3d_v1 import (
    default_factory_plugin,
    project_factory_frame,
)
from src.visualizers.plugins.pipeline_v1 import (
    default_pipeline_plugin,
    project_entity_locations,
)


def sample_events() -> list[dict[str, object]]:
    return [
        {
            "kind": "omr.directory.process",
            "seq": 1,
            "run_id": "r1",
            "status": "started",
            "span_id": "d",
            "sheets_planned": 1,
            "attrs": {},
        },
        {
            "kind": "omr.file.process",
            "seq": 2,
            "run_id": "r1",
            "sheet_id": "a.jpg",
            "status": "started",
            "span_id": "f",
            "parent_id": "d",
            "attrs": {},
        },
        {
            "kind": "omr.file.read_image",
            "seq": 3,
            "status": "started",
            "span_id": "ri",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.detection",
            "seq": 4,
            "status": "started",
            "span_id": "det",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.detection.bubbles_threshold",
            "seq": 5,
            "status": "finished",
            "span_id": "fd1",
            "parent_id": "det",
            "sheet_id": "a.jpg",
            "field_id": "q1",
            "attrs": {"phase": "detect"},
        },
        {
            "kind": "omr.file.detection",
            "seq": 6,
            "status": "finished",
            "span_id": "det",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.interpretation",
            "seq": 7,
            "status": "started",
            "span_id": "interp",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.interpretation.bubbles_threshold.threshold_calculation",
            "seq": 8,
            "status": "finished",
            "span_id": "tr",
            "parent_id": "interp",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.interpretation.bubbles_threshold",
            "seq": 9,
            "status": "finished",
            "span_id": "fi1",
            "parent_id": "interp",
            "sheet_id": "a.jpg",
            "field_id": "q1",
            "attrs": {"phase": "interpret"},
        },
        {
            "kind": "omr.file.interpretation",
            "seq": 10,
            "status": "finished",
            "span_id": "interp",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.evaluation",
            "seq": 11,
            "status": "started",
            "span_id": "out",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.evaluation",
            "seq": 12,
            "status": "finished",
            "span_id": "out",
            "parent_id": "f",
            "sheet_id": "a.jpg",
            "attrs": {},
        },
        {
            "kind": "omr.file.process",
            "seq": 13,
            "run_id": "r1",
            "sheet_id": "a.jpg",
            "status": "finished",
            "span_id": "f",
            "parent_id": "d",
            "duration_s": 0.1,
            "attrs": {},
        },
        {
            "kind": "omr.file.process.routed",
            "seq": 14,
            "run_id": "r1",
            "sheet_id": "a.jpg",
            "destination": "Results",
            "output_path": "CheckedOMRs/a.jpg",
            "span_id": "route-f",
            "parent_id": "f",
            "status": "finished",
            "attrs": {
                "destination": "Results",
                "output_path": "CheckedOMRs/a.jpg",
            },
        },
        {
            "kind": "omr.file.process.located",
            "seq": 15,
            "run_id": "r1",
            "sheet_id": "a.jpg",
            "span_id": "loc-results",
            "parent_id": "f",
            "status": "finished",
            "attrs": {"bay": "Results", "junction": "routed"},
        },
        {
            "kind": "omr.directory.process",
            "seq": 16,
            "run_id": "r1",
            "status": "finished",
            "span_id": "d",
            "attrs": {},
        },
    ]


def test_entity_locations_walk_ingress_split_evaluate_sink() -> None:
    events = sample_events()
    assert project_entity_locations(events, cursor=2)["a.jpg"] == "ingress"
    # read_image kind no longer moves the sheet; still ingress until detection.
    assert project_entity_locations(events, cursor=3)["a.jpg"] == "ingress"
    assert project_entity_locations(events, cursor=4)["a.jpg"] == "split"
    assert (
        project_entity_locations(events, cursor=5)["field:q1"] == "track.bubbles_detect"
    )
    # Fields collector / kind tracks; evaluation kind-prefix moves to evaluate.
    assert project_entity_locations(events, cursor=7)["a.jpg"] == "collector"
    assert (
        project_entity_locations(events, cursor=9)["field:q1"]
        == "track.bubbles_interpret"
    )
    assert project_entity_locations(events, cursor=11)["a.jpg"] == "evaluate"
    assert project_entity_locations(events, cursor=14)["a.jpg"] == "Results"
    assert project_entity_locations(events, cursor=15)["a.jpg"] == "Results"


def test_read_image_does_not_jump_past_preprocessor_junction() -> None:
    events = [
        {
            "kind": "omr.file.process",
            "seq": 1,
            "sheet_id": "x.jpg",
            "status": "started",
            "span_id": "f",
            "attrs": {},
        },
        {
            "kind": "omr.file.process.located",
            "seq": 2,
            "sheet_id": "x.jpg",
            "status": "finished",
            "span_id": "l1",
            "attrs": {"bay": "ingress", "junction": "read_image"},
        },
        {
            "kind": "omr.file.read_image",
            "seq": 3,
            "sheet_id": "x.jpg",
            "status": "started",
            "span_id": "ri",
            "attrs": {},
        },
        {
            "kind": "omr.file.process.located",
            "seq": 4,
            "sheet_id": "x.jpg",
            "status": "finished",
            "span_id": "l2",
            "attrs": {
                "bay": "pp.crop_page",
                "junction": "omr.file.preprocessor.crop_page",
            },
        },
        {
            "kind": "omr.file.process.located",
            "seq": 5,
            "sheet_id": "x.jpg",
            "status": "finished",
            "span_id": "l3",
            "attrs": {"bay": "detect", "junction": "post_preprocessing"},
        },
    ]
    assert project_entity_locations(events, cursor=3)["x.jpg"] == "ingress"
    assert project_entity_locations(events, cursor=4)["x.jpg"] == "pp.crop_page"
    assert project_entity_locations(events, cursor=5)["x.jpg"] == "detect"


def test_preprocessor_kind_maps_to_junction_bay() -> None:
    events = [
        {
            "kind": "omr.file.process",
            "seq": 1,
            "sheet_id": "x.jpg",
            "status": "started",
            "span_id": "f",
            "attrs": {},
        },
        {
            "kind": "omr.file.preprocessor.crop_on_markers",
            "seq": 2,
            "sheet_id": "x.jpg",
            "status": "started",
            "span_id": "pp",
            "parent_id": "f",
            "attrs": {},
        },
    ]
    assert project_entity_locations(events, cursor=2)["x.jpg"] == "pp.crop_on_markers"


def test_split_copy_events_do_not_move_the_sheet() -> None:
    def located(seq: int, bay: str, junction: str) -> dict[str, object]:
        return {
            "kind": "omr.file.process.located",
            "seq": seq,
            "sheet_id": "x.jpg",
            "status": "finished",
            "attrs": {"bay": bay, "junction": junction},
        }

    events = [
        located(1, "split", "template_alignment"),
        located(2, "track.bubbles_detect", "split_copy"),
        located(3, "track.ocr", "split_copy"),
        located(4, "collector", "collector_assembled"),
    ]
    assert project_entity_locations(events, cursor=3)["x.jpg"] == "split"
    assert project_entity_locations(events, cursor=4)["x.jpg"] == "collector"


def test_located_event_overrides_kind_prefix_bay() -> None:
    events = [
        {
            "kind": "omr.file.process",
            "seq": 1,
            "sheet_id": "x.jpg",
            "status": "started",
            "span_id": "f",
            "attrs": {},
        },
        {
            "kind": "omr.file.detection",
            "seq": 2,
            "sheet_id": "x.jpg",
            "status": "started",
            "span_id": "det",
            "parent_id": "f",
            "attrs": {},
        },
        {
            "kind": "omr.file.process.located",
            "seq": 3,
            "sheet_id": "x.jpg",
            "status": "finished",
            "span_id": "loc",
            "parent_id": "f",
            "attrs": {"bay": "evaluate", "junction": "forced"},
        },
    ]
    assert project_entity_locations(events, cursor=2)["x.jpg"] == "split"
    assert project_entity_locations(events, cursor=3)["x.jpg"] == "evaluate"


def test_pipeline_v1_compiles_and_projects_without_rewriting_events() -> None:
    plugin = default_pipeline_plugin()
    events = sample_events()
    compiled = plugin.build_scene(COARSE_SHEET_TOPOLOGY, events)
    assert compiled.max_seq == 16
    mid = plugin.render_frame_at(compiled, play_t=0.5)
    assert mid.cursor_seq >= 1
    assert "sheets_planned" in mid.aggregates
    end = plugin.render_frame_at(compiled, play_t=10.0)
    assert end.cursor_seq == 16
    assert as_dict(end.aggregates)["sheets_processed"]["Results"] == 1
    assert end.entity_locations["a.jpg"] == "Results"
    assert events == sample_events()


def test_plugin_config_does_not_mutate_defaults() -> None:
    plugin = default_pipeline_plugin()
    custom = PluginConfig(TimingPolicy("hybrid", 0.5), {"show_labels": False})
    compiled = plugin.build_scene(COARSE_SHEET_TOPOLOGY, sample_events(), custom)
    assert compiled.config.timing.mode == "hybrid"
    assert plugin.defaults.timing.mode == "aesthetic"


def test_factory3d_and_pipeline_share_the_same_event_file() -> None:
    events = sample_events()
    pipeline = default_pipeline_plugin().build_scene(COARSE_SHEET_TOPOLOGY, events)
    factory = default_factory_plugin().build_scene(COARSE_SHEET_TOPOLOGY, events)
    pipe_end = default_pipeline_plugin().render_frame_at(pipeline, 10.0)
    fact_end = default_factory_plugin().render_frame_at(factory, 10.0)
    assert pipe_end.entity_locations["a.jpg"] == fact_end.entity_locations["a.jpg"]
    assert (
        as_dict(pipe_end.aggregates)["sheets_processed"]
        == as_dict(fact_end.aggregates)["sheets_processed"]
    )


def test_factory_bay_load_matches_collector_aliases_and_evaluate() -> None:
    """Python bay_load mirrors projectL0.ts (collector aliases + evaluate)."""
    events = sample_events()
    # After field detect + interpret phases, before output_generation finishes.
    mid = project_factory_frame(events, cursor=10)
    bay_load = mid["bay_load"]
    assert isinstance(bay_load, dict)
    collector = bay_load["interpret"]
    assert bay_load["collector"] == collector
    assert bay_load["fields"] == collector
    assert bay_load["answers"] == collector
    assert bay_load["detect"] >= 1
    assert bay_load["evaluate"] == 0
    end = project_factory_frame(events, cursor=16)
    end_load = end["bay_load"]
    assert isinstance(end_load, dict)
    assert end_load["evaluate"] >= 1


def test_factory_on_select_faceplate() -> None:
    plugin = default_factory_plugin()
    compiled = plugin.build_scene(COARSE_SHEET_TOPOLOGY, sample_events())
    plugin.attach_host(compiled)
    faceplate = as_dict(plugin.on_select(compiled, play_t=10.0, entity_id="a.jpg"))
    assert faceplate["entity_id"] == "a.jpg"
    assert faceplate["location"] == "Results"
    assert faceplate["aggregates"]["sheets_processed"]["Results"] == 1
    assert faceplate["output_path"] == "CheckedOMRs/a.jpg"
    assert faceplate["destination"] == "Results"
    assert "factory" in faceplate["aggregates"]
    assert "duration_histogram" in faceplate
    assert isinstance(faceplate["top_slow_fields"], list)
    assert "confidence" in faceplate
    assert faceplate["confidence"]["field_count"] == 0
    assert "bay_activity" in faceplate["aggregates"]["factory"]


def test_playback_session_seek_and_step() -> None:
    session = open_playback(
        default_pipeline_plugin(), COARSE_SHEET_TOPOLOGY, sample_events()
    )
    session.start_playback()
    mid = session.update_play_clock(0.5)
    assert mid.cursor_seq >= 1
    session.stop_playback()
    sought = session.set_play_time(10.0)
    assert sought.cursor_seq == 16
    stepped = session.move_play_steps(-1)
    assert stepped.cursor_seq <= 16
