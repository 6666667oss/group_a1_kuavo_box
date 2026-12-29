"""在原三层场景中验证上层选择真正改变执行器、最终放置和返程。"""

import json
from pathlib import Path

import pytest
import yaml

from brain.mission import Mission
from experiments.runner import EpisodeConfig, run_episode
from planning.state_machine import TaskState
from scene.inventory import load_bins

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def run(tmp_path, mission, *, multibox=False, **options):
    scene = yaml.safe_load((CONFIGS / "scene_freebase_config.yaml").read_text("utf8"))
    ctrl = yaml.safe_load((CONFIGS / "control_freebase_config.yaml").read_text("utf8"))
    cfg = EpisodeConfig(
        physics_mode="freebase", fixed_baseline=True, run_set="demo", seed=0,
        assistance_mode="none", evidence_dir=tmp_path, mission=mission,
        bins=load_bins(CONFIGS / "inspection_bins.yaml", scene) if multibox else (),
        **options,
    )
    outcome = run_episode(scene, ctrl, cfg, repo_root=ROOT)
    assert outcome.final_state == TaskState.DONE, outcome.record.note
    assert outcome.record.observation_source == "camera_vision"
    assert outcome.record.assistance == "none"
    assert outcome.record.human_intervention == 0
    checks = outcome.offline_checks
    assert checks["decision"]["success"] and checks["place_gt_inside"]
    assert checks["collision_events"] == 0 and not checks["body_contact_max_n"]
    assert checks["max_lift_height_m"] >= ctrl["planning"]["lift_verify_range_m"][0]
    assert outcome.record.return_home == "SUCCESS"
    assert not (tmp_path / "decision.html").exists()
    trace = json.loads((tmp_path / "decision.json").read_text("utf8"))
    assert trace["done"] and trace["success"]
    return checks, trace


def test_occupied_halfway_changes_actual_destination_without_dashboard(tmp_path):
    checks, trace = run(tmp_path, Mission.load(CONFIGS / "brain_dispatch.yaml"))
    events = {e["code"]: e for e in trace["events"]}
    assert events["DEPART"]["station"] == "ST-01"
    assert events["DEPART"]["t"] < events["UPDATE"]["t"] < events["ARRIVE"]["t"]
    assert 0.50 <= events["UPDATE"]["progress"] < 0.51
    switch = events["SWITCH"]
    replan = events["REPLAN"]
    assert replan["loaded"] and switch["previous"] == "ST-01"
    assert replan["station"] == switch["choice"] == checks["decision"]["station"] == "ST-02"
    assert replan["path"][0] == pytest.approx(switch["pose"])
    assert replan["path"][-1] != events["DEPART"]["path"][-1]
    assert any(s["load"] and s["station"] == "ST-02" and .7 < s["progress"] < 1
               for s in trace["samples"])
    assert trace["samples"][-1]["progress"] == 1


def test_red_bin_measured_and_lifted_only_after_bilateral_contact(tmp_path):
    checks, trace = run(tmp_path, Mission.parse("把红箱送到最优工位"), multibox=True,
                        adaptive_grasp=True, force_check=True)
    decision = checks["decision"]
    assert (decision["rack"], decision["color"]) == ("R-02", "red")
    assert decision["size_mm"] == pytest.approx([360, 250, 195], abs=6)
    events = {e["code"]: e for e in trace["events"]}
    assert events["GRIP_PLAN"]["opening_mm"] == pytest.approx(450, abs=6)
    contact = events["CONTACT"]
    assert contact["pad_only"] and min(contact["force"]) >= 1 and contact["pad_hold_s"] >= .30
    assert contact["t"] < events["DEPART"]["t"]
    assert all(obj["max_motion_mm"] < 1 for obj in checks["inventory"] if obj["color"] != "red")
