"""任务日志始终可供复算。可视化页面仅在用户明确要求时启用。"""
import json


class DecisionTrace:
    def __init__(self, supervisor, board=None, force_check=False):
        self.brain = supervisor
        self.board = board
        self.pad = force_check
        self.samples = []
        self.seen = 0
        if board:
            board.take_updates()  # R 重开后，不沿用上轮未处理的消息

    def payload(self, done=False, success=False):
        b = self.brain
        return dict(mission=b.mission.instruction, station=b.station, events=b.events, samples=self.samples,
                    racks=b.routing.racks, stations={k: v["position_world"][:2] for k,v in b.routing.stations.items()},
                    done=done, success=success, busy=sorted(b.busy), force_check=self.pad)

    def sample(self, now, fsm, pose, tracks, feedback):
        b = self.brain
        state = fsm.state.value
        if (self.samples and self.samples[-1]["state"] == state and len(b.events) == self.seen
                and now - self.samples[-1]["t"] < .19999):
            return
        path = [[round(w.x, 3), round(w.y, 3)] for w in fsm.waypoints[fsm.waypoint_idx:]]
        obs = [[round(float(n), 3) for n in (o.x,o.y,o.radius)] for o in tracks]
        key = "pad_force_n" if self.pad else "force_n"
        force = [round(float(feedback.extra.get(f"{s}_{key}", 0)), 3) for s in ("left", "right")]
        self.samples.append(dict(t=round(now,3), state=state, pose=[round(float(n),4) for n in (pose.x, pose.y, pose.yaw)],
                                 load=bool(fsm.carrying_box), station=b.station, rack=b.rack, color=b.color,
                                 size_mm=b.size_mm, force=force, path=path, tracks=obs,
                                 progress=round(b.progress.value,4), busy=sorted(b.busy), reserved=b.reserved))
        self.seen = len(b.events)
        if self.board:
            self.board.publish(self.payload())

    def finish(self, directory, success):
        data = self.payload(True, success)
        if self.board:
            self.board.publish(data)
        if directory is not None:
            (directory / "decision.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
            if self.board:
                from brain.dashboard import write_html
                write_html(directory / "decision.html", data)
