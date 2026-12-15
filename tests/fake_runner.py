"""A tiny deterministic stand-in for the game runner (for archive tests)."""
import json
import random


class FakeRunner:
    def __init__(self):
        self.s = None

    def _view(self):
        s = self.s
        decision = "map_select" if s["step"] % 3 == 0 else "combat_play"
        if s["step"] >= 12:
            decision = "game_over"
        return {"type": "state", "decision": decision, "step": s["step"], "hp": s["hp"], "rng": s["rng"]}

    def send(self, req):
        cmd = req["cmd"]
        if cmd == "start_run":
            self.s = {"seed": req["seed"], "step": 0, "hp": 80, "rng": random.Random(req["seed"]).randrange(10 ** 9)}
            return self._view()
        if cmd == "load_save":
            self.s = json.loads(req["json"])
            return self._view()
        if cmd == "write_continue_save":
            with open(req["path"], "w", encoding="utf-8") as f:
                f.write(json.dumps(self.s))
            return {"type": "save_result", "success": True, "path": req["path"]}
        if cmd == "action":
            self.s["rng"] = (self.s["rng"] * 1103515245 + 12345 + req["args"].get("i", 0)) % (2 ** 31)
            self.s["hp"] -= self.s["rng"] % 3
            self.s["step"] += 1
            return self._view()
        if cmd == "get_state":
            return self._view()
        return {"type": "error", "message": "unknown"}
