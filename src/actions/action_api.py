from dataclasses import dataclass, field
import time

@dataclass
class ActionResult:
    status: str
    elapsed_s: float = 0.0
    reason: str = ""
    log: dict = field(default_factory=dict)

class ActionAPI:
    def __init__(self, adapter, vision, config, logger):
        self.adapter = adapter
        self.vision = vision
        self.config = config
        self.logger = logger

    def _wrap(self, name, func, timeout_s=5.0):
        start = time.time()
        try:
            result = func()
            elapsed = time.time() - start
            if elapsed > timeout_s:
                res = ActionResult("TIMEOUT", elapsed, f"{name}_timeout", {"action": name})
            else:
                res = ActionResult("SUCCESS", elapsed, "", {"action": name, "detail": result})
        except Exception as e:
            elapsed = time.time() - start
            res = ActionResult("FAIL", elapsed, str(e), {"action": name})
        
        self.logger.log_action(res)
        return res

    def undock(self):
        return self._wrap("undock", lambda: self.adapter.undock(), 5.0)

    def grab_sample(self):
        def _do():
            self.adapter.move_to_grasp_pose()
            for i in range(self.config.get('confirm_times', 3)):
                if self.vision.confirm_grasp().get("ok"):
                    return {"grasp_confirmed": True, "attempt": i+1}
                time.sleep(0.3)
            raise RuntimeError("grasp_not_confirmed")
        return self._wrap("grab_sample", _do, 8.0)