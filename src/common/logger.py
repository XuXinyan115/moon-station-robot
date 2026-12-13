import json, time, os

class Logger:
    def __init__(self, path="logs/test_run.jsonl"):
        self.path = path
        if os.path.dirname(self.path):
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        print(f"日志系统已启动，输出路径: {self.path}")

    def log_action(self, res):
        rec = {
            "ts": round(time.time(), 2),
            "type": "action",
            "action": res.log.get("action"),
            "status": res.status,
            "elapsed_s": round(res.elapsed_s, 2),
            "reason": res.reason
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[日志记录] {rec['action']} -> {rec['status']}")