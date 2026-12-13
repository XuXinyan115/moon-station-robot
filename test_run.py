from src.actions.action_api import ActionAPI
from src.actions.mock_adapter import MockAdapter, MockVision
from src.common.logger import Logger

config = {'confirm_times': 3}
logger = Logger("logs/test_run.jsonl")
adapter = MockAdapter()
vision = MockVision()

actions = ActionAPI(adapter, vision, config, logger)

print("--- 模拟状态机 S1 出坞 ---")
res1 = actions.undock()
print(f"返回结果: {res1.status}\n")

print("--- 模拟状态机 S4 抓取 ---")
res2 = actions.grab_sample()
print(f"返回结果: {res2.status}\n")