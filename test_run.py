from src.actions.action_api import ActionAPI
from src.actions.mock_adapter import MockAdapter 
from src.common.logger import Logger

# 👇 导入 B 写的真视觉入口
# 注意：现在有了完整的__init__.py，可以正常用这种导入了
from src.vision import VisionAPI 

config = {'confirm_times': 3}
# ... 下面的代码保持不变 ...

config = {'confirm_times': 3}
logger = Logger("logs/test_run.jsonl")

adapter = MockAdapter()  # 你的假手
vision = VisionAPI()     # B 的真眼睛

actions = ActionAPI(adapter, vision, config, logger)

print("--- 测试 S1 出坞 ---")
res1 = actions.undock()
print(f"返回结果: {res1.status}\n")

print("--- 测试 S4 抓取 ---")
print(">>> 请把样本盒（或你的手）放在电脑摄像头前 <<<")
res2 = actions.grab_sample()
print(f"返回结果: {res2.status}, 失败原因: {res2.reason}\n")