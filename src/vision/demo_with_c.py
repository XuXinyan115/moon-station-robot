"""
演示：把真视觉接进 C 同学的框架。

这个文件就是 C 的 test_run.py 改两行后的样子，
可以直接放到仓库根目录跑。

用法：
    python3 demo_with_c.py

关键改动只有两处（对比 C 的 test_run.py）：
    1. 把 from src.actions.mock_adapter import MockAdapter, MockVision
       换成 from src.vision import VisionAPI
    2. 把 vision = MockVision()
       换成 vision = VisionAPI(...)
"""

import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ===== 改动 1：视觉换成真视觉 =====
from src.vision import VisionAPI, ImageFrameSource

# ===== C 的代码，原样不动 =====
# 注意：C 的 PR #4 可能还没合并到 main。
# 没合并时这个脚本跑不了，但不影响 src/vision/ 本身（它不依赖 C 的任何文件）。
try:
    from src.actions.action_api import ActionAPI
    from src.actions.mock_adapter import MockAdapter
    from src.common.logger import Logger
    C_READY = True
except ImportError as e:
    C_READY = False
    MISSING = str(e)


def main():
    print("=" * 62)
    print("演示：真视觉 + C 的动作接口")
    print("=" * 62)

    if not C_READY:
        print("\n[跳过] 找不到 C 的动作接口模块：")
        print(f"       {MISSING}")
        print("\n原因：C 的 PR #4 还没合并到 main。")
        print("处理：等 C 的 PR 合并后再跑这个脚本。")
        print("      想现在就验证视觉模块，请跑： python3 test_vision.py")
        return

    logger = Logger("logs/demo_run.jsonl")
    adapter = MockAdapter()

    # ===== 改动 2：实例化真视觉 =====
    #   离线演示用图片；上机器人时改成：
    #       vision = VisionAPI()                      # 按 config 自动选画面来源
    #   或  vision = VisionAPI(ScreenFrameSource((左,上,宽,高)))  # 截"视觉回传"窗口
    vision = VisionAPI(ImageFrameSource("samples/ideal.jpg"),
                       logger=logger, auto_detect_dict=True)

    actions = ActionAPI(adapter, vision, {"confirm_times": 3}, logger)

    # ---------- S1 出坞 ----------
    print("\n--- S1 出坞 ---")
    res = actions.undock()
    print(f"返回结果: {res.status}\n")

    # ---------- S2 循迹（视觉给方向）----------
    print("--- S2 循迹：视觉告诉机器人往哪走 ---")
    line = vision.detect_line()
    if line["ok"]:
        print(f"  看到线了：偏移 {line['offset']} 像素，"
              f"建议 {line['direction']}")
    else:
        print(f"  丢线（{line['reason']}）→ {line['search_hint']}")
    print()

    # ---------- S3 避障 ----------
    print("--- S3 避障 ---")
    obs = vision.detect_obstacle()
    if obs["ok"]:
        print(f"  前方有障碍！方位 {obs['direction']}，"
              f"占比 {obs['area_ratio']}‰ → 触发绕行")
    else:
        print(f"  前方无障碍（占比 {obs['area_ratio']}‰）")
    print()

    # ---------- S4 抓取 ----------
    print("--- S4 抓取：视觉确认夹没夹到 ---")
    res = actions.grab_sample()
    print(f"返回结果: {res.status}  原因: {res.reason}\n")

    # ---------- 任务点识别 ----------
    print("--- 任务点识别 ---")
    marker = vision.detect_aruco()
    if marker["ok"]:
        print(f"  识别到 {marker['id']} 号码 → {marker['role']}")
        print(f"  位置 {marker['center']}，占画面 {marker['area_ratio']}‰")
    else:
        print(f"  没识别到码：{marker['reason']}")
        if marker.get("hint"):
            print(f"  建议：{marker['hint']}")
    print()

    vision.close()
    print("=" * 62)
    print("演示结束。日志在 logs/demo_run.jsonl")
    print("=" * 62)


if __name__ == "__main__":
    main()
