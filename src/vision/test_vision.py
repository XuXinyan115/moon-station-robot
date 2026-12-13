"""
视觉模块自测脚本 —— 不需要机器人、不需要摄像头，直接跑。

它会自己生成几张"模拟现场"的测试图（带污损、反光、偏转），
然后验证视觉模块能不能正确识别。

用法：
    python3 test_vision.py

这个脚本的价值：
  1. 证明代码逻辑是对的（报告"代码规范与可运行性"要跑通）
  2. 你可以在没有机器人的时候先调通代码
  3. 故障注入测试对应评分标准里的"异常处理"
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.vision import VisionAPI, ImageFrameSource
from src.vision import config


# ============================================================
# 一、生成模拟现场的测试图
# ============================================================
def make_marker(dictionary, marker_id, side=200):
    """生成一张 ArUco 码（兼容 OpenCV 新旧接口）。"""
    aruco = cv2.aruco
    if hasattr(aruco, "generateImageMarker"):
        return aruco.generateImageMarker(dictionary, marker_id, side)
    return aruco.drawMarker(dictionary, marker_id, side)


def make_scene(marker_ids=(1, 2), with_line=True, with_obstacle=False,
               dust=False, glare=False, glare_radius=12, rotate=0, seed=0):
    """
    拼一张模拟现场画面。

    dust         : 加污损（模拟月尘、泥印）
    glare        : 加反光
    glare_radius : 反光斑半径。实测 ≤14 仍可识别，≥18 基本失效
    rotate       : 把码转个角度（模拟机器人没正对）
    """
    rng = np.random.default_rng(seed)
    h, w = 480, 640

    # 米黄色地面。亮度按你现场实测来：V 必须在 100~138 之间，
    # 这样 Vmin=138 才能把地面排除掉（现场实测：138 时地面全黑）
    img = np.full((h, w, 3), (112, 128, 136), dtype=np.uint8)

    # 白线（虚线）
    if with_line:
        for i in range(4):
            y = 330 + i * 35
            cv2.rectangle(img, (300, y), (340, y + 20), (245, 245, 245), -1)

    # 黄色障碍
    if with_obstacle:
        cv2.rectangle(img, (430, 200), (560, 340), (40, 200, 240), -1)

    # 贴 ArUco 码
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    for i, mid in enumerate(marker_ids):
        marker = make_marker(dictionary, mid, 120)
        if rotate:
            m = cv2.getRotationMatrix2D((60, 60), rotate, 1.0)
            marker = cv2.warpAffine(marker, m, (120, 120),
                                    borderValue=255)
        # 加白边，模拟你们贴的白色底纸
        padded = cv2.copyMakeBorder(marker, 20, 20, 20, 20,
                                    cv2.BORDER_CONSTANT, value=255)
        x = 80 + i * 220
        y = 80
        img[y:y + 160, x:x + 160] = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

        if dust:
            # 随机撒泥点，盖住一部分码
            for _ in range(260):
                px = x + int(rng.integers(0, 160))
                py = y + int(rng.integers(0, 160))
                cv2.circle(img, (px, py), int(rng.integers(1, 4)),
                           (90, 120, 140), -1)

        if glare:
            # 一块高亮反光
            gx = x + int(rng.integers(20, 100))
            gy = y + int(rng.integers(20, 100))
            overlay = img.copy()
            cv2.circle(overlay, (gx, gy), glare_radius, (255, 255, 255), -1)
            img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

    # 轻微噪点，模拟真实摄像头
    noise = rng.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


# ============================================================
# 二、测试用例
# ============================================================
PASS, FAIL = 0, 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [通过] {name} {detail}")
    else:
        FAIL += 1
        print(f"  [失败] {name} {detail}")


def run_tests():
    print("=" * 62)
    print("视觉模块自测")
    print("=" * 62)

    os.makedirs("samples", exist_ok=True)

    # --------------------------------------------------------
    # 测试 1：理想条件下的识别
    # --------------------------------------------------------
    print("\n【测试 1】理想画面：2 个码 + 白线")
    img = make_scene(marker_ids=(1, 2))
    cv2.imwrite("samples/ideal.jpg", img)

    vision = VisionAPI(ImageFrameSource("samples/ideal.jpg"),
                       auto_detect_dict=False)
    vision.aruco._load_dictionary("DICT_4X4_50")

    r = vision.aruco.detect(img)
    check("识别到码", r["ok"], f"→ ids={r['ids']}")
    check("码号正确", set(r["ids"]) == {1, 2}, f"→ {sorted(r['ids'])}")
    check("任务点名称", r["role"] is not None, f"→ {r['role']}")

    r_line = vision.line.detect(img)
    check("检测到白线", r_line["ok"], f"→ offset={r_line['offset']} 方向={r_line['direction']}")

    # --------------------------------------------------------
    # 测试 2：污损（月尘）—— 这是现场真实情况
    # --------------------------------------------------------
    print("\n【测试 2】污损画面（模拟月尘 / 泥印）")
    img_dust = make_scene(marker_ids=(3,), dust=True, seed=7)
    cv2.imwrite("samples/dust.jpg", img_dust)
    r = vision.aruco.detect(img_dust)
    check("污损下仍能识别", r["ok"], f"→ id={r['id']} 原因={r['reason']}")

    # --------------------------------------------------------
    # 测试 3：反光
    # --------------------------------------------------------
    print("\n【测试 3】反光画面")
    print("  3a. 轻微反光（半径 12px，接近你们 5 号码的划痕）")
    img_glare = make_scene(marker_ids=(5,), glare=True, glare_radius=12, seed=11)
    cv2.imwrite("samples/glare.jpg", img_glare)
    r = vision.aruco.detect(img_glare)
    check("轻微反光仍能识别", r["ok"], f"→ id={r['id']} 原因={r['reason']}")

    print("  3b. 严重反光（半径 28px，盖住大半个码）")
    img_bad = make_scene(marker_ids=(5,), glare=True, glare_radius=28, seed=11)
    cv2.imwrite("samples/glare_bad.jpg", img_bad)
    r = vision.aruco.detect(img_bad)
    if r["ok"]:
        check("严重反光：识别成功也算过", True, f"→ id={r['id']}")
    else:
        check("严重反光：必须报 glare_damage 而不是 no_marker",
              r["reason"] == "glare_damage",
              f"→ reason={r['reason']} {r.get('hint', '')}")

    print("  3c. 没码也没反光 → 必须是 no_marker（不能误报成反光）")
    r = vision.aruco.detect(img_empty if 'img_empty' in dir() else
                            make_scene(marker_ids=(), with_line=True))
    check("无码时不会误报反光", r["reason"] == "no_marker", f"→ reason={r['reason']}")

    # --------------------------------------------------------
    # 测试 4：码被转了角度（机器人没正对）
    # --------------------------------------------------------
    print("\n【测试 4】码旋转 20 度")
    img_rot = make_scene(marker_ids=(4,), rotate=20, seed=3)
    cv2.imwrite("samples/rotate.jpg", img_rot)
    r = vision.aruco.detect(img_rot)
    check("旋转后仍能识别", r["ok"], f"→ id={r['id']}")

    # --------------------------------------------------------
    # 测试 5：没有码（故障注入）
    # --------------------------------------------------------
    print("\n【测试 5】画面里没有码（故障注入）")
    img_empty = make_scene(marker_ids=(), with_line=True)
    cv2.imwrite("samples/empty.jpg", img_empty)
    r = vision.aruco.detect(img_empty)
    check("正确报告没找到", not r["ok"], f"→ reason={r['reason']}")

    # --------------------------------------------------------
    # 测试 6：没有线（故障注入）
    # --------------------------------------------------------
    print("\n【测试 6】画面里没有线（故障注入）")
    img_noline = make_scene(marker_ids=(1,), with_line=False)
    cv2.imwrite("samples/noline.jpg", img_noline)
    r = vision.line.detect(img_noline)
    check("正确报告丢线", not r["ok"], f"→ reason={r['reason']}")
    check("给出搜索建议", r["search_hint"] != "", f"→ {r['search_hint']}")

    # --------------------------------------------------------
    # 测试 7：障碍检测
    # --------------------------------------------------------
    print("\n【测试 7】黄色障碍检测")
    img_obs = make_scene(marker_ids=(1,), with_obstacle=True)
    cv2.imwrite("samples/obstacle.jpg", img_obs)
    r = vision.obstacle.detect(img_obs)
    check("检测到障碍", r["ok"], f"→ 占比={r['area_ratio']}‰ 方位={r['direction']}")

    r = vision.obstacle.detect(img)
    check("无障碍时不误报", not r["ok"], f"→ 占比={r['area_ratio']}‰")

    # --------------------------------------------------------
    # 测试 8：抓取确认 —— C 的框架最关心的
    # --------------------------------------------------------
    print("\n【测试 8】抓取确认（对接 C 的 ActionAPI）")
    # 场景 A：夹爪里有黑色方块
    img_grasp = make_scene(marker_ids=(), with_line=False)
    cv2.rectangle(img_grasp, (250, 330), (390, 470), (20, 20, 20), -1)
    cv2.imwrite("samples/grasp_ok.jpg", img_grasp)

    v2 = VisionAPI(ImageFrameSource("samples/grasp_ok.jpg"),
                   auto_detect_dict=False)
    r = v2.confirm_grasp()
    check("抓取成功能确认", r["ok"], f"→ 占比={r['area_ratio']}‰")
    check("返回值能取到 ok", isinstance(r.get("ok"), bool), "→ 这是 C 的契约")

    # 场景 B：夹爪里空的
    img_fail = make_scene(marker_ids=(), with_line=False)
    cv2.imwrite("samples/grasp_fail.jpg", img_fail)
    v3 = VisionAPI(ImageFrameSource("samples/grasp_fail.jpg"),
                   auto_detect_dict=False)
    r = v3.confirm_grasp()
    check("抓空能识别出来", not r["ok"], f"→ reason={r['reason']}")

    # --------------------------------------------------------
    # 测试 9：多帧确认
    # --------------------------------------------------------
    print("\n【测试 9】多帧确认（防误识别）")
    os.makedirs("samples/multi", exist_ok=True)
    for i in range(3):
        cv2.imwrite(f"samples/multi/{i}.jpg",
                    make_scene(marker_ids=(6,), seed=i))
    v4 = VisionAPI(ImageFrameSource("samples/multi"), auto_detect_dict=False)
    v4.aruco._load_dictionary("DICT_4X4_50")
    r = v4.aruco.detect_confirmed(v4.frame_source, times=3, interval=0.0)
    check("多帧确认通过", r.get("confirmed"), f"→ id={r['id']} 尝试={r['attempts']}次")

    # --------------------------------------------------------
    # 测试 10：传感器失效（读不到画面）
    # --------------------------------------------------------
    print("\n【测试 10】传感器失效（故障注入）")
    from src.vision import FrameSourceError

    class BrokenSource:
        def read(self):
            raise FrameSourceError("模拟摄像头掉线")
        def close(self):
            pass

    v5 = VisionAPI(BrokenSource(), auto_detect_dict=False)
    r = v5.confirm_grasp()
    check("不抛异常", True, "→ 视觉模块绝不能让状态机崩")
    check("报告传感器故障", not r["ok"] and "frame_error" in r["reason"],
          f"→ {r['reason']}")
    r = v5.detect_line()
    check("循迹也报告故障", not r["ok"] and "frame_error" in r["reason"],
          f"→ {r['reason']}")

    # --------------------------------------------------------
    # 汇总
    # --------------------------------------------------------
    print("\n" + "=" * 62)
    print(f"测试结果：通过 {PASS} 项，失败 {FAIL} 项")
    print("=" * 62)
    if FAIL == 0:
        print("全部通过。测试图已存在 samples/ 目录，可以直接看。")
    return FAIL == 0


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
