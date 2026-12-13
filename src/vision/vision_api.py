"""
VisionAPI —— 视觉模块对外的统一入口。

【对接 C 同学的框架】
C 的 ActionAPI 会这样调用视觉：

    if self.vision.confirm_grasp().get("ok"):
        ...

所以这里**必须**满足两条：
    1. 有 confirm_grasp() 方法
    2. 返回 dict，且一定带 "ok" 字段

【设计约定】
所有方法都返回 dict，绝不抛异常。出错时 ok=False，reason 里写原因。
原因分两类，状态机要区别对待：
    - 任务性失败（如 line_lost、no_marker）  → 重试 / 搜索
    - 传感器故障（frame_error）              → 降级 / 安全停机
"""

import os
import time

import cv2

from . import config
from .frame_source import create_frame_source, FrameSourceError
from .aruco_detector import ArUcoDetector
from .line_detector import LineDetector
from .obstacle_detector import ObstacleDetector, ChargerDetector


class VisionAPI:
    """视觉模块统一接口。"""

    def __init__(self, frame_source=None, logger=None, auto_detect_dict=True):
        """
        frame_source : 画面来源对象。传 None 时按 config 自动创建。
        logger       : C 的 Logger 对象（可选）。有的话会记视觉日志。
        """
        self.logger = logger
        self._owns_source = frame_source is None
        self.frame_source = frame_source or create_frame_source()

        self.aruco = ArUcoDetector()
        self.line = LineDetector()
        self.obstacle = ObstacleDetector()
        self.charger = ChargerDetector()

        self._frame_count = 0
        self._grasp_baseline = None

        if auto_detect_dict and self.aruco.dictionary_name is None:
            self._auto_detect_dictionary()

    # ------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------
    def _read_frame(self):
        """读一帧。失败时抛 FrameSourceError，由各方法自己转成 dict。"""
        _, img, name = self.frame_source.read()
        self._frame_count += 1
        return img, name

    def _auto_detect_dictionary(self):
        """第一次运行时自动探测用哪个 ArUco 字典。"""
        try:
            img, _ = self._read_frame()
        except FrameSourceError:
            return
        name, count = self.aruco.auto_detect_dictionary(img)
        if name and count > 0:
            print(f"[视觉] 自动选定字典 {name}（识别到 {count} 个码）")
        elif name:
            print(f"[视觉] 暂定字典 {name}（当前画面没识别到码）")

    def _log(self, event, result):
        """记视觉日志（如果 C 的 Logger 支持的话）。"""
        if self.logger is None:
            return
        try:
            rec = {
                "ts": round(time.time(), 2),
                "type": "vision",
                "event": event,
                "ok": result.get("ok"),
                "reason": result.get("reason", ""),
            }
            for key in ("id", "role", "offset", "direction", "area_ratio"):
                if key in result:
                    rec[key] = result[key]
            if hasattr(self.logger, "log_vision"):
                self.logger.log_vision(rec)
            elif hasattr(self.logger, "path"):
                import json
                with open(self.logger.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            # 日志失败不能影响主流程
            pass

    def _save_debug(self, img, name):
        if not config.SAVE_DEBUG_IMAGES:
            return
        os.makedirs(config.DEBUG_DIR, exist_ok=True)
        cv2.imwrite(
            os.path.join(config.DEBUG_DIR, f"{name}_{self._frame_count:05d}.jpg"),
            img,
        )

    # ------------------------------------------------------------
    # 1. 抓取确认 —— C 的框架直接调用这个
    # ------------------------------------------------------------
    def begin_grasp_check(self):
        """
        抓取动作开始前调用，存一张基准画面。

        用 "diff" 策略时必须先调这个。
        用默认的 "blob" 策略可以不调。
        """
        try:
            img, _ = self._read_frame()
        except FrameSourceError as e:
            return {"ok": False, "reason": f"frame_error: {e}"}
        self._grasp_baseline = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return {"ok": True, "reason": ""}

    def confirm_grasp(self):
        """
        确认是否抓取成功。

        【这是 C 的 ActionAPI.grab_sample() 调用的方法】
        返回值必须能被 .get("ok") 取到布尔值。

        返回 dict：
            ok          bool  抓取是否成功
            area_ratio  float 夹爪区域里黑色（样本）占比，千分比
            strategy    str   用的哪种判断方式
            reason      str   失败原因
        """
        result = {
            "ok": False,
            "area_ratio": 0.0,
            "strategy": config.GRASP_STRATEGY,
            "reason": "not_checked",
        }

        try:
            img, _ = self._read_frame()
        except FrameSourceError as e:
            result["reason"] = f"frame_error: {e}"
            self._log("confirm_grasp", result)
            return result

        if img is None or img.size == 0:
            result["reason"] = "empty_frame"
            self._log("confirm_grasp", result)
            return result

        h, w = img.shape[:2]
        x0, y0, x1, y1 = config.GRIPPER_ROI
        roi = img[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]

        if roi.size == 0:
            result["reason"] = "empty_roi"
            self._log("confirm_grasp", result)
            return result

        if config.GRASP_STRATEGY == "diff" and self._grasp_baseline is not None:
            # 策略二：和抓取前的画面比较，看夹爪区域变化大不大
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            base_roi = self._grasp_baseline[
                int(h * y0):int(h * y1), int(w * x0):int(w * x1)
            ]
            if base_roi.shape != roi.shape[:2]:
                result["reason"] = "baseline_size_mismatch"
                self._log("confirm_grasp", result)
                return result

            diff = cv2.absdiff(gray[int(h * y0):int(h * y1), int(w * x0):int(w * x1)],
                               base_roi)
            changed = float((diff > 40).sum()) / float(diff.size) * 1000.0
            result["area_ratio"] = round(changed, 2)
            result["ok"] = changed >= config.GRIPPER_MIN_AREA_RATIO
            result["reason"] = "" if result["ok"] else "no_change_in_gripper"
        else:
            # 策略一（默认）：在夹爪区域找黑色方块（样本）
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, config.SAMPLE_V_MAX))
            ratio = float(mask.sum() / 255.0) / float(h * w) * 1000.0
            result["area_ratio"] = round(ratio, 2)
            result["ok"] = ratio >= config.GRIPPER_MIN_AREA_RATIO
            result["reason"] = "" if result["ok"] else "sample_not_in_gripper"

        self._log("confirm_grasp", result)
        return result

    # ------------------------------------------------------------
    # 2. ArUco 码识别
    # ------------------------------------------------------------
    def detect_aruco(self, confirmed=False):
        """
        识别 ArUco 码。

        confirmed=True 时启用多帧确认（更稳，慢一点）。
        """
        try:
            if confirmed:
                result = self.aruco.detect_confirmed(self.frame_source)
            else:
                img, _ = self._read_frame()
                result = self.aruco.detect(img)
        except FrameSourceError as e:
            result = {"ok": False, "id": None, "ids": [], "role": None,
                      "center": None, "area_ratio": 0.0, "size_px": 0.0,
                      "reason": f"frame_error: {e}"}
        self._log("detect_aruco", result)
        return result

    # ------------------------------------------------------------
    # 3. 白线循迹
    # ------------------------------------------------------------
    def detect_line(self):
        """检测白线位置，返回偏移量和转向建议。"""
        try:
            img, _ = self._read_frame()
        except FrameSourceError as e:
            return {
                "ok": False, "x": None, "offset": None, "offset_ratio": None,
                "area_ratio": 0.0, "direction": "straight",
                "lost_frames": self.line.lost_count + 1,
                "search_hint": "sensor_error: 停车检查",
                "reason": f"frame_error: {e}",
            }
        result = self.line.detect(img)
        self._log("detect_line", result)
        return result

    # ------------------------------------------------------------
    # 4. 障碍检测
    # ------------------------------------------------------------
    def detect_obstacle(self):
        """检测前方有没有黄色障碍。"""
        try:
            img, _ = self._read_frame()
        except FrameSourceError as e:
            return {"ok": False, "area_ratio": 0.0, "center": None,
                    "direction": "none", "reason": f"frame_error: {e}"}
        result = self.obstacle.detect(img)
        self._log("detect_obstacle", result)
        return result

    # ------------------------------------------------------------
    # 5. 充电位检测
    # ------------------------------------------------------------
    def detect_charger(self):
        """检测充电位（起点）。"""
        try:
            img, _ = self._read_frame()
        except FrameSourceError as e:
            return {"ok": False, "method": "none", "center": None,
                    "reason": f"frame_error: {e}"}
        aruco_result = self.aruco.detect(img)
        result = self.charger.detect(img, aruco_result)
        self._log("detect_charger", result)
        return result

    # ------------------------------------------------------------
    # 6. 一次性看全（调试用）
    # ------------------------------------------------------------
    def scan_all(self):
        """把一帧画面上所有能看的东西都看一遍，调试和报告截图用。"""
        try:
            img, name = self._read_frame()
        except FrameSourceError as e:
            return {"ok": False, "reason": f"frame_error: {e}"}

        result = {
            "ok": True,
            "source": name,
            "aruco": self.aruco.detect(img),
            "line": self.line.detect(img),
            "obstacle": self.obstacle.detect(img),
        }
        result["charger"] = self.charger.detect(img, result["aruco"])

        if config.SAVE_DEBUG_IMAGES:
            self._save_debug(self.aruco.draw_debug(img, result["aruco"]), "aruco")
        return result

    # ------------------------------------------------------------
    # 收尾
    # ------------------------------------------------------------
    def close(self):
        if self._owns_source and self.frame_source is not None:
            self.frame_source.close()
