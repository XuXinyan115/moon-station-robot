"""
障碍检测（黄色挡板）与充电位检测。

障碍：场地上那些黄色的大挡板。面积占比超过阈值就认为前方有障碍。
充电位：起点位置。可以用码识别，也可以用颜色特征，看现场情况定。
"""

import cv2
import numpy as np

from . import config


class ObstacleDetector:
    """黄色障碍检测。"""

    def detect(self, img):
        """
        返回 dict：
            ok          bool   是否检测到障碍
            area_ratio  float  黄色占画面面积比（千分比）
            center      tuple  障碍中心 (x, y)
            direction   str    障碍偏左/偏右/正前方
            reason      str    没检测到时的原因
        """
        result = {
            "ok": False,
            "area_ratio": 0.0,
            "center": None,
            "direction": "none",
            "reason": "no_obstacle",
        }

        if img is None or img.size == 0:
            result["reason"] = "empty_frame"
            return result

        h, w = img.shape[:2]

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower = np.array([
            config.OBSTACLE_H_MIN, config.OBSTACLE_S_MIN, config.OBSTACLE_V_MIN
        ], dtype=np.uint8)
        upper = np.array([
            config.OBSTACLE_H_MAX, config.OBSTACLE_S_MAX, config.OBSTACLE_V_MAX
        ], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        area_ratio = float(mask.sum() / 255.0) / float(h * w) * 1000.0
        result["area_ratio"] = round(area_ratio, 2)

        if area_ratio < config.OBSTACLE_MIN_AREA_RATIO:
            result["reason"] = "below_threshold"
            return result

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            result["reason"] = "no_contour"
            return result

        biggest = max(contours, key=cv2.contourArea)
        moments = cv2.moments(biggest)
        if moments["m00"] == 0:
            result["reason"] = "zero_area"
            return result

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        offset_ratio = (cx - w / 2.0) / (w / 2.0)
        if offset_ratio < -0.15:
            direction = "left"
        elif offset_ratio > 0.15:
            direction = "right"
        else:
            direction = "front"

        result.update({
            "ok": True,
            "center": (round(cx, 1), round(cy, 1)),
            "direction": direction,
            "reason": "",
        })
        return result

    def draw_debug(self, img, result):
        out = img.copy()
        if result.get("ok"):
            cx, cy = result["center"]
            cv2.circle(out, (int(cx), int(cy)), 10, (0, 0, 255), 2)
            cv2.putText(out, f"OBSTACLE {result['direction']} {result['area_ratio']}‰",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(out, f"clear ({result['area_ratio']}‰)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return out


class ChargerDetector:
    """
    充电位检测。

    两种方式，按现场情况选：
      1. 用 ArUco 码（config.CHARGER_MARKER_ID 不为 None 时）
      2. 用颜色特征（起点地面颜色）
    """

    def detect(self, img, aruco_result=None):
        """
        返回 dict：
            ok       bool  是否检测到充电位
            method   str   "aruco" / "color" / "none"
            center   tuple 充电位中心
            reason   str
        """
        result = {
            "ok": False,
            "method": "none",
            "center": None,
            "reason": "not_detected",
        }

        if img is None or img.size == 0:
            result["reason"] = "empty_frame"
            return result

        h, w = img.shape[:2]

        # 方式一：靠码
        if (config.CHARGER_MARKER_ID is not None
                and aruco_result is not None
                and aruco_result.get("ok")
                and aruco_result.get("id") == config.CHARGER_MARKER_ID):
            result.update({
                "ok": True,
                "method": "aruco",
                "center": aruco_result.get("center"),
                "reason": "",
            })
            return result

        # 方式二：靠颜色
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower = np.array(config.CHARGER_HSV_LOW, dtype=np.uint8)
        upper = np.array(config.CHARGER_HSV_HIGH, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        area_ratio = float(mask.sum() / 255.0) / float(h * w) * 1000.0
        if area_ratio < config.CHARGER_MIN_AREA_RATIO:
            result["reason"] = f"color_below_threshold:{area_ratio:.1f}"
            return result

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            result["reason"] = "no_contour"
            return result

        biggest = max(contours, key=cv2.contourArea)
        moments = cv2.moments(biggest)
        if moments["m00"] == 0:
            result["reason"] = "zero_area"
            return result

        result.update({
            "ok": True,
            "method": "color",
            "center": (round(moments["m10"] / moments["m00"], 1),
                       round(moments["m01"] / moments["m00"], 1)),
            "reason": "",
        })
        return result
