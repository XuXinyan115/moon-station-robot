"""
白线（虚线）循迹。

基于你现场标定的结果：Vmin=138。
  现场实测：138 时地面全黑、白线清晰；100 时地面全白（不可用）。

【虚线的特别处理】
你们的线是虚线，机器人会周期性"丢线"。这里做两件事：
  1. 丢线时如实返回 ok=False 和原因，由 A 的状态机决定怎么办
  2. 保留"上一次看到线"的位置，丢线时给出建议搜索方向
     （这样状态机可以做"小幅搜索"而不是原地死等）
"""

import cv2
import numpy as np

from . import config


class LineDetector:
    """白线检测器。"""

    def __init__(self):
        self.last_offset = None      # 上一次看到线时的偏移量
        self.lost_count = 0          # 连续丢了几帧

    def detect(self, img):
        """
        检测画面里的白线。

        返回 dict：
            ok          bool   有没有看到线
            x           int    线中心的像素 X 坐标
            offset      float  线相对画面中心的偏移（像素）。
                                负数=线偏左，正数=线偏右，0=正对
            offset_ratio float 偏移占画面宽度的比例（-1~1），跨分辨率通用
            area_ratio  float  白线占画面面积比（千分比）
            direction   str    "left" / "right" / "straight"，建议转向
            lost_frames int    连续丢了几帧
            search_hint str    丢线时给的搜索建议
            reason      str    丢线原因
        """
        result = {
            "ok": False,
            "x": None,
            "offset": None,
            "offset_ratio": None,
            "area_ratio": 0.0,
            "direction": "straight",
            "lost_frames": self.lost_count,
            "search_hint": "",
            "reason": "no_line",
        }

        if img is None or img.size == 0:
            result["reason"] = "empty_frame"
            return result

        h, w = img.shape[:2]

        # 只看画面下部（机器人脚边），避开远处的 ArUco 码白边
        y0 = int(h * config.LINE_ROI_TOP)
        y1 = int(h * config.LINE_ROI_BOTTOM)
        roi = img[y0:y1, :]
        if roi.size == 0:
            result["reason"] = "empty_roi"
            return result

        # 按标定值做阈值：亮度 >= 138 才算白线
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower = np.array([
            config.LINE_H_MIN, config.LINE_S_MIN, config.LINE_V_MIN
        ], dtype=np.uint8)
        upper = np.array([
            config.LINE_H_MAX, config.LINE_S_MAX, config.LINE_V_MAX
        ], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        # 【关键】形态学开运算：去掉散碎的噪点。
        # 现场标定的 Vmin=138 离地面亮度（约 136）很近，
        # 摄像头噪点会让地面随机冒出一些"假白点"，
        # 不滤掉的话会被当成线，导致机器人乱转。
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 面积占比（千分比，和乐聚软件的读数口径一致）
        area_ratio = float(mask.sum() / 255.0) / float(h * w) * 1000.0
        result["area_ratio"] = round(area_ratio, 2)

        if area_ratio < config.LINE_MIN_AREA_RATIO:
            self.lost_count += 1
            result["lost_frames"] = self.lost_count
            result["reason"] = "line_lost"
            result["search_hint"] = self._make_search_hint()
            return result

        # 找轮廓，筛掉形状不对的（ArUco 白边、反光斑）
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        valid = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < config.LINE_MIN_BLOB_AREA:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / float(bh) if bh > 0 else 0
            if not (config.LINE_MIN_ASPECT <= aspect <= config.LINE_MAX_ASPECT):
                continue
            valid.append((area, bx + bw / 2.0))

        if not valid:
            self.lost_count += 1
            result["lost_frames"] = self.lost_count
            result["reason"] = "no_valid_blob"
            result["search_hint"] = self._make_search_hint()
            return result

        # 取最大的那块作为主线
        valid.sort(key=lambda t: t[0], reverse=True)
        line_x = valid[0][1]

        center_x = w / 2.0
        offset = line_x - center_x
        offset_ratio = offset / center_x

        # 建议转向（阈值 5% 画面宽度，避免抖动）
        if offset_ratio < -0.05:
            direction = "left"
        elif offset_ratio > 0.05:
            direction = "right"
        else:
            direction = "straight"

        self.last_offset = offset_ratio
        self.lost_count = 0

        result.update({
            "ok": True,
            "x": int(line_x),
            "offset": round(offset, 1),
            "offset_ratio": round(offset_ratio, 3),
            "direction": direction,
            "lost_frames": 0,
            "reason": "",
        })
        return result

    def _make_search_hint(self):
        """
        丢线时给状态机的建议。

        虚线场景下，丢线最常见的原因是"正好压在两段线之间的缝上"，
        这时原地等一下或往前走一点就能重新看到。
        """
        if self.lost_count <= 2:
            # 刚丢线：多半是压到缝了，往前走一点即可
            return "gap: 往前走一小步"
        if self.last_offset is not None:
            # 丢了一会儿：按上次线的方向小幅搜索
            side = "left" if self.last_offset < 0 else "right"
            return f"search: 向{side}小幅转动搜索"
        return "search: 原地小幅左右搜索"

    def reset(self):
        """换场地或重新开始时调用，清空历史状态。"""
        self.last_offset = None
        self.lost_count = 0

    def draw_debug(self, img, result):
        """把检测结果画到图上。"""
        out = img.copy()
        h, w = out.shape[:2]

        y0 = int(h * config.LINE_ROI_TOP)
        cv2.line(out, (0, y0), (w, y0), (255, 255, 0), 1)
        cv2.line(out, (w // 2, y0), (w // 2, h), (0, 255, 255), 1)

        if result.get("ok"):
            x = result["x"]
            cv2.circle(out, (x, (y0 + h) // 2), 8, (0, 255, 0), 2)
            cv2.putText(out, f"offset={result['offset']} dir={result['direction']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(out, f"LOST({result['lost_frames']}): {result['reason']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if result.get("search_hint"):
                cv2.putText(out, result["search_hint"], (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        return out
