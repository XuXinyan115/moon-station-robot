"""
ArUco 码识别。

这是 B 同学视觉任务的核心。专门针对现场三个问题做了处理：

  1. 月尘 / 污损  —— 码被泥印、划痕盖住一部分，对比度下降
                     → 用 CLAHE 增强对比度，并且在"原图 + 增强图"上都试一遍
  2. 反光         —— 码表面反光导致局部过曝
                     → 识别前做轻度降噪 + 自适应阈值兜底
  3. 误识别       —— 偶尔把别的东西当成码
                     → 连续多帧确认同一个 ID 才算（对应文档"需多次确认"）

返回格式统一是 dict，并且一定带 "ok" 字段——
这是为了和 C 同学的 ActionAPI 契约保持一致（他那边用 .get("ok") 判断）。
"""

import time

import cv2
import numpy as np

from . import config


# 常见字典，按"小码优先"排列（你们的码看起来是 4x4 或 5x5）
CANDIDATE_DICTS = [
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_4X4_1000",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_5X5_1000",
    "DICT_6X6_50",
    "DICT_6X6_250",
    "DICT_7X7_50",
    "DICT_ARUCO_ORIGINAL",
]


class ArUcoDetector:
    """ArUco 码识别器。"""

    def __init__(self, dictionary_name=None, use_clahe=None, try_both=None):
        self.dictionary_name = dictionary_name or config.ARUCO_DICTIONARY
        self.use_clahe = config.ARUCO_USE_CLAHE if use_clahe is None else use_clahe
        self.try_both = config.ARUCO_TRY_BOTH if try_both is None else try_both

        self._detector = None
        self._dictionary = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # 多帧确认用的状态
        self._history = []

        if self.dictionary_name:
            self._load_dictionary(self.dictionary_name)

    # ------------------------------------------------------------
    # 字典加载（兼容 OpenCV 新旧两种接口）
    # ------------------------------------------------------------
    def _load_dictionary(self, name):
        aruco = cv2.aruco
        dict_id = getattr(aruco, name, None)
        if dict_id is None:
            raise ValueError(f"OpenCV 里没有这个字典: {name}")

        self._dictionary = aruco.getPredefinedDictionary(dict_id)

        # OpenCV >= 4.7 用 ArucoDetector；更早的版本用 DetectorParameters_create
        if hasattr(aruco, "ArucoDetector"):
            params = aruco.DetectorParameters()
            self._detector = aruco.ArucoDetector(self._dictionary, params)
            self._new_api = True
        else:
            self._params = aruco.DetectorParameters_create()
            self._new_api = False

        self.dictionary_name = name
        return name

    def _detect_raw(self, gray):
        """在灰度图上跑一次识别，返回 (corners, ids, rejected)。"""
        if self._detector is None and not hasattr(self, "_params"):
            return None, None, None
        if self._new_api:
            corners, ids, rejected = self._detector.detectMarkers(gray)
        else:
            corners, ids, rejected = cv2.aruco.detectMarkers(
                gray, self._dictionary, parameters=self._params
            )
        return corners, ids, rejected

    @staticmethod
    def _measure_glare(img):
        """
        估计画面里的反光程度。

        反光的特点是"又亮又白"（V 很高、S 很低）。
        返回 (过曝占比‰, 最大过曝连通块面积)。
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        overexposed = cv2.inRange(hsv, (0, 0, 250), (180, 40, 255))
        ratio = float(overexposed.sum() / 255.0) / float(img.shape[0] * img.shape[1]) * 1000.0

        contours, _ = cv2.findContours(
            overexposed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        biggest = max((cv2.contourArea(c) for c in contours), default=0.0)
        return ratio, biggest

    # ------------------------------------------------------------
    # 预处理：抗月尘 / 抗反光
    # ------------------------------------------------------------
    def _preprocess(self, img):
        """
        返回若干张待识别的灰度图（原始 + 各种增强）。

        多试几种是为了抗干扰：某一种处理把码毁了，另一种可能正好救回来。
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        variants = [gray]

        if self.use_clahe:
            # ① CLAHE：把局部对比度拉回来，月尘盖住的码也能分出黑白
            variants.append(self._clahe.apply(gray))

            if self.try_both:
                # ② 先降噪再增强：抑制反光造成的噪点
                denoised = cv2.GaussianBlur(gray, (3, 3), 0)
                variants.append(self._clahe.apply(denoised))

                # ③ 自适应阈值：专门对付反光。
                #    反光会让码的局部过曝、黑白边界糊掉，
                #    自适应阈值按局部亮度二值化，能把边界重新切出来
                adaptive = cv2.adaptiveThreshold(
                    denoised, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 21, 4,
                )
                variants.append(adaptive)

        return variants

    # ------------------------------------------------------------
    # 自动探测字典
    # ------------------------------------------------------------
    def auto_detect_dictionary(self, img):
        """
        挨个试常见字典，返回识别出码最多的那个。

        第一次拿到现场画面时调一次，把结果填进 config.ARUCO_DICTIONARY。
        之后就不用再探测了（省时间）。
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)

        best_name, best_count = None, 0
        for name in CANDIDATE_DICTS:
            try:
                self._load_dictionary(name)
            except (ValueError, AttributeError):
                continue
            count = 0
            for variant in (gray, enhanced):
                _, ids, _ = self._detect_raw(variant)
                if ids is not None:
                    count = max(count, len(ids))
            if count > best_count:
                best_name, best_count = name, count

        if best_name is not None:
            self._load_dictionary(best_name)
        return best_name, best_count

    # ------------------------------------------------------------
    # 主接口：识别一帧
    # ------------------------------------------------------------
    def detect(self, img):
        """
        识别一帧画面里的所有 ArUco 码。

        返回 dict：
            ok          bool   是否识别到至少一个码
            id          int    面积最大的那个码的编号（没识别到为 None）
            ids         list   所有识别到的码号
            role        str    这个码对应的任务点名称
            center      tuple  码中心像素坐标 (x, y)
            area_ratio  float  码占画面面积比（千分比）
            size_px     float  码的边长（像素），可用来粗略判断远近
            reason      str    没识别到时的原因
        """
        result = {
            "ok": False,
            "id": None,
            "ids": [],
            "role": None,
            "center": None,
            "area_ratio": 0.0,
            "size_px": 0.0,
            "reason": "no_marker",
        }

        if img is None or img.size == 0:
            result["reason"] = "empty_frame"
            return result

        h, w = img.shape[:2]
        frame_area = float(h * w)

        best = None
        all_ids = []
        rejected_count = 0

        for variant in self._preprocess(img):
            corners, ids, rejected = self._detect_raw(variant)
            if rejected is not None:
                rejected_count = max(rejected_count, len(rejected))
            if ids is None or len(ids) == 0:
                continue

            for corner, marker_id in zip(corners, ids.flatten()):
                marker_id = int(marker_id)
                if marker_id not in all_ids:
                    all_ids.append(marker_id)

                pts = corner.reshape(4, 2)
                # 中心点
                cx = float(pts[:, 0].mean())
                cy = float(pts[:, 1].mean())
                # 面积（鞋带公式）
                area = float(cv2.contourArea(pts))
                area_ratio = area / frame_area * 1000.0
                # 边长（四条边的平均）
                side = float(np.mean([
                    np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)
                ]))

                # 太小的多半是误识别，丢掉
                if area_ratio < config.ARUCO_MIN_AREA_RATIO:
                    continue

                if best is None or area > best["area"]:
                    best = {
                        "id": marker_id,
                        "center": (cx, cy),
                        "area": area,
                        "area_ratio": area_ratio,
                        "size_px": side,
                    }

            # 原图已经识别到，就不用再试增强图了（省时间）
            if best is not None and not self.try_both:
                break

        if best is None:
            result["ids"] = all_ids
            if all_ids:
                result["reason"] = "marker_too_small"
            else:
                # 没识别到码时，判断一下是不是被反光毁掉了。
                # 这两种情况状态机的处理方式完全不同：
                #   no_marker    → 这里本来就没码，继续走
                #   glare_damage → 码在这儿但看不清了，退一点 / 换个角度重试
                glare_ratio, glare_blob = self._measure_glare(img)
                if rejected_count > 0 and glare_blob > config.GLARE_BLOB_THRESHOLD:
                    result["reason"] = "glare_damage"
                    result["glare_blob_px"] = round(glare_blob, 1)
                    result["hint"] = "疑似反光毁损：后退或换角度重试"
                else:
                    result["reason"] = "no_marker"
            return result

        result.update({
            "ok": True,
            "id": best["id"],
            "ids": all_ids,
            "role": config.MARKER_ROLES.get(best["id"], f"未知码{best['id']}"),
            "center": best["center"],
            "area_ratio": round(best["area_ratio"], 2),
            "size_px": round(best["size_px"], 1),
            "reason": "",
        })
        return result

    # ------------------------------------------------------------
    # 多帧确认
    # ------------------------------------------------------------
    def detect_confirmed(self, frame_source, times=None, interval=None):
        """
        连续多帧识别同一个 ID 才算确认。

        对应任务文档里的"识别不准确需多次确认"，也是防止误触发的关键。

        返回 dict，字段同 detect()，另外多两个：
            attempts   int  一共试了几帧
            confirmed  bool 是否通过多帧确认
        """
        times = times or config.ARUCO_CONFIRM_TIMES
        interval = config.ARUCO_CONFIRM_INTERVAL if interval is None else interval

        self._history = []
        attempts = 0

        for i in range(times):
            attempts += 1
            _, img, _ = frame_source.read()
            res = self.detect(img)
            self._history.append(res["id"])

            if i < times - 1:
                time.sleep(interval)

        # 统计出现次数最多的 ID
        valid = [x for x in self._history if x is not None]
        if not valid:
            out = self.detect(img)  # 再取一次详情
            out.update({"attempts": attempts, "confirmed": False,
                        "reason": "no_marker_in_all_frames"})
            return out

        most_common = max(set(valid), key=valid.count)
        count = valid.count(most_common)

        # 必须每一帧都认出同一个码，才算确认
        confirmed = (count == times)

        out = self.detect(img)
        out["attempts"] = attempts
        out["confirmed"] = confirmed
        if not confirmed:
            out["reason"] = f"id_unstable:{self._history}"
        return out

    # ------------------------------------------------------------
    # 调试：把识别结果画到图上
    # ------------------------------------------------------------
    def draw_debug(self, img, result):
        """把识别结果画到图上，方便你肉眼确认识别得对不对。"""
        out = img.copy()
        h, w = out.shape[:2]

        if result.get("ok"):
            cx, cy = result["center"]
            cv2.circle(out, (int(cx), int(cy)), 8, (0, 255, 0), 2)
            label = f"ID={result['id']} {result.get('role', '')}"
            cv2.putText(out, label, (int(cx) - 40, int(cy) - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(out, f"no marker: {result.get('reason', '')}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(out, f"dict={self.dictionary_name}", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return out
