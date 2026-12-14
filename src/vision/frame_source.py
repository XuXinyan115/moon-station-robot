"""
画面来源：把"图像从哪来"这件事单独封装。

为什么单独拆出来：
  你现在的画面是在乐聚软件里看到的，但 Python 拿不到软件内部的图像。
  所以提供三种来源，等你现场条件具备时切换即可，识别代码一行都不用改。

    image  —— 读本地图片（离线测试，先用这个跑通逻辑）
    camera —— 读摄像头或视频流（电脑能直接看到机器人摄像头时用）
    screen —— 截取屏幕上"视觉回传"窗口（画面只在软件里时用）
"""

import os
import glob
import time

import cv2
import numpy as np

from . import config


class FrameSourceError(Exception):
    """画面拿不到时抛出。状态机应该捕获它并进入"传感器失效"处理。"""


# ============================================================
# 1. 读本地图片
# ============================================================
class ImageFrameSource:
    """
    读一张图片，或按文件名顺序轮播一个文件夹里的所有图片。

    用法：
        src = ImageFrameSource("samples")        # 文件夹
        src = ImageFrameSource("samples/1.jpg")  # 单张
    """

    def __init__(self, path):
        self.path = path
        self.files = []
        self.index = 0
        self._last_name = None

        if os.path.isdir(path):
            exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
            for ext in exts:
                self.files.extend(glob.glob(os.path.join(path, ext)))
            self.files.sort()
            if not self.files:
                raise FrameSourceError(f"文件夹里没有图片: {path}")
        elif os.path.isfile(path):
            self.files = [path]
        else:
            raise FrameSourceError(f"路径不存在: {path}")

    def read(self):
        """返回 (是否成功, 图像, 来源名称)"""
        path = self.files[self.index % len(self.files)]
        img = cv2.imread(path)
        if img is None:
            raise FrameSourceError(f"图片读不出来: {path}")
        self._last_name = os.path.basename(path)
        self.index += 1
        return True, img, self._last_name

    def reset(self):
        self.index = 0

    def close(self):
        pass


# ============================================================
# 2. 读摄像头 / 视频流
# ============================================================
class CameraFrameSource:
    """
    用 OpenCV 读摄像头。

    index 可以是数字（0、1…）或视频流地址字符串。
    """

    def __init__(self, index=0, width=None, height=None):
        self.index = index
        self.cap = None
        self.width = width
        self.height = height
        self._open()

    def _open(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise FrameSourceError(f"摄像头打不开: {self.index}")
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        ok, img = self.cap.read()
        if not ok or img is None:
            # 试着重连一次；再不行就报错，让上层进"传感器失效"分支
            self.close()
            time.sleep(0.2)
            self._open()
            ok, img = self.cap.read()
            if not ok or img is None:
                raise FrameSourceError("摄像头读不到画面")
        return True, img, f"camera:{self.index}"

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# ============================================================
# 3. 截屏
# ============================================================
class ScreenFrameSource:
    """
    截取屏幕上的一块区域（也就是"视觉回传"窗口的画面）。

    region = (左, 上, 宽, 高)，单位像素。
    依赖 mss（推荐）或 Pillow，两者都没有时给出明确提示。
    """

    def __init__(self, region=(0, 0, 640, 480)):
        self.region = region
        self._backend = None
        self._sct = None
        self._init_backend()

    def _init_backend(self):
        try:
            import mss
            self._backend = "mss"
            self._sct = mss.mss()
            return
        except ImportError:
            pass
        try:
            from PIL import ImageGrab
            self._backend = "pillow"
            self._grab = ImageGrab
            return
        except ImportError:
            pass
        raise FrameSourceError(
            "截屏需要安装 mss 或 Pillow：\n"
            "    pip install mss\n"
            "或改用 camera / image 画面来源。"
        )

    def read(self):
        left, top, width, height = self.region
        if self._backend == "mss":
            monitor = {
                "left": left, "top": top,
                "width": width, "height": height,
            }
            shot = self._sct.grab(monitor)
            img = np.array(shot)
            # mss 给的是 BGRA，转成 OpenCV 用的 BGR
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        else:
            shot = self._grab.grab(bbox=(left, top, left + width, top + height))
            img = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
        return True, img, "screen"

    def close(self):
        if self._sct is not None:
            self._sct.close()
            self._sct = None


# ============================================================
# 工厂函数
# ============================================================
def create_frame_source(source_type=None, **kwargs):
    """
    按 config 里的设置创建画面来源。

    不想改 config 时，可以在这里直接传参数：
        create_frame_source("image", path="my_photos")
    """
    source_type = source_type or config.FRAME_SOURCE_TYPE

    if source_type == "image":
        path = kwargs.get("path", config.IMAGE_PATH)
        return ImageFrameSource(path)

    if source_type == "camera":
        index = kwargs.get("index", config.CAMERA_INDEX)
        return CameraFrameSource(index, kwargs.get("width"), kwargs.get("height"))

    if source_type == "screen":
        region = kwargs.get("region", config.SCREEN_REGION)
        return ScreenFrameSource(region)

    raise FrameSourceError(f"不认识的画面来源类型: {source_type}")
