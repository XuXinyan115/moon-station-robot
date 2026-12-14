"""
视觉模块（B 同学负责）。

对外只需要用 VisionAPI：

    from src.vision import VisionAPI
    vision = VisionAPI()
    print(vision.detect_aruco())
    print(vision.detect_line())
"""

from .vision_api import VisionAPI
from .frame_source import (
    create_frame_source,
    ImageFrameSource,
    CameraFrameSource,
    ScreenFrameSource,
    FrameSourceError,
)
from .aruco_detector import ArUcoDetector
from .line_detector import LineDetector
from .obstacle_detector import ObstacleDetector, ChargerDetector

__all__ = [
    "VisionAPI",
    "create_frame_source",
    "ImageFrameSource",
    "CameraFrameSource",
    "ScreenFrameSource",
    "FrameSourceError",
    "ArUcoDetector",
    "LineDetector",
    "ObstacleDetector",
    "ChargerDetector",
]
