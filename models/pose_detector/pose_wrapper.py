import cv2
import numpy as np
import mediapipe as mp

class PoseExtractor:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def keypoints(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result.pose_landmarks:
            return np.zeros((33, 3), dtype=np.float32)
        keypoints = np.array(
            [[lm.x, lm.y, lm.visibility] for lm in result.pose_landmarks.landmark],
            dtype=np.float32
        )
        return keypoints
