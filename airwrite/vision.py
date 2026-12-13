from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Hand:
    points: np.ndarray  # 21 x 2, full-frame normalized
    side: str
    score: float
    world_points: np.ndarray | None = None  # MediaPipe metric 3-D; gesture angles only


def choose_owner(hands: list[Hand], target, config, demo=False, aspect=1.0):
    expected_side = "Left" if config["runtime"]["mirror_input"] else "Right"
    candidates = [h for h in hands if h.side == expected_side and h.score >= 0.75]
    if demo:
        return candidates[0] if len(candidates) == 1 else None
    if target.right_wrist is None:
        return None
    x0, y0, x1, y1 = target.bbox
    scale = math.hypot((x1-x0)*aspect, y1-y0)
    ranked = []
    for h in candidates:
        delta = h.points[0] - np.asarray(target.right_wrist)
        d = math.hypot(delta[0]*aspect, delta[1]) / max(scale, 1e-6)
        if d <= config["runtime"]["owner_wrist_radius"]:
            ranked.append((d, h))
    ranked.sort(key=lambda item: item[0])
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < config["runtime"]["owner_ambiguity_margin"]:
        return None
    return ranked[0][1]


def gesture(hand: Hand, aspect=1.0):
    world=hand.world_points
    if (world is not None and np.shape(world)==(21,3) and np.isfinite(world).all()
        and np.linalg.norm(world[0]-world[9])>1e-5):
        p=world.copy()
    else:
        p = hand.points.copy()
        p[:, 0] *= aspect

    def angle(a, b, c):
        u, v = a-b, c-b
        denom = np.linalg.norm(u)*np.linalg.norm(v)
        if denom < 1e-8:
            return 0.0
        return math.degrees(math.acos(float(np.clip(np.dot(u, v)/denom, -1, 1))))

    palm = np.linalg.norm(p[0]-p[9])
    if palm < 1e-5:
        return "OTHER"
    extended, curled = [], []
    for mcp in (5, 9, 13, 17):
        a = angle(p[mcp], p[mcp+1], p[mcp+2])
        tip=np.linalg.norm(p[mcp+3]-p[0]);pip=np.linalg.norm(p[mcp+1]-p[0])
        length=sum(np.linalg.norm(p[j+1]-p[j]) for j in range(mcp,mcp+3))
        reach=np.linalg.norm(p[mcp+3]-p[mcp])/max(length,1e-8)
        # World-joint angles can fluctuate around 150 degrees even for a visibly
        # open palm. A nearly straight bone chain reaching away from the wrist
        # supplies independent extension evidence; folded fingers stay near it.
        straight=((a>150 and tip>pip*1.03) or (reach>.90 and tip>pip*1.12))
        extended.append(straight)
        # Uncertain/partly flexed is not the same as a closed finger. This avoids
        # turning an almost-open palm into FINISH or V when an angle fluctuates.
        curled.append(not straight and (tip<pip*1.05 or (a<130 and reach<.80)))
    # A fist often brings thumb and index close together too. Check the four
    # curled fingers before pinch, otherwise finish can become unreachable.
    if all(curled):
        return "FINISH"
    if np.linalg.norm(p[4]-p[8]) / palm < 0.30:
        return "PEN_UP"
    if all(extended):
        return "OPEN"
    if all(extended[:2]) and all(curled[2:]):
        return "CANCEL"
    if extended[0] and not any(extended[1:]):
        return "DRAW"
    return "OTHER"


class HandDetector:
    def __init__(self, model_path):
        import mediapipe as mp
        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=4, min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6, min_tracking_confidence=0.6)
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.timestamp = -1

    def detect(self, frame, bbox, captured_at):
        import cv2
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = bbox
        # Keep a little context for hands near the body box edge.
        dx, dy = (x1-x0)*0.15, (y1-y0)*0.10
        left, top = max(0, int((x0-dx)*width)), max(0, int((y0-dy)*height))
        right, bottom = min(width, int((x1+dx)*width)), min(height, int((y1+dy)*height))
        if right <= left or bottom <= top:
            return []
        rgb = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        timestamp = max(self.timestamp+1, int(captured_at*1000))
        self.timestamp = timestamp
        result = self.detector.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), timestamp)
        hands = []
        for index,(landmarks, sides) in enumerate(zip(result.hand_landmarks, result.handedness)):
            if not sides:
                continue
            points = np.array([((p.x*(right-left)+left)/width,
                                (p.y*(bottom-top)+top)/height) for p in landmarks])
            if np.isfinite(points).all():
                world=None
                worlds=getattr(result,'hand_world_landmarks',None)
                if worlds and index<len(worlds):
                    candidate=np.array([(p.x,p.y,p.z) for p in worlds[index]])
                    if candidate.shape==(21,3) and np.isfinite(candidate).all():world=candidate
                hands.append(Hand(points, sides[0].category_name, sides[0].score,world))
        return hands

    def close(self):
        self.detector.close()
