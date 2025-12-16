#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import numpy as np
import cv2
from math import radians


class UnifiedLimoControl:
    def __init__(self):
        rospy.init_node("unified_limo_control_node")

        # Subscribers & Publisher
        rospy.Subscriber("/scan", LaserScan, self.lidar_callback)
        rospy.Subscriber("/usb_cam/image_raw", Image, self.camera_callback, queue_size=1)
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=3)

        # Tools
        self.bridge = CvBridge()
        self.cmd = Twist()

        # State
        self.state = "LKAS"
        self.lane_detected = False
        self.obstacle_detected = False
        self.lidar_data = []

        # ===== 주행 파라미터 =====
        self.forward_speed = 0.12
        self.search_spin_speed = 0.25
        self.k_angle = 0.010          # 조향 게인
        self.scan_dist = 0.25         # 장애물 감지 거리 (m)

        self.current_lin = 0.0
        self.current_ang = 0.0

        rospy.loginfo("✅ UnifiedLimoControl (EDGE + LIDAR) started")

    # --------------------------------------------------
    # LiDAR
    # --------------------------------------------------
    def lidar_callback(self, msg: LaserScan):
        self.lidar_data = msg.ranges
        mid = len(self.lidar_data) // 2
        front = self.lidar_data[mid - 10: mid + 10]

        self.obstacle_detected = any(
            0 < d < self.scan_dist for d in front
        )

    # --------------------------------------------------
    # Camera Callback
    # --------------------------------------------------
    def camera_callback(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.detect_lane_edge(img)
        except Exception as e:
            rospy.logwarn_throttle(1.0, f"camera error: {e}")
            self.lane_detected = False

    # --------------------------------------------------
    # Lane Detection (EDGE + OTSU 방식)
    # --------------------------------------------------
    def detect_lane_edge(self, img):
        h, w, _ = img.shape
        center = w / 2.0

        # ROI (하단 50%)
        roi = img[int(h * 0.5):, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # OTSU 이진화 (검은 트랙 강조)
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 노이즈 제거
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 열별 검은 픽셀 수
        mask = (binary > 0)
        col_sum = np.sum(mask, axis=0)
        max_val = int(np.max(col_sum)) if col_sum.size > 0 else 0

        dark_min_pixels = 5
        if max_val < dark_min_pixels:
            # 라인 못 찾음 → 회전 탐색
            self.lane_detected = False
            self.current_lin = 0.0
            self.current_ang = self.search_spin_speed
            rospy.loginfo_throttle(1.0, "[LANE] not detected → spin")
            return

        # 유효 열 선택
        threshold_val = max(dark_min_pixels, int(max_val * 0.3))
        candidates = np.where(col_sum >= threshold_val)[0]

        if candidates.size == 0:
            self.lane_detected = False
            self.current_lin = 0.0
            self.current_ang = self.search_spin_speed
            return

        # 트랙 중심 계산
        x = np.arange(len(col_sum))
        track_center_x = float(
            np.sum(x[candidates] * col_sum[candidates]) /
            np.sum(col_sum[candidates])
        )

        offset = track_center_x - center
        ang = -self.k_angle * offset
        ang = np.clip(ang, -0.8, 0.8)

        self.current_lin = self.forward_speed
        self.current_ang = ang
        self.lane_detected = True

        rospy.loginfo_throttle(
            0.3,
            f"[LANE] cx={track_center_x:.1f} off={offset:.1f} w={ang:.3f}"
        )

    # --------------------------------------------------
    # Main Loop
    # --------------------------------------------------
    def spin(self):
        rate = rospy.Rate(20)
        while not rospy.is_shutdown():

            # 장애물 우선
            if self.obstacle_detected:
                self.current_lin = 0.0
                self.current_ang = 0.3
                rospy.loginfo_throttle(1.0, "[OBS] detected → turn")

            self.cmd.linear.x = self.current_lin
            self.cmd.angular.z = self.current_ang
            self.cmd_pub.publish(self.cmd)

            rate.sleep()


if __name__ == "__main__":
    node = UnifiedLimoControl()
    try:
        node.spin()
    except rospy.ROSInterruptException:
        pass
