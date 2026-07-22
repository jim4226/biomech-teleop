"""Unit tests for pose -> H1 retargeting with synthetic poses."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biomech_teleop import pose_landmarks as pl  # noqa: E402
from biomech_teleop.pose_landmarks import Landmark  # noqa: E402
from biomech_teleop.retarget import retarget_to_h1  # noqa: E402
from biomech_teleop.models.h1 import H1_JOINT_LIMITS  # noqa: E402


def standing(arm_dir=(0.0, -1.0, 0.0)):
    """A person facing +z. Body frame comes out as x=+left, y=+up, z=+forward.

    ``arm_dir`` sets the direction of BOTH upper arms (world frame), so we can
    place the arms down, forward, or out to the side.
    """
    lm = [Landmark(0.0, 0.0, 0.0, 1.0) for _ in range(33)]
    lm[pl.L_SHOULDER] = Landmark(0.2, 1.4, 0.0, 1.0)
    lm[pl.R_SHOULDER] = Landmark(-0.2, 1.4, 0.0, 1.0)
    lm[pl.L_HIP] = Landmark(0.1, 1.0, 0.0, 1.0)
    lm[pl.R_HIP] = Landmark(-0.1, 1.0, 0.0, 1.0)
    d = arm_dir
    for sh, el, wr in ((pl.L_SHOULDER, pl.L_ELBOW, pl.L_WRIST),
                       (pl.R_SHOULDER, pl.R_ELBOW, pl.R_WRIST)):
        s = lm[sh]
        lm[el] = Landmark(s.x + 0.3 * d[0], s.y + 0.3 * d[1], s.z + 0.3 * d[2], 1.0)
        e = lm[el]
        lm[wr] = Landmark(e.x + 0.3 * d[0], e.y + 0.3 * d[1], e.z + 0.3 * d[2], 1.0)
    return lm


class TestRetarget(unittest.TestCase):
    def test_arms_down_is_neutral(self):
        res = retarget_to_h1(standing((0.0, -1.0, 0.0)))
        self.assertTrue(res.seen["right_arm"] and res.seen["left_arm"])
        for side in ("right", "left"):
            self.assertLess(abs(res.joints[f"{side}_shoulder_pitch_joint"]), 0.05)
            self.assertLess(abs(res.joints[f"{side}_shoulder_roll_joint"]), 0.05)
            self.assertLess(res.joints[f"{side}_elbow_joint"], 0.1)

    def test_arms_forward_gives_negative_pitch(self):
        # reaching forward (+z) should pitch the shoulders to about -pi/2
        res = retarget_to_h1(standing((0.0, 0.0, 1.0)))
        self.assertLess(res.joints["right_shoulder_pitch_joint"], -1.4)
        self.assertLess(res.joints["left_shoulder_pitch_joint"], -1.4)

    def test_all_joints_within_limits(self):
        for d in [(0, -1, 0), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0.3, 0.3, 0.5)]:
            res = retarget_to_h1(standing(d))
            for name, val in res.joints.items():
                lo, hi = H1_JOINT_LIMITS[name]
                self.assertGreaterEqual(val, lo - 1e-9, f"{name} below limit")
                self.assertLessEqual(val, hi + 1e-9, f"{name} above limit")

    def test_mirror_semantics(self):
        # person's LEFT arm out to their left (+x). It should drive the ROBOT's
        # RIGHT arm (mirror). Robot-right roll range is [-3.0, 0.3].
        lm = standing((0.0, -1.0, 0.0))
        s = lm[pl.L_SHOULDER]
        lm[pl.L_ELBOW] = Landmark(s.x + 0.3, s.y, s.z, 1.0)
        lm[pl.L_WRIST] = Landmark(s.x + 0.6, s.y, s.z, 1.0)
        res = retarget_to_h1(lm)
        # robot right shoulder roll should swing strongly negative (arm raised out)
        self.assertLess(res.joints["right_shoulder_roll_joint"], -1.0)

    def test_low_visibility_arm_not_seen(self):
        lm = standing((0.0, 0.0, 1.0))
        lm[pl.R_WRIST] = Landmark(lm[pl.R_WRIST].x, lm[pl.R_WRIST].y, lm[pl.R_WRIST].z, 0.1)
        res = retarget_to_h1(lm)
        # robot LEFT arm is driven by the person's RIGHT arm (mirror); occluded -> not seen
        self.assertFalse(res.seen["left_arm"])


if __name__ == "__main__":
    unittest.main()
