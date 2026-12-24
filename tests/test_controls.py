"""Exercise gamepad/keyboard mapping and speed gears with synthetic samples."""
import unittest
import numpy as np
from go2_stand.controls import Controls, Pad

NEUTRAL = (0., 0., 0.)
FULL = (-1., -1., -1.)


class GamepadTest(unittest.TestCase):
    def setUp(self):
        self.c = Controls([.55, .30, .80], .12, gears=(.5, 1.))
        self.update()

    def update(self, axes=NEUTRAL, buttons=(), keys=()):
        return self.c.update(Pad("test pad", axes, set(buttons)), set(keys), .02)

    def test_modes_and_reset(self):
        for button, mode in [(3, 1), (2, 2), (0, 0), (2, 2)]:
            self.update(buttons=[button])
            self.update()
            self.assertEqual(self.c.mode, mode)
        self.assertTrue(self.update(buttons=[7]))
        self.assertFalse(self.update(buttons=[7]))
        self.assertEqual(self.c.mode, 0)
        for key, mode in [("1", 1), ("2", 2), ("0", 0)]:
            self.update(keys=[key])
            self.update()
            self.assertEqual(self.c.mode, mode)
        self.assertTrue(self.update(keys=["r"]))
        self.assertEqual(self.c.mode, 0)

    def test_axis_direction_and_deadzone(self):
        self.update((.01, .12, -.119))
        np.testing.assert_array_equal(self.c.velocity, 0)
        for sign in (1, -1):
            for _ in range(12):
                self.update(tuple(sign * x for x in FULL))
            np.testing.assert_allclose(self.c.velocity, sign * self.c.limits)
            self.update()
            np.testing.assert_array_equal(self.c.velocity, 0)

    def test_mode_limits(self):
        from go2_stand.motion import MODE_SPEED
        self.c = Controls(MODE_SPEED, .12, gears=(.5, 1.))
        self.update()
        for _ in range(12):
            self.update(FULL)
        np.testing.assert_allclose(self.c.velocity, MODE_SPEED[0])
        self.update(FULL, [3])
        np.testing.assert_allclose(self.c.velocity, MODE_SPEED[1])
        self.assertEqual(self.c.velocity[1], 0.)

    def test_release_after_stop_or_disconnect(self):
        self.update(FULL, [3])
        self.assertGreater(self.c.velocity[0], 0.)
        self.update(FULL, [1])
        self.update(FULL)
        np.testing.assert_array_equal(self.c.velocity, 0)
        self.update()
        self.update(FULL)
        self.assertGreater(self.c.velocity[0], 0.)
        self.c.update(None, set(), .02)
        np.testing.assert_array_equal(self.c.velocity, 0)
        self.assertEqual(self.c.mode, 1)
        self.update(FULL)
        np.testing.assert_array_equal(self.c.velocity, 0)
        self.update()
        self.update(FULL)
        self.assertGreater(self.c.velocity[0], 0.)

    def test_keyboard(self):
        self.c.update(None, set(), .02)
        self.c.update(None, {"2", "w", "d", "q"}, .02)
        self.assertEqual(self.c.mode, 2)
        np.testing.assert_allclose(self.c.velocity, [.055, -.03, .08])
        self.c.update(None, {" "}, .02)
        np.testing.assert_array_equal(self.c.velocity, 0)
        self.assertTrue(self.c.update(None, {"r"}, .02))
        self.assertEqual(self.c.mode, 0)

    def test_gears(self):
        for _ in range(12):
            self.update(FULL)
        np.testing.assert_allclose(self.c.velocity, self.c.limits)
        self.update(FULL, [4])
        self.update(FULL)
        np.testing.assert_allclose(self.c.velocity, [.275, .30, .80])
        self.update(FULL, keys=["]"])
        for _ in range(12):
            self.update(FULL)
        np.testing.assert_allclose(self.c.velocity, self.c.limits)


if __name__ == "__main__":
    unittest.main()
