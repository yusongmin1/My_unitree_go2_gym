"""Exercise GLFW mapping and input handling with synthetic gamepad samples."""
import unittest
import glfw
import numpy as np
from go2_stand.controls import Controls, Pad

NEUTRAL = (0., 0., 0., 0.)
FULL = (-1., -1., -1., 0.)


class GamepadTest(unittest.TestCase):
    def setUp(self):
        self.c = Controls([.55, .30, .80], .12)
        self.update()

    def update(self, axes=NEUTRAL, buttons=()):
        return self.c.update(Pad("test pad", axes, set(buttons)), set(), .02)

    def test_modes_and_reset(self):
        for button, mode in [(glfw.GAMEPAD_BUTTON_Y, 1), (glfw.GAMEPAD_BUTTON_X, 2),
                             (glfw.GAMEPAD_BUTTON_A, 0), (glfw.GAMEPAD_BUTTON_X, 2)]:
            self.update(buttons=[button])
            self.update()
            self.assertEqual(self.c.mode, mode)
        self.assertTrue(self.update(buttons=[glfw.GAMEPAD_BUTTON_START]))
        self.assertFalse(self.update(buttons=[glfw.GAMEPAD_BUTTON_START]))
        self.assertEqual(self.c.mode, 0)

    def test_axis_direction_and_deadzone(self):
        self.update((.01, .12, -.119, 1.))
        np.testing.assert_array_equal(self.c.velocity, 0)
        for sign in (1, -1):
            for _ in range(12):
                self.update(tuple(sign*x for x in FULL))
            np.testing.assert_allclose(self.c.velocity, sign*self.c.limits)
            self.update()
            np.testing.assert_array_equal(self.c.velocity, 0)

    def test_release_after_stop_or_disconnect(self):
        self.update(FULL, [glfw.GAMEPAD_BUTTON_Y])
        self.assertGreater(self.c.velocity[0], 0.)
        self.update(FULL, [glfw.GAMEPAD_BUTTON_B])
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
        self.c.update(None, {ord(k) for k in "2WDQ"}, .02)
        self.assertEqual(self.c.mode, 2)
        np.testing.assert_allclose(self.c.velocity, [.055, -.03, .08])
        self.c.update(None, {glfw.KEY_SPACE}, .02)
        np.testing.assert_array_equal(self.c.velocity, 0)
        self.assertTrue(self.c.update(None, {glfw.KEY_R}, .02))
        self.assertEqual(self.c.mode, 0)


if __name__ == "__main__":
    unittest.main()
