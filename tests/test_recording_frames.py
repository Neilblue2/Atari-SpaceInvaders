import unittest

import numpy as np

from scripts.environment import make_env


class RecordingFrameTests(unittest.TestCase):
    def test_capture_preserves_all_frames_skipped_by_policy_observation(self) -> None:
        frames: list[np.ndarray] = []
        env = make_env(0, render_mode="rgb_array", raw_frame_callback=frames.append)
        try:
            env.reset(seed=0)
            frames.clear()
            env.step(0)

            self.assertEqual(len(frames), 4)
            self.assertTrue(all(frame.shape == (210, 160, 3) for frame in frames))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
