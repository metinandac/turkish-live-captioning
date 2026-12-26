"""Diart ortamında gerçek eşleyicide dikdörtgen matris regresyonu."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("diart"), "Yalnızca .venv-diart içinde çalışır")
class DiartMappingTests(unittest.TestCase):
    def test_three_local_channels_need_at_least_three_global_slots(self):
        from turkce_altyazi.diarization import quiet_model_output
        with quiet_model_output():
            from diart.mapping import SpeakerMapBuilder
        broken = SpeakerMapBuilder.hard_map(shape=(3, 2), assignments=[(2, 0)], maximize=False)
        self.assertEqual(broken.to_dict(), {})
        for targets in (3, 20):
            mapping = SpeakerMapBuilder.hard_map(shape=(3, targets), assignments=[(2, 0)], maximize=False)
            self.assertEqual(mapping.to_dict(), {2: 0})


if __name__ == "__main__":
    unittest.main()
