"""Static per-speaker VTD grid in extract_vtd: synthetic-mask tests.

Run from the repository root: python -m unittest discover tests
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import extract_vtd as ev  # noqa: E402

H = W = 104
T = 60
PALATE_BOTTOM = 34  # last palate row; its airway edge is at y = 34.5
N = 5


def clip(seed, dx=0, dy=0):
    """Face-left toy tract: flat palate, velum stub, vertical pharyngeal wall, and a
    tongue block whose top moves. The palate's airway edge flickers by 1 px in 30%
    of frames. Returns (regions, tongue_top (T,))."""
    rng = np.random.default_rng(seed)
    z = lambda: np.zeros((T, H, W), bool)  # noqa: E731
    palate, velum, wall, tongue, lower = z(), z(), z(), z(), z()
    top = 38 + (2 + 2 * np.sin(np.arange(T) / 5.0)).round().astype(int)
    for t in range(T):
        flick = int(rng.random() < 0.3)
        palate[t, 30 : PALATE_BOTTOM + 1 + flick, 20:60] = True
        velum[t, 33:37, 58:66] = True
        wall[t, 25:80, 74:79] = True
        tongue[t, top[t] : 76, 30:69] = True
        lower[t, 44:76, 20:30] = True
    regions = {
        "upper lip - palate": palate,
        "velum": velum,
        "pharyngeal wall": wall,
        "tongue": tongue,
        "lower lip - jaw": lower,
    }
    regions = {k: np.roll(m, (dy, dx), axis=(1, 2)) for k, m in regions.items()}
    return regions, top


class StaticGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.tops = {}
        for name, seed, dx, dy in (("a", 0, 0, 0), ("b", 1, 0, 0), ("c", 2, 3, 2)):
            regions, cls.tops[name] = clip(seed, dx, dy)
            np.savez(d / f"{name}.npz", **regions)
        cls.files = sorted(d.glob("*.npz"))
        cls.ref = ev.build_speaker_reference(cls.files, N)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def measure(self, name):
        regions, n = ev._load_regions(Path(self.tmp.name) / f"{name}.npz")
        return ev.measure_static(regions, n, self.ref, np.zeros(n, bool))

    def palate_lines(self):
        """Gridlines that are near-vertical and sit under the flat palate."""
        O, Nn = self.ref["O"], self.ref["N"]
        return np.flatnonzero((np.abs(Nn[:, 1]) > 0.98) & (O[:, 0] > 34) & (O[:, 0] < 54))

    def test_clip_shift_is_recovered(self):
        s = self.ref["shifts"]
        rel = np.subtract(s["c"], s["a"])  # clip c was moved by (+3, +2)
        np.testing.assert_allclose(rel, (-3.0, -2.0), atol=0.3)

    def test_vtd_matches_known_gap_despite_flicker(self):
        lines = self.palate_lines()
        self.assertGreater(len(lines), 0)
        for name in ("a", "c"):
            vtd, _, _, valid, _ = self.measure(name)
            gap = self.tops[name] - (PALATE_BOTTOM + 1)  # edge-to-edge, px
            cos = np.abs(self.ref["N"][lines, 1])  # line tilt lengthens the path
            err = vtd[:, lines] * cos[None, :] - gap[:, None]
            # the tongue top steps 1 px; the 3-frame median may lag one step
            self.assertLess(np.median(np.abs(err)), 0.25)
            self.assertLess(np.abs(err).max(), 1.3)
            self.assertTrue(valid[:, lines].all())

    def test_points_stay_on_fixed_gridlines(self):
        _, roof, floor, _, head = self.measure("a")
        O, Nn = self.ref["O"][None] - head[:, None, :], self.ref["N"]
        for pts in (roof, floor):
            d = pts - O
            perp = d[..., 0] * Nn[None, :, 1] - d[..., 1] * Nn[None, :, 0]
            self.assertLess(np.abs(perp).max(), 1e-3)

    def test_lip_aperture_is_closest_mask_distance(self):
        """Palate block ends at row 34, lower-lip block starts at row 44: 9 px gap.
        Closing the lips (lower block raised to touch) must read 0."""
        vtd, _, _, valid, _ = self.measure("a")
        self.assertTrue(valid[:, 0].all())
        # 1 px less on flicker frames; the closest pair sits on the blocks' corners,
        # which the 0.7 px blur rounds off by ~0.25 px each.
        np.testing.assert_allclose(vtd[:, 0], 9.0, atol=0.7)
        regions, n = ev._load_regions(Path(self.tmp.name) / "a.npz")
        regions[ev.LOWER_LIP_SUB][:, PALATE_BOTTOM + 1 : 44, 20:30] = True
        closed = ev.measure_static(regions, n, self.ref, np.zeros(n, bool))[0]
        self.assertLess(closed[:, 0].max(), 0.3)

    def test_rigid_roof_ignores_flicker(self):
        _, roof, _, _, _ = self.measure("a")
        lines = self.palate_lines()  # 1-px flicker in 30% of frames: raw sd ~0.46 px
        self.assertLess(roof[:, lines, 1].std(0).max(), 0.23)  # less than half of raw

    def test_roof_follows_slow_head_lift(self):
        """Whole head drifts up 4 px over the clip: the gap must stay correct."""
        regions, top = clip(3)
        lift = np.linspace(0, 4, T).round().astype(int)
        regions = {
            sub: np.stack([np.roll(m[t], -lift[t], axis=0) for t in range(T)])
            for sub in ev.REGION_SUBS
            for k, m in regions.items()
            if sub in k
        }
        vtd, _, _, _, head = ev.measure_static(regions, T, self.ref, np.zeros(T, bool))
        lines = self.palate_lines()
        gap = top - (PALATE_BOTTOM + 1)
        err = vtd[:, lines] * np.abs(self.ref["N"][lines, 1])[None, :] - gap[:, None]
        self.assertLess(np.median(np.abs(err)), 0.3)
        self.assertGreater(head[-1, 1] - head[0, 1], 3.0)


if __name__ == "__main__":
    unittest.main()
