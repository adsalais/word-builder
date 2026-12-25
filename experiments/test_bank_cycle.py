import unittest
import numpy as np
from bank_cycle import BankCycle, resistance
from migration import history
from test_migration import Valley
from flood_series import series


class Feedback(unittest.TestCase):
    def test_selective_retention_and_armoring(self):
        self.assertLess(resistance(0.5, 0.2, 0.0, 0.0), 0.5)
        self.assertGreater(resistance(0.5, 0.0, 0.2, 0.0), 0.5)
        self.assertGreater(resistance(0.5, 0.0, 0.0, 0.4), 0.5)
        w = Valley()
        p = w.reaches.original(0, 65)
        hard = np.full(len(p), 0.5)
        bank = BankCycle(p, hard)
        export_f = export_g = 0.0
        for shift in (3.0, -4.0, 5.0, -2.0, 0.0):
            offset = shift * np.sin(np.linspace(0, np.pi, len(p)))
            record, residual = bank.advance(offset, np.zeros(len(p)), 1.0)
            export_f += record["fine_export_m3"]
            export_g += record["gravel_export_m3"]
            self.assertAlmostEqual(
                record["cut_m3"], record["deposited_m3"] + record["export_m3"], places=7
            )
            fresh = (bank.exposed * bank.area).sum()
            self.assertAlmostEqual(0.5 * fresh, record["fine_m3"] + export_f, places=7)
            self.assertAlmostEqual(
                0.5 * fresh, record["gravel_m3"] + export_g, places=7
            )
            self.assertTrue((bank.gravel >= 0).all() and (bank.fine >= 0).all())
            self.assertLessEqual(residual.max(), 1e-10)
        self.assertGreater(export_f, export_g)
        self.assertGreater(record["reworked_m3"], 0)

    def test_feedback_starts_after_first_flood(self):
        w = Valley()
        p = w.reaches.original(0, 65)
        a = history(w, p, feedback=True)[1]
        b = history(w, p, feedback=False)[1]
        np.testing.assert_array_equal(a[1][2], b[1][2])
        self.assertGreater(abs(a[-1][2] - b[-1][2]).max(), 0.01)
        short = history(w, p, floods=(0.7, 1.35))[1]
        np.testing.assert_array_equal(a[2][2], short[2][2])

    def test_hillslope_carry(self):
        w = Valley()
        records = []
        for rec, (_, _, _, state), sl, _ in series(
            w, 768, 32, center=(62080, 63040), stop=3
        ):
            records.append(rec)
            self.assertTrue(np.all(state["alluvium"] >= state["gravel"] - 1e-14))
        self.assertEqual(records[0]["mean_hardness_change"], 0.0)
        self.assertGreater(records[1]["mean_hardness_change"], 0.0)
        self.assertGreater(records[-1]["gravel"], 0.0)
