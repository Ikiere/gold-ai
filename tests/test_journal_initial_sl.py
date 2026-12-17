import os
import unittest

from bot.journal import TradeJournal


class TestInitialStopPersistence(unittest.TestCase):
    def setUp(self):
        self.db_path = "data/test_initial_sl.db"
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        self.journal = TradeJournal(self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_stop_updates_do_not_replace_original_risk(self):
        self.journal.record_entry(
            ticket=101,
            symbol="XAUUSDm",
            action="BUY",
            volume=0.01,
            entry_price=2650.0,
            sl=2648.0,
            tp=2654.0,
        )

        self.journal.update_sl(101, 2650.35)

        self.assertEqual(self.journal.get_initial_sl(101), 2648.0)

        self.journal.record_exit(101, 2651.0, 1.0, "TEST")
        with self.journal._get_connection() as conn:
            row = conn.execute("SELECT initial_sl, sl FROM trades WHERE ticket = 101").fetchone()
        self.assertEqual(row["initial_sl"], 2648.0)
        self.assertEqual(row["sl"], 2650.35)


if __name__ == "__main__":
    unittest.main()
