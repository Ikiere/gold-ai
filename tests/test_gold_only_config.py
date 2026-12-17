import unittest

from bot.backtest import Backtester
from config import Config


class TestGoldOnlyConfig(unittest.TestCase):
    def test_non_gold_symbols_are_filtered(self):
        cfg = Config(symbols_raw="XAUUSDm,GBPJPYm,GOLD")
        self.assertEqual(cfg.symbols, ["XAUUSDm", "GOLD"])

    def test_gold_alias_uses_gold_profile(self):
        cfg = Config()
        self.assertEqual(cfg.get_symbol_profile("GOLDm"), cfg.get_symbol_profile("XAUUSDm"))

    def test_backtester_refuses_non_gold(self):
        with self.assertRaises(ValueError):
            Backtester(cfg=Config(), initial_balance=10.0, use_db=False).run("GBPJPYm")


if __name__ == "__main__":
    unittest.main()
