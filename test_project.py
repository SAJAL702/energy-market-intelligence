import os
import tempfile
import unittest
from io import StringIO
from unittest.mock import patch

import pandas as pd
from market import demo, clean, forecast, simulate, MODELS
from pipeline import run, load


class Tests(unittest.TestCase):
    def setUp(self):
        self.raw = demo().iloc[:960]
        self.df, _ = clean(self.raw)

    def test_checks(self):
        _, q = clean(pd.concat([self.raw, self.raw.tail(1)]))
        self.assertEqual(q["duplicates_removed"], 1)
        for bad in [self.raw.drop(12), self.raw.assign(wind_mw=-1),
                    pd.concat([self.raw, self.raw.tail(1).assign(price=99)])]:
            with self.assertRaises(ValueError):
                clean(bad)

    def test_no_lookahead(self):
        a, _ = forecast(self.df, "Ridge", 1)
        other = self.df.copy()
        other.iloc[-24:] += 100
        b, _ = forecast(other, "Ridge", 1)
        pd.testing.assert_frame_equal(a.filter(like="_forecast").head(24),
                                      b.filter(like="_forecast").head(24))

    def test_all_models(self):
        for model in MODELS:
            with self.subTest(model=model):
                result, scores = forecast(self.df, model, 1)
                self.assertEqual(len(result), 48)
                self.assertEqual(result.price.isna().sum(), 24)
                self.assertGreaterEqual(scores["price"]["MAE"], 0)

    def test_settlement(self):
        frame = pd.DataFrame(dict(price=[8,9,20],price_baseline=[10]*3,price_forecast=[20,0,16]))
        book = simulate(frame)
        self.assertEqual(book.net.tolist(), [-3,0,0])
        self.assertEqual(book.drawdown.min(), -3)
        self.assertEqual(simulate(frame, strategy="Flat").net.sum(), 0)

    def test_upload_and_atomicity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DATABASE_URL="",
                ENERGY_DB=tmp+"/test.sqlite", OLLAMA_MODEL=""):
            buf = StringIO(self.raw.to_csv(index=False))
            buf.name = "market.csv"
            run(buf, days=1)
            with self.assertRaises(ValueError):
                run(StringIO("bad\n1"))
            df, result, m = load()
            self.assertEqual(len(df), 960)
            self.assertEqual(m["source"], "market.csv")
            self.assertEqual(len(result), 48)


if __name__ == "__main__":
    unittest.main()

