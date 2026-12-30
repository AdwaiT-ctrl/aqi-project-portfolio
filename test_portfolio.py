import io
import unittest
from contextlib import redirect_stderr
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import pandas as pd
import requests

import collect_waqi
import module3_models as models


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src"):
                url = urlsplit(value)
                if url.path and not url.scheme:
                    self.paths.append(unquote(url.path))


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / "city_day.csv"
        self.frame = pd.DataFrame(
            {
                "Date": pd.date_range("2019-12-12", periods=30),
                "City": "Test",
                "AQI": [99, 100] * 15,
                **{column: range(30) for column in models.FEATURE_COLUMNS},
            }
        )

    def test_no_substitute_data(self):
        with self.assertRaises(FileNotFoundError):
            models.run_all_models(self.csv)
        self.frame.drop(columns="CO").to_csv(self.csv, index=False)
        with self.assertRaises(ValueError):
            models.load_project_frame(self.csv)

    def test_duplicate_observations(self):
        pd.concat([self.frame] * 2).to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            models.load_project_frame(self.csv)

    def test_split_and_threshold(self):
        self.frame["CO"] = self.frame["CO"].astype(float)
        self.frame.loc[0, "CO"] = float("inf")
        self.frame.to_csv(self.csv, index=False)
        frame, train, test, y, _, results = models.run_all_models(self.csv)
        self.assertEqual(list(y.iloc[:2]), [1, 0])
        self.assertEqual((len(train), len(test)), (19, 10))
        self.assertLess(
            frame.loc[train.index, "Date"].max(), frame.loc[test.index, "Date"].min()
        )
        self.assertEqual(list(train.columns), models.FEATURE_COLUMNS)
        self.assertEqual(len(results), 8)

    def test_no_token_in_errors(self):
        secret = "sensitive-test-value"
        error = io.StringIO()
        with (
            patch.dict("os.environ", WAQI_TOKEN=secret),
            patch.object(collect_waqi, "CITIES", ["test"]),
            patch("collect_waqi.time.sleep"),
            patch("collect_waqi.requests.get", side_effect=requests.Timeout(secret)),
            redirect_stderr(error),
        ):
            self.assertEqual(collect_waqi.main(), 1)
        self.assertNotIn(secret, error.getvalue())

    def test_local_links(self):
        files = {p.name for p in Path(__file__).parent.iterdir() if p.is_file()}
        for page in Path(__file__).parent.glob("*.html"):
            parser = Links()
            parser.feed(page.read_text(encoding="utf-8"))
            for path in parser.paths:
                self.assertIn(path, files, f"{page.name} links to missing {path}")
