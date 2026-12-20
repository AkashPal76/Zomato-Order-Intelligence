"""Leakage, feature-availability and evaluation-separation tests.

Run with ``python -m unittest tests.test_leakage``. The model tests need the
saved pipelines in ``models/`` and the split files in ``data/``.
"""

import json
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_schema import TARGETS, check_features, known_at
from src.features import CAT, NUM, RestaurantFeatures, build_features, make_pipeline


def sample(n=400):
    return pd.read_csv("data/train.csv").head(n)


def poison(df):
    """Replace every outcome column with values unrelated to the order."""
    bad = df.copy()
    rng = np.random.default_rng(0)
    bad["delivery_time_min"] = rng.uniform(-1e6, 1e6, len(bad))
    bad["cancelled"] = 1 - bad["cancelled"]
    bad["refund_issued"] = rng.integers(0, 2, len(bad))
    return bad


class FeatureSchema(unittest.TestCase):
    def test_every_input_is_declared_and_known_at_checkout(self):
        self.assertTrue(check_features(NUM + CAT))

    def test_outcome_columns_are_rejected(self):
        for column in TARGETS:
            with self.assertRaises(ValueError):
                check_features([column])

    def test_undeclared_feature_is_rejected(self):
        with self.assertRaises(KeyError):
            known_at("minutes_late")

    def test_model_inputs_exclude_targets_and_identifiers(self):
        for column in TARGETS | {"order_id", "customer_id"}:
            self.assertNotIn(column, NUM + CAT)


class Leakage(unittest.TestCase):
    def test_build_features_ignores_outcomes(self):
        df = sample()
        freq = df.restaurant_id.value_counts().to_dict()
        pd.testing.assert_frame_equal(
            build_features(df, freq), build_features(poison(df), freq)
        )

    def test_build_features_runs_without_outcome_columns(self):
        df = sample().drop(columns=list(TARGETS))
        out = build_features(df, df.restaurant_id.value_counts().to_dict())
        self.assertEqual(list(out.columns), NUM + CAT)

    def test_restaurant_frequency_learned_from_fit_rows_only(self):
        df = sample()
        fit, held = df.iloc[:300], df.iloc[300:]
        step = RestaurantFeatures().fit(fit)
        self.assertEqual(step.freq_counts_, fit.restaurant_id.value_counts().to_dict())
        expected = held.restaurant_id.map(fit.restaurant_id.value_counts()).fillna(0)
        np.testing.assert_array_equal(
            step.transform(held).restaurant_frequency.to_numpy(), expected.to_numpy()
        )

    def test_preprocessing_ignores_outcomes(self):
        from sklearn.linear_model import LinearRegression

        df = sample()
        pre = make_pipeline(LinearRegression(), None)[:-1]
        a = pre.fit(df).transform(df)
        b = pre.fit(poison(df)).transform(poison(df))
        np.testing.assert_array_equal(a, b)

    def test_saved_pipelines_ignore_outcomes(self):
        from src.artifacts import load_pipeline

        df = pd.read_csv("data/test.csv").head(200)
        for name in ["eta", "cancel"]:
            pipe = load_pipeline(Path(f"models/{name}_pipeline.joblib"))
            self.assertIsInstance(pipe[0], RestaurantFeatures, name)
            predict = pipe.predict_proba if name == "cancel" else pipe.predict
            np.testing.assert_array_equal(predict(df), predict(poison(df)))


def normalise(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tuning_questions():
    """Every support question used to choose thresholds, phrases or prompts."""
    from scripts.partD_evaluate import ATTACKS, BENIGN

    questions = [g["question"] for g in read("data/golden_set.json")]
    questions += read("data/oos_questions.json") + ATTACKS + BENIGN
    questions += [q for _, q in read("tests/support_holdout.json")]
    return {normalise(q) for q in questions}


def blind_questions():
    """Frozen evaluation questions that must never be used for tuning."""
    extended = read("tests/support_extended_eval.json")
    sets = {
        "extended": [q for _, q in extended["policy"]] + extended["out_of_scope"],
    }
    blind = Path("data/human_blind_eval.json")
    if blind.exists():
        sets["human_blind"] = [row["question"] for row in read(blind)]
    return sets


class EvaluationSeparation(unittest.TestCase):
    def test_frozen_sets_do_not_overlap_tuning_data(self):
        tuning = tuning_questions()
        for name, questions in blind_questions().items():
            overlap = sorted({normalise(q) for q in questions} & tuning)
            self.assertEqual(overlap, [], name)

    def test_frozen_sets_have_no_duplicates(self):
        for name, questions in blind_questions().items():
            keys = [normalise(q) for q in questions]
            self.assertEqual(len(keys), len(set(keys)), name)

    def test_extended_labels_name_real_policies(self):
        policies = {p["doc_id"] for p in read("data/help_center.json")}
        labels = {doc for doc, _ in read("tests/support_extended_eval.json")["policy"]}
        self.assertLessEqual(labels, policies)
        self.assertEqual(labels, policies, "every policy has extended questions")


if __name__ == "__main__":
    unittest.main()
