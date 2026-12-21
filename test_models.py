import unittest

import numpy as np
import pandas as pd

from baseline import loc_baseline
from run import compare


class ModelTests(unittest.TestCase):
    def test_loc_ignores_other_metrics_and_uses_training_mean(self):
        x = pd.DataFrame({'loc': [1, 2, 6, np.nan], 'complexity': [2, 3, 4, 5]})
        model = loc_baseline().fit(x, [0, 0, 1, 1])
        changed = x.assign(complexity=999, loc=x['loc'].fillna(3))
        np.testing.assert_allclose(model.predict_proba(x), model.predict_proba(changed))
        self.assertEqual(model.named_steps['classifier'].n_features_in_, 1)

    def test_comparison_rejects_labels_and_identifiers(self):
        for field in ['id', 'profile', 'target', 'defects']:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Predictors'):
                compare(pd.DataFrame(), ['loc', field])
