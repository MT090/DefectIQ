import pandas as pd
import numpy as np

reference = pd.read_csv('evidence/logistic.csv').rename(columns={'val_AP':'validation_AP','val_AUC':'validation_AUC'})
actual = pd.read_csv('results/baseline.csv')
assert list(actual.fold) == list(reference.fold) == list(range(5))
np.testing.assert_allclose(actual[reference.columns], reference, atol=0.001, rtol=0)
print('All five folds agree within 0.001')
