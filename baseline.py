import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from features import engineer

def baseline():
    return Pipeline([
        ('ratios', FunctionTransformer(engineer, validate=False)),
        ('log', FunctionTransformer(np.log1p, validate=False)),
        ('median', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
        ('classifier', LogisticRegression(C=0.3, max_iter=1500, random_state=42))
    ])
