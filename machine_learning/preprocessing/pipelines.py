"""Fit imputation, scaling and one-hot encoding strictly inside model pipelines."""
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, SelectFromModel, RFE
from sklearn.linear_model import LogisticRegression, Lasso, Ridge


def preprocessing(count_features=False, interactions=False):
    if count_features:
        # Count-based NB expects nonnegative counts, not centered features.
        return SimpleImputer(strategy="constant",fill_value=0,keep_empty_features=True)
    numeric=[("impute",SimpleImputer(strategy="median",keep_empty_features=True))]
    if interactions:
        numeric.append(("interactions",PolynomialFeatures(2,interaction_only=True,include_bias=False)))
    numeric.append(("scale",StandardScaler()))
    categorical=Pipeline([
        ("impute",SimpleImputer(strategy="constant",fill_value="__missing__",keep_empty_features=True)),
        ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric",Pipeline(numeric),make_column_selector(dtype_include=np.number)),
        ("categorical",categorical,make_column_selector(dtype_exclude=np.number)),
    ],verbose_feature_names_out=True).set_output(transform="pandas")


def model_pipeline(estimator, task, count_features=False, interactions=False,
                   selection=None, sampling=None, k=5):
    if count_features and (interactions or selection or sampling):
        raise ValueError("Count-based templates use unscaled count columns")
    steps=[("preprocess",preprocessing(count_features,interactions))]
    if selection=="univariate":
        steps.append(("select",SelectKBest(f_classif if task=="classification" else f_regression,k=k)))
    elif selection=="l1":
        if task=="classification":
            # sklearn 1.8 changes the default l1_ratio from None to 0.
            # Keep compatibility with earlier releases without deprecated penalty usage.
            penalty={"penalty":"l1"} if LogisticRegression().get_params()["l1_ratio"] is None else {"l1_ratio":1.0}
            estimator_l1=LogisticRegression(solver="saga",C=.2,max_iter=3000,random_state=44,**penalty)
        else:
            estimator_l1=Lasso(alpha=.05,max_iter=10000)
        steps.append(("select",SelectFromModel(estimator_l1,threshold=1e-8)))
    elif selection=="rfe":
        linear=LogisticRegression(max_iter=2000) if task=="classification" else Ridge()
        steps.append(("select",RFE(linear,n_features_to_select=k)))
    elif selection is not None:
        raise ValueError("Unknown feature selection method")
    if sampling is not None:
        if task!="classification": raise ValueError("Resampling requires classification")
        from imblearn.pipeline import Pipeline as SamplingPipeline
        from imblearn.over_sampling import SMOTE
        from imblearn.under_sampling import RandomUnderSampler
        sampler={"smote":SMOTE(random_state=44,k_neighbors=3),"undersample":RandomUnderSampler(random_state=44)}
        if sampling not in sampler: raise ValueError("Unknown sampler")
        steps.append(("resample",sampler[sampling]))
        return SamplingPipeline([*steps,("model",estimator)])
    return Pipeline([*steps,("model",estimator)])
