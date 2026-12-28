"""Classifiers grouped by statistical, distance, kernel and tree families."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB,ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from machine_learning.supervised.ensemble import ensemble_models


def classifier_models(scenario="linear",boosters=True,seed=44):
    models={"dummy":DummyClassifier(strategy="prior"),
            "logistic":LogisticRegression(max_iter=2000,random_state=seed),
            "lda":LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto"),
            "qda":QuadraticDiscriminantAnalysis(reg_param=.15),
            "gaussian_nb":GaussianNB(),
            "knn":KNeighborsClassifier(n_neighbors=5),
            "linear_svm":SVC(kernel="linear",probability=True,random_state=seed),
            "rbf_svm":SVC(kernel="rbf",probability=True,random_state=seed),
            "decision_tree":DecisionTreeClassifier(max_depth=5,random_state=seed)}
    if scenario=="count_features":
        models.update({"multinomial_nb":MultinomialNB(),"bernoulli_nb":BernoulliNB(binarize=0),
                       "complement_nb":ComplementNB()})
    models.update(ensemble_models("classification",boosters,seed))
    return models
