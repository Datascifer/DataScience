"""Metrics for binary, multiclass and regression tasks."""
import numpy as np
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_score,recall_score,
    f1_score,roc_auc_score,average_precision_score,log_loss,mean_absolute_error,
    mean_squared_error,r2_score)


def classification_scores(y,pred,prob,classes):
    y,pred,prob,classes=np.asarray(y).ravel(),np.asarray(pred).ravel(),np.asarray(prob),np.asarray(classes)
    if prob.shape!=(len(y),len(classes)) or not np.isfinite(prob).all():
        raise ValueError("Invalid class probability matrix")
    result={"accuracy":accuracy_score(y,pred),"balanced_accuracy":balanced_accuracy_score(y,pred),
        "precision_macro":precision_score(y,pred,average="macro",zero_division=0),
        "recall_macro":recall_score(y,pred,average="macro",zero_division=0),
        "f1_macro":f1_score(y,pred,average="macro",zero_division=0),
        "f1_weighted":f1_score(y,pred,average="weighted",zero_division=0),
        "log_loss":log_loss(y,prob,labels=classes)}
    binary=(y[:,None]==classes[None,:]).astype(int)
    if len(classes)==2:
        result.update({"roc_auc":roc_auc_score(binary[:,1],prob[:,1]),
            "average_precision":average_precision_score(binary[:,1],prob[:,1]),
            "brier":float(np.mean((binary[:,1]-prob[:,1])**2))})
    else:
        result.update({"roc_auc":roc_auc_score(y,prob,labels=classes,multi_class="ovr",average="macro"),
            "average_precision":average_precision_score(binary,prob,average="macro"),
            "brier_multiclass":float(np.mean(np.sum((binary-prob)**2,axis=1)))})
    return result


def regression_scores(y,pred):
    return {"mae":mean_absolute_error(y,pred),"rmse":mean_squared_error(y,pred)**.5,
            "r2":r2_score(y,pred)}
