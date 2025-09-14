import os
import pandas as pd
import csv
import matplotlib.pyplot as plt
import sklearn.metrics as metrics
from os import path
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, confusion_matrix
from types import SimpleNamespace
from sklearn.base import BaseEstimator, ClassifierMixin
from imblearn.pipeline import Pipeline
from imblearn.ensemble import EasyEnsembleClassifier
from sklearn.tree import DecisionTreeClassifier
import numpy as np

# A simple container for estimator tags.
class TagContainer:
    pass


# Helper container to hold tags with attribute access.
class TagWrapper:
    def __init__(self, tags):
        self.__dict__.update(tags)


class FrozenEstimator(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator):
        self.estimator = estimator
        self._estimator_type = "classifier"  # ensures it's treated as a classifier

    def fit(self, X, y=None):
        # Do nothing; assume estimator is already fitted.
        return self

    def predict(self, X):
        return self.estimator.predict(X)

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)

    def decision_function(self, X):
        if hasattr(self.estimator, "decision_function"):
            return self.estimator.decision_function(X)
        else:
            # For binary classification, fallback:
            return self.estimator.predict_proba(X)[:, 1]

    @property
    def classes_(self):
        return self.estimator.classes_

    def __sklearn_tags__(self):
        # Return a SimpleNamespace with the necessary attributes.
        return SimpleNamespace(estimator_type="classifier",
                               requires_fit=False,
                               input_tags=SimpleNamespace(sparse=False))


# Calculate performance measurements between predicted y_prob values and ground truth y_test values.
def getPerformanceMeasurements(y_test, y_prob, in_thresh):
    if in_thresh == -1:
        cm = confusion_matrix(y_test, y_prob >= 0.5)
    else:
        cm = confusion_matrix(y_test, y_prob >= in_thresh)

    TP = cm[1][1]
    FN = cm[1][0]
    FP = cm[0][1]
    TN = cm[0][0]

    if (TP + FP) == 0 or (TP + FN) == 0 or ((TN + FP) == 0) or (TN + FN) == 0:
        PR = 0
        mcc = 0
    else:
        PR = TP / (TP + FP)
        mcc = ((TP * TN) - (FP * FN)) / (np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))

    RE = TP / (TP + FN)
    SP = TN / (TN + FP)
    acc = (TP + TN) / (TP + FP + FN + TN)
    F05 = getFScore(0.5, PR, RE)
    F1 = getFScore(1, PR, RE)
    F2 = getFScore(2, PR, RE)

    return PR, RE, SP, F1, F2, acc, mcc, cm, TP, FP, TN, FN


# Perform z-score normalization for a given athlete id.
def normalize2(row, mean_df, std_df, athlete_id):
    mu = mean_df.loc[athlete_id]
    su = std_df.loc[athlete_id]
    z = (row - mu) / su
    return z


# Calculate the means and standard deviations of all healthy events per athlete.
def getMeanStd(data):
    mean = data[data['injury'] == 0].groupby('Athlete ID').mean()
    std = data[data['injury'] == 0].groupby('Athlete ID').std()
    std.replace(to_replace=0.0, value=0.01, inplace=True)
    return mean, std


# Calculate the F-score for a given beta value.
def getFScore(beta, PR, RE):
    if PR == 0 and RE == 0:
        return 0
    else:
        return (1 + (beta * beta)) * (PR * RE) / ((beta * beta * PR) + RE)


# Calculate required statistical results.
def getStats(y_test, y_pred, y_prob, in_thresh, show):
    auc = roc_auc_score(y_test, y_prob)

    fpr = np.linspace(0, 1, 101)
    fpr_org, tpr_org, threshold = metrics.roc_curve(y_test, y_prob)
    tpr = np.interp(fpr, fpr_org, tpr_org)

    if not in_thresh:
        n_thresh = len(threshold)
        prlist = np.zeros(n_thresh)
        relist = np.zeros(n_thresh)
        acclist = np.zeros(n_thresh)
        mcclist = np.zeros(n_thresh)
        F2list = np.zeros(n_thresh)
        F1list = np.zeros(n_thresh)
        SPlist = np.zeros(n_thresh)
        for th in np.arange(n_thresh):
            prlist[th], relist[th], SPlist[th], F1list[th], F2list[th], acclist[th], mcclist[
                th], cm, TP, FP, TN, FN = getPerformanceMeasurements(y_test, y_prob, threshold[th])

        idx = np.argmin(np.abs(np.array(relist) - np.array(SPlist)))
        best_test_thresh = threshold[idx]

        PR, RE, SP, F1, F2, acc, mcc, cm, TP, FP, TN, FN = getPerformanceMeasurements(y_test, y_prob, best_test_thresh)
        stats = {"thresh": best_test_thresh, "auc": auc, "fpr": fpr, "tpr": tpr, "cm": cm}
    else:
        PR, RE, SP, F1, F2, acc, mcc, cm, TP, FP, TN, FN = getPerformanceMeasurements(y_test, y_prob, in_thresh)
        stats = {"thresh": in_thresh, "auc": auc, "fpr": fpr, "tpr": tpr, "cm": cm}

    return stats


def loadData(approach):
    df = pd.read_excel("day_approach_maskedID_timeseries.xlsx")

    if approach == 'day2':
        # ensure Date is datetime, sort by athlete/date
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values(['Athlete ID', 'Date']).reset_index(drop=True)

        # the ten day-0 base metrics
        base_cols = [
            'nr. sessions', 'total km', 'km Z3-4', 'km Z5-T1-T2', 'km sprinting',
            'strength training', 'hours alternative', 'perceived exertion',
            'perceived trainingSuccess', 'perceived recovery'
        ]

        # for each window, groupby Athlete and rolling on Date
        for w in (3, 5, 7):
            rolled = (
                df
                .groupby('Athlete ID')
                .rolling(f'{w}D', on='Date')[base_cols]
                .agg(['sum', 'mean'])
            )
            # flatten MultiIndex names => e.g. "total km_sum_3d"
            rolled.columns = [
                f"{col}_{stat}_{w}d"
                for col, stat in rolled.columns
            ]
            # rolling preserves the same index as the original df
            rolled = rolled.reset_index(drop=True)

            # append these new cols side-by-side, keeping ALL originals
            df = pd.concat([df, rolled], axis=1)

    if approach == 'day3':
        # ensure Date is datetime, sort by athlete/date
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values(['Athlete ID', 'Date']).reset_index(drop=True)

        # the ten day-0 base metrics
        base_cols = [
            'nr. sessions', 'total km', 'km Z3-4', 'km Z5-T1-T2', 'km sprinting',
            'strength training', 'hours alternative', 'perceived exertion',
            'perceived trainingSuccess', 'perceived recovery'
        ]

        # for each window, groupby Athlete and rolling on Date
        for w in (3, 5, 7):
            rolled = (
                df
                .groupby('Athlete ID')
                .rolling(f'{w}D', on='Date')[base_cols]
                .agg(['sum', 'mean'])
            )
            # flatten MultiIndex names ==> e.g. "total km_sum_3d"
            rolled.columns = [f"{col}_{stat}_{w}d" for col, stat in rolled.columns]
            rolled = rolled.reset_index(drop=True)
            df = pd.concat([df, rolled], axis=1)

        # now add workload‐ratio features: 3d/7d and 5d/7d for each base metric
        eps = 1e-6
        for col in base_cols:
            sum3 = f"{col}_sum_3d"
            sum5 = f"{col}_sum_5d"
            sum7 = f"{col}_sum_7d"

            # guard against division by zero via a tiny epsilon
            df[f"{col}_ratio_3d_7d"] = df[sum3] / (df[sum7] + eps)
            df[f"{col}_ratio_5d_7d"] = df[sum5] / (df[sum7] + eps)

    return df
def getOptimalThreshold(y_true, y_prob):
    thresholds = np.linspace(0, 1, 101)
    best_f1 = 0
    best_thresh = 0.5
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        f1 = metrics.f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return best_thresh, best_f1
# Train an XGBoost model with the given training data and calibrate with X_val.
# After your imports, define FrozenEstimator as above.

from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.tree import DecisionTreeClassifier

def trainModelBalancedBagging(params, dftrain, X_val, mean, std, calibrate):
    # Extract labels
    y_train = np.array(dftrain['injury']).astype(int)
    y_val = np.array(X_val['injury']).astype(int)

    # Drop non-feature columns
    data_train = dftrain.drop(columns=['injury', 'Date'])
    data_val = X_val.drop(columns=['injury', 'Date'])

    # Apply athlete-specific normalization
    data_train = data_train.apply(lambda x: normalize2(x, mean, std, x['Athlete ID']), axis=1)
    data_val = data_val.apply(lambda x: normalize2(x, mean, std, x['Athlete ID']), axis=1)

    # Drop remaining ID/date columns
    X_train = data_train.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore').to_numpy()
    X_val = data_val.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore').to_numpy()

    #Base estimator with expanded tuning
    base_est = DecisionTreeClassifier(
        max_depth=params["XGBDepthList"],
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=42
    )

    #Balanced Bagging with expanded tuning
    model = BalancedBaggingClassifier(
        estimator=base_est,
        n_estimators=params["XGBEstimatorsList"],
        sampling_strategy=params["sampling_strategy"],
        replacement=params["replacement"],
        bootstrap_features=params["bootstrap_features"],
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Calibration
    frozen_model = FrozenEstimator(model)
    calib_model = CalibratedClassifierCV(frozen_model, method=calibrate, cv="prefit")
    calib_model.fit(X_val, y_val)

    return model, calib_model, X_val, y_val



def get_feature_importances(ensemble_model):
    # Check if the ensemble model has a list of base estimators
    if hasattr(ensemble_model, "estimators_"):
        importances = []
        for est in ensemble_model.estimators_:
            # Each estimator might be a pipeline; try to access the classifier if needed
            if hasattr(est, "feature_importances_"):
                importances.append(est.feature_importances_)
            elif hasattr(est, "steps"):
                # If it's a pipeline, assume the last step is the classifier.
                clf = est.steps[-1][1]
                if hasattr(clf, "feature_importances_"):
                    importances.append(clf.feature_importances_)
        if importances:
            return np.mean(importances, axis=0)
    return None


# Sample with replacement a balanced subset from the training data.
def getBalancedSubset(X_train, samplesPerClass):
    healthySet = pd.DataFrame()
    unhealthySet = pd.DataFrame()

    stats = X_train[['Athlete ID', 'injury']].groupby(['Athlete ID', 'injury']).size().reset_index(name='counts')
    stats = stats.groupby('Athlete ID').size().reset_index(name='counts')
    stats = stats[stats['counts'] >= 2]
    athleteList = stats['Athlete ID'].unique()

    samplesPerAthlete = int(np.floor(samplesPerClass) / len(athleteList))

    for athlete in athleteList:
        sample_unhealthy = X_train[(X_train['Athlete ID'] == athlete) & (X_train['injury'] == 0)].sample(
            samplesPerAthlete, replace=True)
        sample_healthy = X_train[(X_train['Athlete ID'] == athlete) & (X_train['injury'] == 1)].sample(
            samplesPerAthlete, replace=True)
        unhealthySet = pd.concat([unhealthySet, sample_unhealthy])
        healthySet = pd.concat([healthySet, sample_healthy])

    balancedSet = pd.concat([healthySet, unhealthySet])
    return balancedSet


# Apply the bagging approach to new test data.
def applyBagging(modelList, X_test, X_test_means, X_test_std, best_train_thresh, train_auc_list, filename):
    print("--- Applying Bagging ---")

    y_predList = pd.DataFrame()
    y_probList = pd.DataFrame()
    fprList = pd.DataFrame()
    tprList = pd.DataFrame()
    auc_test_list = []

    y_test = np.array(X_test['injury']).astype(int)
    X_test = X_test.drop(columns=['injury', 'Date'])
    X_test = X_test.apply(lambda x: normalize2(x, X_test_means, X_test_std, x['Athlete ID']), axis=1)
    X_test = X_test.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore').to_numpy()

    for idx, model in enumerate(modelList):
        print(f"Processing item {idx}/{len(modelList)}")

        y_pred, y_prob = predictValues(X_test, model)
        indices = np.where(np.array(y_pred) != None)
        y_test_mod = np.array(y_test)[indices].astype(int)
        y_pred_mod = np.array(y_pred)[indices].astype(int)
        y_prob_mod = np.array(y_prob)[indices]
        y_predList['bag %d' % (idx + 1)] = y_pred_mod
        y_probList['bag %d' % (idx + 1)] = y_prob_mod

        stats = getStats(y_test_mod, y_pred_mod, y_prob_mod, 0.5, False)
        fprList['bag %d' % (idx + 1)] = stats["fpr"]
        tprList['bag %d' % (idx + 1)] = stats["tpr"]
        auc_test_list.append(stats["auc"])

    y_prob_mean = y_probList.mean(axis=1)
    y_pred_mode = y_predList.mode(axis=1)

    plotCalibrationCurve(y_test, y_prob_mean, filename)

    val_stats = getStats(np.array(y_test).astype(int), np.array(y_pred_mode).astype(int), np.array(y_prob_mean),
                         best_train_thresh, True)
    return val_stats["thresh"], val_stats["auc"], fprList.mean(axis=1), tprList.mean(axis=1), val_stats["cm"]


# Plot a calibration curve with the given y_test and y_pred values.
def plotCalibrationCurve(y_test, y_pred, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)  # ✅ Ensure directory exists

    fig = plt.figure(1, figsize=(10, 10))
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, y_pred, n_bins=10, strategy='quantile')

    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="XGBoost")
    plt.plot([0, 1], [0, 1], ls="--", c="0.3")
    plt.ylabel("Fraction of Positives")
    plt.xlabel("Predicted Probability")
    plt.ylim([-0.05, 1.05])
    plt.xlim([-0.05, 1.05])
    plt.legend(loc="lower right")
    plt.title('Calibration plots  (reliability curve)')
    plt.savefig(filename)
    plt.close()


# Organise data to be written to a CSV file.
def getVariablesForPrint(val_cm, test_cm):
    test_TP = test_cm[1][1]
    test_FN = test_cm[1][0]
    test_FP = test_cm[0][1]
    test_TN = test_cm[0][0]
    val_TP = val_cm[1][1]
    val_FN = val_cm[1][0]
    val_FP = val_cm[0][1]
    val_TN = val_cm[0][0]

    val_RE = val_TP / (val_TP + val_FN)
    test_RE = test_TP / (test_TP + test_FN)
    val_SP = val_TN / (val_TN + val_FP)
    test_SP = test_TN / (test_TN + test_FP)

    results = {"val_RE": val_RE,
               "val_SP": val_SP,
               "val_TP": val_TP,
               "val_FP": val_FP,
               "val_TN": val_TN,
               "val_FN": val_FN,
               "test_RE": test_RE,
               "test_SP": test_SP,
               "test_TP": test_TP,
               "test_FP": test_FP,
               "test_TN": test_TN,
               "test_FN": test_FN
               }
    return results


# Apply the given model to test data.
def predictValues(data_test, model):
    y_pred = model.predict(data_test)
    y_prob = model.predict_proba(data_test)
    return y_pred, y_prob[:, 1]


# Run experiment with given parameters and approach.
def runExperiment(params, approach, exp, data):
    print("--- Starting experiment run ---")

    outdir = f"{approach}_{params['samplesPerClass']}"

    # Load dataset.
    df = data
    athletes = sorted(list(df['Athlete ID'].unique()))

    # Use the last N athletes as the test set.
    test_athletes = athletes[-params["nTestAthletes"]:]
    X_test = df[df['Athlete ID'].isin(test_athletes)]
    X_test_means, X_test_std = getMeanStd(X_test)

    # Use the remaining athletes as training/validation.
    X_trainval = df[~df['Athlete ID'].isin(test_athletes)]
    X_train_means, X_train_std = getMeanStd(X_trainval)
    X_trainval_org = X_trainval.copy()

    modelList = []
    featureRanking = pd.DataFrame()
    aucList = np.zeros(params["nbags"])
    best_train_thresh = np.zeros(params["nbags"])

    # Instead of using getBalancedSubset, use the full training set.
    # Create a validation set from X_trainval_org (e.g., by a random split or another method).
    # Here we assume X_valorg is a validation subset of X_trainval_org.
    # You may define X_valorg as:
    X_valorg = X_trainval_org.sample(frac=0.2, random_state=42)  # 20% for validation

    y_val_probList = pd.DataFrame()

    for bag in np.arange(params["nbags"]):
        # Use the entire training data (X_trainval_org) rather than a balanced subset.
        model, calib_model, X_val, y_val = trainModelBalancedBagging(params, X_trainval_org, X_valorg, X_train_means,
                                                                 X_train_std, params["calibrationType"])
        modelList.append(calib_model)

        y_val_prob = calib_model.predict_proba(X_val)
        plotCalibrationCurve(y_val, y_val_prob[:, 1], f'./{outdir}/calibrate_{exp}_{bag}.pdf')
        y_val_probList[f"Bag {bag}"] = y_val_prob[:, 1]
        importances = get_feature_importances(model)
        if importances is not None:
            featureRanking[f"Bag {bag}"] = importances

    plotCalibrationCurve(y_val, y_val_probList.mean(axis=1), f'./{outdir}/calibrate_bagging_{exp}.pdf')
    y_prediction = y_val_probList.mean(axis=1)

    outValBaggingFilename = f"./{outdir}/valbagging.csv"
    if path.exists(outValBaggingFilename):
        with open(outValBaggingFilename, 'a', newline='') as file:
            writer = csv.writer(file)
            for idx in range(len(y_val)):
                writer.writerow([outdir, exp, y_val[idx], y_prediction[idx]])
    else:
        with open(outValBaggingFilename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Desc", "Exp", "Y_Val", "Y_Pred"])
            for idx in range(len(y_val)):
                writer.writerow([outdir, exp, y_val[idx], y_prediction[idx]])

    # Optionally, you can generate validation and test performance using applyBagging.
    val_thresh, val_auc, val_fpr, val_tpr, val_cm = applyBagging(
        modelList, X_valorg, X_train_means, X_train_std, [], aucList,
        f'./{outdir}/calibrate_validation_{exp}.pdf'
    )

    test_thresh, test_auc, test_fpr, test_tpr, test_cm = applyBagging(
        modelList, X_test, X_test_means, X_test_std, val_thresh, aucList,
        f'./{outdir}/calibrate_test_{exp}.pdf'
    )

    results = getVariablesForPrint(val_cm, test_cm)
    writeResults(outdir, results, params, exp, test_thresh, test_auc, val_auc)
    full_feats = [c for c in df.columns if c not in ('Athlete ID', 'Date', 'injury')]
    aggFeatureRanking = featureRanking.sum(axis=1)

    # For validation set
    val_TP = val_cm[1][1]
    val_FN = val_cm[1][0]
    val_FP = val_cm[0][1]
    val_TN = val_cm[0][0]

    val_true = np.array([1] * val_TP + [1] * val_FN + [0] * val_FP + [0] * val_TN)
    val_pred = np.array([1] * val_TP + [0] * val_FN + [1] * val_FP + [0] * val_TN)

    val_precision = precision_score(val_true, val_pred, zero_division=0)
    val_recall = recall_score(val_true, val_pred, zero_division=0)
    val_f1 = f1_score(val_true, val_pred, zero_division=0)

    # For test set
    test_TP = test_cm[1][1]
    test_FN = test_cm[1][0]
    test_FP = test_cm[0][1]
    test_TN = test_cm[0][0]

    test_true = np.array([1] * test_TP + [1] * test_FN + [0] * test_FP + [0] * test_TN)
    test_pred = np.array([1] * test_TP + [0] * test_FN + [1] * test_FP + [0] * test_TN)

    test_precision = precision_score(test_true, test_pred, zero_division=0)
    test_recall = recall_score(test_true, test_pred, zero_division=0)
    test_f1 = f1_score(test_true, test_pred, zero_division=0)

    return {
        "ranking": aggFeatureRanking,
        "feature_names": full_feats,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "val_fpr": val_fpr,
        "val_tpr": val_tpr,
        "test_fpr": test_fpr,
        "test_tpr": test_tpr,
        "y_test": y_val,
        "y_prob": y_prediction,
        "val_precision": val_precision,
        "val_recall": val_recall,
        "val_f1": val_f1,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1
    }


# Write results to a CSV file.
def writeResults(outdir, results, params, exp, test_thresh, test_auc, val_auc):
    resultsFilename = f"./{outdir}/baseHyp1Res.csv"
    injuries = results["val_TP"] + results["val_FN"]
    noninjuries = results["val_TN"] + results["val_FP"]

    if path.exists(resultsFilename):
        with open(resultsFilename, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                params["nTestAthletes"], params["nbags"], exp, injuries, noninjuries, test_thresh,
                val_auc, results["val_RE"], results["val_SP"], results["val_TP"], results["val_FP"],
                results["val_TN"], results["val_FN"], test_auc, results["test_RE"], results["test_SP"],
                results["test_TP"], results["test_FP"], results["test_TN"], results["test_FN"]
            ])
    else:
        with open(resultsFilename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                "N", "nbags", "exp", "injuries", "non-injuries", "thresh", "Val_AUC", "Val_RE",
                "Val_SP", "Val_TP", "Val_FP", "Val_TN", "Val_FN", "Test_AUC", "Test_RE",
                "Test_SP", "Test_TP", "Test_FP", "Test_TN", "Test_FN"
            ])
            writer.writerow([
                params["nTestAthletes"], params["nbags"], exp, injuries, noninjuries, test_thresh,
                val_auc, results["val_RE"], results["val_SP"], results["val_TP"], results["val_FP"],
                results["val_TN"], results["val_FN"], test_auc, results["test_RE"], results["test_SP"],
                results["test_TP"], results["test_FP"], results["test_TN"], results["test_FN"]
            ])


# Plot the ROC curve and save to a file.
def plotROC(val_fpr, val_tpr, val_auc, test_fpr, test_tpr, test_auc, filename):
    linewidth = 2
    plt.figure(figsize=(20, 10))
    plt.plot(val_fpr, val_tpr, color='darkorange', lw=linewidth, label=f'Validation (AUC = {val_auc:0.4f})')
    plt.plot(test_fpr, test_tpr, color='darkgreen', lw=linewidth, label=f'Test (AUC = {test_auc:0.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=linewidth, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.savefig(filename)
    plt.close()

from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef, average_precision_score

from itertools import product

def run_grid_search_ee():
    base_params = {
        "nTestAthletes": 10,
        "nbags": 9,
        "nExp": 5,
        "approachList": ["day"]
    }

    # Define the hyperparameter grid
    grid_options = {
        "samplesPerClass": [2048, 4096],
        "XGBEstimatorsList": [[128], [256]],
        "XGBDepthList": [[6], [9]],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 5],
        "max_features": ["sqrt", None],
        "replacement": [True, False],
        "bootstrap_features": [False],
        "sampling_strategy": ["auto", 0.75],
        "calibrationType": ["sigmoid", "isotonic"]
    }

    # Generate all combinations of parameters
    grid_keys = list(grid_options.keys())
    grid = list(product(*grid_options.values()))

    all_results = []
    all_top_features = []

    for values in grid:
        config = dict(zip(grid_keys, values))
        params = base_params.copy()
        params.update(config)

        print(f"\n🔍 Running config: {params}")

        val_auc_list = []
        test_auc_list = []
        test_recall_list = []
        test_precision_list = []
        test_f1_list = []
        test_mcc_list = []
        test_pr_auc_list = []
        thresholds = []
        rankings = []

        for exp in range(params["nExp"]):
            result = runExperiment(params, "day", exp)

            ranking = result["ranking"]
            ranking = ranking / ranking.sum()
            rankings.append(ranking)

            val_auc_list.append(result["val_auc"])
            test_auc_list.append(result["test_auc"])

            threshold, _ = getOptimalThreshold(result["y_test"], result["y_prob"])
            thresholds.append(threshold)
            y_pred = (result["y_prob"] >= threshold).astype(int)

            test_recall_list.append(recall_score(result["y_test"], y_pred))
            test_precision_list.append(precision_score(result["y_test"], y_pred, zero_division=0))
            test_f1_list.append(f1_score(result["y_test"], y_pred, zero_division=0))
            test_mcc_list.append(matthews_corrcoef(result["y_test"], y_pred))
            test_pr_auc_list.append(average_precision_score(result["y_test"], result["y_prob"]))

        mean_ranking = pd.concat(rankings, axis=1).mean(axis=1)
        top_features = mean_ranking.sort_values(ascending=False).head(10)

        result_summary = {
            "model": "BalancedBagging",
            "samplesPerClass": params["samplesPerClass"],
            "n_estimators": params["XGBEstimatorsList"][0],
            "max_depth": params["XGBDepthList"][0],
            "min_samples_split": params["min_samples_split"],
            "min_samples_leaf": params["min_samples_leaf"],
            "max_features": params["max_features"],
            "replacement": params["replacement"],
            "bootstrap_features": params["bootstrap_features"],
            "sampling_strategy": params["sampling_strategy"],
            "calibration": params["calibrationType"],
            "avg_threshold": np.mean(thresholds),
            "avg_val_auc": np.mean(val_auc_list),
            "avg_test_auc": np.mean(test_auc_list),
            "avg_test_recall": np.mean(test_recall_list),
            "avg_test_precision": np.mean(test_precision_list),
            "avg_test_f1": np.mean(test_f1_list),
            "avg_test_mcc": np.mean(test_mcc_list),
            "avg_test_pr_auc": np.mean(test_pr_auc_list)
        }

        all_results.append(result_summary)

        for feature_name, importance in top_features.items():
            all_top_features.append({
                **result_summary,
                "feature": feature_name,
                "importance": importance
            })

        print(f"✅ Finished config: {result_summary}")

    # Save summary metrics
    pd.DataFrame(all_results).to_csv("grid_search_balanced_bagging.csv", index=False)

    # Save top feature importances
    pd.DataFrame(all_top_features).to_csv("grid_search_balanced_bagging_top_features.csv", index=False)

    print("\n✅ Grid search complete. Results saved:")
    print("- grid_search_balanced_bagging.csv")
    print("- grid_search_balanced_bagging_top_features.csv")

import random
from itertools import product
import pandas as pd
import numpy as np
from sklearn.metrics import (
    recall_score, precision_score, f1_score,
    matthews_corrcoef, average_precision_score
)

def run_random_search_ee(
    n_trials=150,
    samplesPerClass=2048,
    nTestAthletes=10,
    nbags=9,
    output_csv="random_search_brf.csv",
    approach="day"
):
    data = loadData(approach)
    for trial in range(1, n_trials+1):
        XGBEstimatorsList = random.choice([100,128,256,500])
        XGBDepthList = random.choice([2, 3, 6, 9])
        min_samples_split = random.choice([2, 5, 10])
        min_samples_leaf = random.choice([1, 5, 10])
        max_features = random.choice(["sqrt", "log2", None])
        replacement = random.choice([True, False])
        bootstrap_features = random.choice([True, False])
        sampling_strategy = random.choice(["auto", 0.75])
        calibrationType = random.choice(["sigmoid", "isotonic"])

        params = {
            "samplesPerClass": samplesPerClass,
            "nTestAthletes": nTestAthletes,
            "nbags": nbags,
            "XGBEstimatorsList": XGBEstimatorsList,
            "XGBDepthList": XGBDepthList,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
            "replacement": replacement,
            "bootstrap_features": bootstrap_features,
            "sampling_strategy": sampling_strategy,
            "calibrationType": calibrationType
        }

        results = runExperiment(params,approach, trial, data)

        val_AUC = results.get("val_auc", np.nan)
        val_Precision = results.get("val_precision", np.nan)
        val_Recall = results.get("val_recall", np.nan)
        val_F1 = results.get("val_f1", np.nan)
        test_AUC = results.get("test_auc", np.nan)
        test_Precision = results.get("test_precision", np.nan)
        test_Recall = results.get("test_recall", np.nan)
        test_F1 = results.get("test_f1", np.nan)
        feature_ranking = results.get("ranking")  # This should be a pandas Series or numpy array
        feature_names = results.get("feature_names")

        if trial == 1:
            header = [
                         "trial",
                         "samplesPerClass",
                         "nTestAthletes",
                         "nbags",
                         "XGBEstimatorsList",
                         "XGBDepthList",
                         "min_samples_split",
                         "min_samples_leaf",
                         "max_features",
                         "replacement",
                         "bootstrap_features",
                         "sampling_strategy",
                         "calibrationType",
                         "val_AUC", "val_Precision", "val_Recall", "val_F1",
                         "test_AUC", "test_Precision", "test_Recall", "test_F1"
                     ] + list(feature_names)
            with open(output_csv, "w", newline="") as f:
                csv.writer(f).writerow(header)

        row = [
                  trial,
                  params["samplesPerClass"],
                  params["nTestAthletes"],
                  params["nbags"],
                  params["XGBEstimatorsList"],
                  params["XGBDepthList"],
                  params["min_samples_split"],
                  params["min_samples_leaf"],
                  params["max_features"],
                  params["replacement"],
                  params["bootstrap_features"],
                  params["sampling_strategy"],
                  params["calibrationType"],
                  val_AUC, val_Precision, val_Recall, val_F1,
                  test_AUC, test_Precision, test_Recall, test_F1
              ] + list(feature_ranking)
        with open(output_csv, "a", newline="") as f:
            csv.writer(f).writerow(row)

    print(f"✅ Finished {n_trials} BRF trials; results saved to {output_csv}")



def main():
    params = {
        "nTestAthletes": 10,  # Number of last athletes used as test set.
        "nbags": 9,  # Number of XGBoost models.
        "calibrationType": "sigmoid",  # Calibration type (Platt scaling).
        "nExp": 3,  # Number of experiments to run.
        "samplesPerClass": 2048,  # Injury and non-injury samples for training.
        "approachList": ["day"],  # Only the day approach is supported.
        "XGBEstimatorsList": [256, 512],
        "XGBDepthList": [2, 3]
    }

    val_fprList = pd.DataFrame()
    val_tprList = pd.DataFrame()
    test_fprList = pd.DataFrame()
    test_tprList = pd.DataFrame()
    val_auc = np.zeros(params["nExp"])
    test_auc = np.zeros(params["nExp"])

    y_val = [[0] * params["nExp"] for _ in range(len(params["approachList"]))]
    y_prediction = [[0] * params["nExp"] for _ in range(len(params["approachList"]))]

    for approachidx, approach in enumerate(params["approachList"]):
        dirname = f'{approach}_{params["samplesPerClass"]}'
        if not os.path.isdir(dirname):
            os.mkdir(dirname)

        for exp in np.arange(0, params["nExp"]):
            print(f"Approach = {approach}, N = {params['nTestAthletes']}, nbags = {params['nbags']}, exp = {exp + 1}")
            result = runExperiment(params, approach, exp)

            featureRanking = result["ranking"]
            featureNames = result["feature_names"]
            val_fpr = result["val_fpr"]
            val_tpr = result["val_tpr"]
            val_auc[exp] = result["val_auc"]
            test_fpr = result["test_fpr"]
            test_tpr = result["test_tpr"]
            test_auc[exp] = result["test_auc"]
            y_val[approachidx][exp] = result["y_test"]
            y_prediction[approachidx][exp] = result["y_prob"]

            print(val_auc)
            print(test_auc)
            if not path.exists(f"./{approach}_{params['samplesPerClass']}/featureranking.csv"):
                with open(f'./{approach}_{params["samplesPerClass"]}/featureranking.csv', 'w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(featureNames)

            val_fprList[f'exp {exp}'] = val_fpr
            val_tprList[f'exp {exp}'] = val_tpr
            test_fprList[f'exp {exp}'] = test_fpr
            test_tprList[f'exp {exp}'] = test_tpr

            if exp == 0:
                aggFeatureRanking = featureRanking
            else:
                aggFeatureRanking = aggFeatureRanking.add(featureRanking)

        plotROC(
            val_fprList.mean(axis=1),
            val_tprList.mean(axis=1),
            np.mean(val_auc),
            test_fprList.mean(axis=1),
            test_tprList.mean(axis=1),
            np.mean(test_auc),
            f'./{approach}_{params["samplesPerClass"]}/N={params["nTestAthletes"]}_nbags={params["nbags"]}_ROC.pdf'
        )

        aggFeatureRanking = aggFeatureRanking.div(aggFeatureRanking.sum())
        with open(f'./{approach}_{params["samplesPerClass"]}/featureranking.csv', 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(aggFeatureRanking)

        rank = np.argsort(aggFeatureRanking)
        featureNames = [col for col in featureNames if col not in {'injury', 'Date', 'Athlete ID'}]
        featureNames = [featureNames[i] for i in rank]

        plt.figure(figsize=(20, 10))
        plt.barh(np.arange(20), aggFeatureRanking[rank[len(rank) - 20:len(rank)]])
        plt.yticks(np.arange(20), featureNames[len(featureNames) - 20:])
        plt.savefig(
            f"./{approach}_{params['samplesPerClass']}/N={params['nTestAthletes']}_nbags={params['nbags']}_featureranking.pdf")
        plt.close()

    print("Plotting the calibration curves")
    plt.figure(100, figsize=(10, 10))
    colorlist = ["darkorange", "darkgreen"]

    for approachidx, approach in enumerate(params["approachList"]):
        fraction_of_positives_list = []
        mean_predicted_value_list = []

        for exp in np.arange(0, params["nExp"]):
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_val[approachidx][exp], y_prediction[approachidx][exp], n_bins=10, strategy='quantile'
            )
            fraction_of_positives_list.append(fraction_of_positives)
            mean_predicted_value_list.append(mean_predicted_value)

        plt.plot(
            np.mean(mean_predicted_value_list, axis=0),
            np.mean(fraction_of_positives_list, axis=0),
            "s-",
            color=colorlist[approachidx],
            ls="-",
            label=f"{approach}, {params['calibrationType']}"
        )

        plt.plot([0, 1], [0, 1], ls="-", c="0.3")
        plt.ylabel("Fraction of positives")
        plt.xlabel("Predicted Probability")
        plt.ylim([-0.05, 1.05])
        plt.xlim([-0.05, 1.05])
        plt.legend(loc="lower right")
        plt.title('Calibration plots  (reliability curve)')
    plt.savefig("calibration.pdf")
    plt.close()

if __name__ == "__main__":
    run_random_search_ee()