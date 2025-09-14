import os
import pandas as pd
import xgboost as xgb
import numpy as np
import random
import csv
import matplotlib.pyplot as plt
import sklearn.metrics as metrics
from os import path
from sklearn.model_selection import cross_val_score
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_auc_score, confusion_matrix
from types import SimpleNamespace
from sklearn.base import BaseEstimator, ClassifierMixin
from imblearn.over_sampling import SMOTE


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


# Load the dataset from an Excel file.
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


# Train an XGBoost model with the given training data and calibrate with X_val.
# After your imports, define FrozenEstimator as above.

from imblearn.over_sampling import SMOTE

from imblearn.over_sampling import SMOTE
from imblearn.combine       import SMOTETomek, SMOTEENN

def make_resampler(params):
    k = params["smote_k_neighbors"]
    s = params["smote_sampling_strategy"]
    seed = int(params.get("seed", 42))
    method = params.get("resampler", "SMOTE").lower()

    if method == "smotetomek":
        return SMOTETomek(
            sampling_strategy=s, smote=SMOTE(k_neighbors=k, random_state=seed),
            random_state=42
        )
    elif method == "smoteenn":
        return SMOTEENN(
            sampling_strategy=s, smote=SMOTE(k_neighbors=k, random_state=seed),
            random_state=42
        )
    else:
        return SMOTE(sampling_strategy=s, k_neighbors=k, random_state=seed)



def trainModelSMOTE_fixed(params, dftrain, X_val, mean, std, calibrate):
    y_train = np.array(dftrain['injury']).astype(int)
    y_val = np.array(X_val['injury']).astype(int)

    data_train = dftrain.drop(columns=['injury', 'Date'])
    data_val = X_val.drop(columns=['injury', 'Date'])

    # Apply normalization
    data_train = data_train.apply(lambda x: normalize2(x, mean, std, x['Athlete ID']), axis=1)
    data_val = data_val.apply(lambda x: normalize2(x, mean, std, x['Athlete ID']), axis=1)

    X_train = data_train.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore').to_numpy()
    X_val = data_val.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore').to_numpy()

    resampler = make_resampler(params)
    X_train_smote, y_train_smote = resampler.fit_resample(X_train, y_train)

    # Convert to DataFrame for easy subsampling
    df_resampled = pd.DataFrame(X_train_smote)
    df_resampled['injury'] = y_train_smote

    # Subsample each class to 2048 samples (if possible)
    df_balanced = pd.concat([
        df_resampled[df_resampled['injury'] == 0].sample(2048, replace=True, random_state=42),
        df_resampled[df_resampled['injury'] == 1].sample(2048, replace=True, random_state=42)
    ])

    X_train_final = df_balanced.drop(columns=['injury']).to_numpy()
    y_train_final = df_balanced['injury'].to_numpy()

    # Train XGBoost on the fixed-size balanced set
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        learning_rate=0.01,
        max_depth=random.choice(params["XGBDepthList"]),
        n_estimators=random.choice(params["XGBEstimatorsList"]),
        importance_type='total_gain',
        eval_metric='auc',
        verbosity=1
    )
    model.fit(X_train_final, y_train_final)

    # Wrap and calibrate the model
    frozen_model = FrozenEstimator(model)
    calib_model = CalibratedClassifierCV(frozen_model, method=calibrate, cv="prefit")
    calib_model.fit(X_val, y_val)

    return model, calib_model, X_val, y_val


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

def getOptimalThreshold(y_true, y_prob):
    y_true = np.ravel(y_true)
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

# Run experiment with given parameters and approach.
def runExperiment(params, approach, exp, dataEx):
    outdir = f"{approach}_{params['samplesPerClass']}"

    # Load dataset.
    df = dataEx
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
        model, calib_model, X_val, y_val = trainModelSMOTE_fixed(params, X_trainval_org, X_valorg, X_train_means,
                                                                 X_train_std, params["calibrationType"])
        modelList.append(calib_model)

        y_val_prob = calib_model.predict_proba(X_val)
        plotCalibrationCurve(y_val, y_val_prob[:, 1], f'./{outdir}/calibrate_{exp}_{bag}.pdf')
        y_val_probList[f"Bag {bag}"] = y_val_prob[:, 1]
        featureRanking[f"Bag {bag}"] = model.feature_importances_

    plotCalibrationCurve(y_val, y_val_probList.mean(axis=1), f'./{outdir}/calibrate_bagging_{exp}.pdf')
    y_prediction = y_val_probList.mean(axis=1)

    # Example usage after getting probability predictions (y_prob) from your model:
    # optimal_threshold, best_f1 = getOptimalThreshold(y_val, y_val_prob)
    # print("Optimal Threshold:", optimal_threshold)
    # print("Best F1 Score:", best_f1)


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

    optimal_thresh, best_f1 = getOptimalThreshold(y_val, y_prediction)
    print("Optimal Threshold on Validation:", optimal_thresh)
    print("Best F1 Score:", best_f1)

    # Optionally, you can generate validation and test performance using applyBagging.
    val_thresh, val_auc, val_fpr, val_tpr, val_cm = applyBagging(
        modelList, X_valorg, X_train_means, X_train_std, optimal_thresh , aucList,
        f'./{outdir}/calibrate_validation_{exp}.pdf'
    )

    test_thresh, test_auc, test_fpr, test_tpr, test_cm = applyBagging(
        modelList, X_test, X_test_means, X_test_std, optimal_thresh, aucList,
        f'./{outdir}/calibrate_test_{exp}.pdf'
    )

    results = getVariablesForPrint(val_cm, test_cm)
    writeResults(outdir, results, params, exp, test_thresh, test_auc, val_auc)

    aggFeatureRanking = featureRanking.sum(axis=1)
    return aggFeatureRanking, X_trainval_org.columns, val_fpr, val_tpr, val_auc, test_fpr, test_tpr, test_auc, y_val, y_prediction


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

def main():
    params = {
        "nTestAthletes": 10,  # Number of last athletes used as test set.
        "nbags": 9,  # Number of XGBoost models.
        "calibrationType": "sigmoid",  # Calibration type (Platt scaling).
        "nExp": 5,  # Number of experiments to run.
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
            featureRanking, featureNames, val_fpr, val_tpr, val_auc[exp], test_fpr, test_tpr, test_auc[exp], \
            y_val[approachidx][exp], y_prediction[approachidx][exp] = runExperiment(params, approach, exp)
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


def run_grid_search_smote_xgb_final():
    import itertools
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        recall_score, precision_score, f1_score,
        matthews_corrcoef, average_precision_score
    )

    # assumes these are defined elsewhere and in scope:
    # runExperiment(params, approach, exp) -> (ranking, feature_names, val_fpr, val_tpr, val_auc,
    #                                           test_fpr, test_tpr, test_auc, y_test, y_prob)
    # getOptimalThreshold(y_test, y_prob)
    # make_resampler(params)
    dataEx = loadData()

    base_params = {
        "nTestAthletes":   10,
        "nbags":           9,
        "calibrationType": "sigmoid",
        "nExp":            1,
        "approachList":    ["day"]
    }

    # parameter ranges
    samplesPerClass_range         = [2048]
    XGBEstimatorsList_range       = [256, 512]
    XGBDepthList_range            = [2, 3]
    smote_k_neighbors_range       = [5, 10]
    smote_sampling_strategy_range = [0.75, 1.0]
    seed_range                    = [0, 42, 123]
    resamplers                    = ["SMOTE", "SMOTETomek", "SMOTEENN"]

    # build grid of scalar-valued configs
    grid = []
    for (samplesPerClass,
         n_est,
         depth,
         k,
         strat,
         seed,
         method) in itertools.product(
             samplesPerClass_range,
             XGBEstimatorsList_range,
             XGBDepthList_range,
             smote_k_neighbors_range,
             smote_sampling_strategy_range,
             seed_range,
             resamplers
         ):
        cfg = {
            **base_params,
            "samplesPerClass":         samplesPerClass,
            "XGBEstimatorsList":       [n_est],
            "XGBDepthList":            [depth],
            "smote_k_neighbors":       k,
            "smote_sampling_strategy": strat,
            "seed":                    seed,
            "resampler":               method
        }
        grid.append(cfg)

    all_results    = []
    all_features   = []

    for params in grid:
        print(f"\n🧪 Running SMOTE‐XGB config: {params}")
        val_auc_list        = []
        test_auc_list       = []
        test_recall_list    = []
        test_precision_list = []
        test_f1_list        = []
        test_mcc_list       = []
        test_pr_auc_list    = []
        thresholds          = []
        rankings            = []

        for exp in range(params["nExp"]):
            ( ranking,
              feature_names,
              val_fpr, val_tpr, val_auc,
              test_fpr, test_tpr, test_auc,
              y_test, y_prob ) = runExperiment(params, "day", exp, dataEx)

            # normalize and collect feature‐importance ranking
            ranking = ranking / ranking.sum()
            rankings.append(ranking)

            val_auc_list.append(val_auc)
            test_auc_list.append(test_auc)

            thresh, _ = getOptimalThreshold(y_test, y_prob)
            thresholds.append(thresh)
            y_pred = (y_prob >= thresh).astype(int)

            test_recall_list.append(recall_score(y_test, y_pred))
            test_precision_list.append(precision_score(y_test, y_pred, zero_division=0))
            test_f1_list.append(f1_score(y_test, y_pred, zero_division=0))
            test_mcc_list.append(matthews_corrcoef(y_test, y_pred))
            test_pr_auc_list.append(average_precision_score(y_test, y_prob))

        # build summary of this config
        summary = {
            "model":                   "SMOTE-XGB",
            "resampler":               params["resampler"],
            "seed":                    params["seed"],
            "samplesPerClass":         params["samplesPerClass"],
            "n_estimators":            params["XGBEstimatorsList"][0],
            "max_depth":               params["XGBDepthList"][0],
            "smote_k_neighbors":       params["smote_k_neighbors"],
            "smote_sampling_strategy": params["smote_sampling_strategy"],
            "avg_threshold":           np.mean(thresholds),
            "avg_val_auc":             np.mean(val_auc_list),
            "avg_test_auc":            np.mean(test_auc_list),
            "avg_test_recall":         np.mean(test_recall_list),
            "avg_test_precision":      np.mean(test_precision_list),
            "avg_test_f1":             np.mean(test_f1_list),
            "avg_test_mcc":            np.mean(test_mcc_list),
            "avg_test_pr_auc":         np.mean(test_pr_auc_list)
        }
        all_results.append(summary)

        # compute full feature‐importance ranking + rank
        mean_ranking = pd.concat(rankings, axis=1).mean(axis=1)
        ranking_df = (
            mean_ranking
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={"index": "feature", 0: "importance"})
        )
        ranking_df["rank"] = ranking_df["importance"] \
            .rank(method="first", ascending=False).astype(int)

        # log every feature, its importance, and its rank
        for _, row in ranking_df.iterrows():
            rec = {
                **summary,
                "feature":    row["feature"],
                "importance": row["importance"],
                "rank":       row["rank"]
            }
            all_features.append(rec)

        print(f"✔ Finished config: {summary}")

    # save results
    pd.DataFrame(all_results) \
      .to_csv("day_2048_old/grid_search_smote_xgb_defaults.csv", index=False)
    pd.DataFrame(all_features) \
      .to_csv("day_2048_old/grid_search_smote_xgb_defaults_top_features.csv", index=False)

    print("\n✅ Grid search complete. Results in:")
    print("  • grid_search_smote_xgb_defaults.csv")
    print("  • grid_search_smote_xgb_defaults_top_features.csv")

if __name__ == "__main__":
    run_grid_search_smote_xgb_final()
