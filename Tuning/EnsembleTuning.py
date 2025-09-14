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
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.preprocessing import StandardScaler


class LSTMFeatureExtractor(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, dropout=0.3):
        super(LSTMFeatureExtractor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            dropout=dropout, batch_first=True)
        self.flatten = nn.Flatten()
        self.hidden_dim = hidden_dim

    def forward(self, x):
        out, _ = self.lstm(x)  # out: [batch, seq_len, hidden_dim]
        last_hidden = out[:, -1, :]  # get the last timestep
        return last_hidden  # shape: [batch, hidden_dim]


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


# Train an XGBoost model with the given training data and calibrate with X_val.
# After your imports, define FrozenEstimator as above.

# Train an XGBoost model with the given training data and calibrate with X_val.
# Modified to return both the trained model and additional features:
# - leaf embeddings using model.apply()
# - predicted probabilities using model.predict_proba()


# region
def trainModel(params, dftrain, X_val, mean, std, calibrate):
    y_train = np.array(dftrain['injury']).astype(int)
    y_val = np.array(X_val['injury']).astype(int)

    data_train = dftrain.drop(columns=['injury', 'Date'])
    data_val = X_val.drop(columns=['injury', 'Date'])

    # Apply normalization to the training and validation sets.
    data_train = data_train.apply(lambda x: normalize2(x, mean, std, x['Athlete ID']), axis=1)
    data_val = data_val.apply(lambda x: normalize2(x, mean, std, x['Athlete ID']), axis=1)

    X_train = data_train.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore').to_numpy()
    X_val_clean = data_val.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore')
    X_val_np = X_val_clean.to_numpy()

    # Train the XGBoost model
    model = xgb.XGBClassifier(
        objective         = "binary:logistic",
        max_depth         = params['xgb_max_depth'],
        n_estimators      = params['xgb_n_estimators'],
        learning_rate     = params['xgb_learning_rate'],
        subsample         = params['xgb_subsample'],
        colsample_bytree  = params['xgb_colsample_bytree'],
        gamma             = params['xgb_gamma'],
        reg_alpha         = params['xgb_reg_alpha'],
        reg_lambda        = params['xgb_reg_lambda'],
        importance_type   = "total_gain",
        eval_metric       = "auc",
        use_label_encoder = False,
        verbosity         = 0
    )
    model.fit(X_train, y_train)

    # === [ADDED SECTION 1] ===
    # Extract leaf embeddings from the trained model
    leaf_embeddings = model.apply(X_val_np)  # shape: (n_samples, n_trees)

    # Extract predicted probabilities from the calibrated model
    # Wrap the fitted model before calibration
    frozen_model = FrozenEstimator(model)
    calib_model = CalibratedClassifierCV(frozen_model, method=calibrate, cv="prefit")
    calib_model.fit(X_val_np, y_val)

    # === [ADDED SECTION 2] ===
    # Extract predicted probabilities (positive class only)
    probability_outputs = calib_model.predict_proba(X_val_np)[:, 1].reshape(-1, 1)  # shape: (n_samples, 1)

    # === [END ADDED SECTIONS] ===

    return model, calib_model, X_val, y_val, leaf_embeddings, probability_outputs
# endregion

import xgboost as xgb

def train_lstm_model(params,X_seq, y, input_dim, device="cpu", batch_size=64, epochs=20, patience=3, lr=0.001):
    """
    X_seq: numpy array of shape [samples, 7, features_per_day]
    y: binary labels [samples]
    Returns:
        - trained model
        - LSTM embeddings (from last hidden state)
        - LSTM probabilities (sigmoid output from final layer)
    """

    model = LSTMFeatureExtractor(
        input_dim=X_seq.shape[2],
        hidden_dim=params['lstm_hidden_dim'],
        num_layers=params['lstm_num_layers'],
        dropout=params['lstm_dropout']
    ).to(device)
    classifier = nn.Linear(params['lstm_hidden_dim'], 1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        list(model.parameters()) + list(classifier.parameters()),
        lr=params['lstm_learning_rate']
    )

    X_tensor = torch.tensor(X_seq, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset,
                        batch_size=params['lstm_batch_size'],
                        shuffle=True)

    best_loss = float("inf")
    wait = 0
    for epoch in range(params['lstm_epochs']):
        model.train()
        classifier.train()
        epoch_loss = 0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            embeddings = model(X_batch)
            logits = classifier(embeddings)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(loader)
        print(f"Epoch {epoch + 1}: Loss = {epoch_loss:.4f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model_state = model.state_dict()
            best_classifier_state = classifier.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= params['lstm_patience']:
                print("Early stopping triggered.")
                break

    model.load_state_dict(best_model_state)
    classifier.load_state_dict(best_classifier_state)
    model.eval()
    classifier.eval()

    with torch.no_grad():
        embeddings = model(X_tensor.to(device))
        logits = classifier(embeddings)
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
        all_embeddings = embeddings.cpu().numpy()

    return model, classifier, all_embeddings, probs


from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score


def trainHybridModel(params,leaf_embeddings, lstm_embeddings, y_true, gbdt_probs, lstm_probs):
    """
    Trains an SVM on fused GBDT + LSTM features and evaluates performance.

    Parameters:
    - leaf_embeddings: numpy array of shape [samples, n_trees]
    - lstm_embeddings: numpy array of shape [samples, lstm_hidden_dim]
    - y_true: binary labels [samples]
    - gbdt_probs: probabilities from calibrated XGBoost
    - lstm_probs: probabilities from sigmoid(LSTM logits)

    Returns:
    - svm_model: trained SVM model
    - svm_probs: probabilities from SVM model
    - metrics_dict: dict with AUC, precision, recall, F1 for SVM only
    """
    fusion_input = np.concatenate([leaf_embeddings, lstm_embeddings], axis=1)

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel='rbf',
        C=params['svm_C'],
        gamma=params['svm_gamma'],
        probability=True,
        class_weight='balanced'))
    ])

    svm_pipeline.fit(fusion_input, y_true)
    svm_probs = svm_pipeline.predict_proba(fusion_input)[:, 1]
    svm_preds = (svm_probs >= 0.5).astype(int)  # just for raw metrics

    auc = roc_auc_score(y_true, svm_probs)
    precision = precision_score(y_true, svm_preds, zero_division=0)
    recall = recall_score(y_true, svm_preds, zero_division=0)
    f1 = f1_score(y_true, svm_preds, zero_division=0)

    metrics_dict = {
        "AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }

    return svm_pipeline, svm_preds, svm_probs, metrics_dict

def applyHybridModel(svm_model, lstm_model, X_test_seq, leaf_embeddings_test, y_test,
                     gbdt_probs_test, lstm_probs_test, validated_threshold, device="cpu",
                     weights=(0.3, 0.3, 0.4)):
    """
    Applies the full hybrid model with weighted ensemble from GBDT, LSTM, and SVM.

    Parameters:
    - svm_model: trained SVM pipeline
    - lstm_model: trained LSTM model
    - X_test_seq: shape [samples, 7, features_per_day]
    - leaf_embeddings_test: GBDT embeddings
    - y_test: binary test labels
    - gbdt_probs_test: calibrated XGBoost probabilities
    - lstm_probs_test: probabilities from sigmoid(LSTM logits)
    - validated_threshold: threshold for classification
    - weights: tuple of (w1, w2, w3) for (GBDT, LSTM, SVM)

    Returns:
    - y_pred: binary predictions
    - final_prob: ensemble probabilities
    - metrics_dict: performance metrics
    """
    lstm_model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
        lstm_embeddings = lstm_model(X_tensor).cpu().numpy()

    # Defensive reshape
    if len(leaf_embeddings_test.shape) == 1:
        leaf_embeddings_test = leaf_embeddings_test.reshape(-1, 1)
    if len(lstm_embeddings.shape) == 1:
        lstm_embeddings = lstm_embeddings.reshape(-1, 1)

    # Dimension check
    expected_dim = svm_model.named_steps["scaler"].n_features_in_
    if leaf_embeddings_test.shape[1] + lstm_embeddings.shape[1] != expected_dim:
        raise ValueError(f"Fusion input mismatch: expected {expected_dim}, "
                         f"got {leaf_embeddings_test.shape[1] + lstm_embeddings.shape[1]}")

    fusion_input = np.concatenate([leaf_embeddings_test, lstm_embeddings], axis=1)
    svm_probs = svm_model.predict_proba(fusion_input)[:, 1]

    # Weighted average ensemble
    α1, α2, α3 = weights
    final_prob = α1 * gbdt_probs_test.ravel() + α2 * lstm_probs_test.ravel() + α3 * svm_probs.ravel()
    y_pred = (final_prob >= validated_threshold).astype(int)

    auc = roc_auc_score(y_test, final_prob)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    metrics_dict = {
        "AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }

    return y_pred, final_prob, metrics_dict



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
        y_pred = (y_prob >= thresh).astype(int).to_numpy()
        f1 = metrics.f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return best_thresh, best_f1

def plotHybridEvaluation(y_true, y_prob, title, filename):
    from sklearn.metrics import roc_curve
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axs[0].plot(fpr, tpr, color="darkorange", lw=2, label="ROC curve")
    axs[0].plot([0, 1], [0, 1], color="navy", linestyle="--")
    axs[0].set_xlim([0.0, 1.0])
    axs[0].set_ylim([0.0, 1.05])
    axs[0].set_xlabel("False Positive Rate")
    axs[0].set_ylabel("True Positive Rate")
    axs[0].set_title(f"{title} ROC Curve")
    axs[0].legend(loc="lower right")

    # Calibration Curve
    fraction_of_positives, mean_predicted_value = calibration_curve(y_true, y_prob, n_bins=10, strategy='quantile')
    axs[1].plot(mean_predicted_value, fraction_of_positives, "s-", color="green", label="Calibration curve")
    axs[1].plot([0, 1], [0, 1], ls="--", c="0.3")
    axs[1].set_ylabel("Fraction of Positives")
    axs[1].set_xlabel("Predicted Probability")
    axs[1].set_title(f"{title} Calibration Curve")
    axs[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# Run experiment with given parameters and approach.
def runExperiment(params, approach, exp, dataEx):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    outdir = f"{approach}_{params['samplesPerClass']}"
    df = dataEx

    if not os.path.exists(outdir):
        os.makedirs(outdir)
    athletes = sorted(list(df['Athlete ID'].unique()))

    test_athletes = athletes[-params["nTestAthletes"]:]
    X_test = df[df['Athlete ID'].isin(test_athletes)]
    X_test_means, X_test_std = getMeanStd(X_test)

    X_trainval = df[~df['Athlete ID'].isin(test_athletes)]
    X_train_means, X_train_std = getMeanStd(X_trainval)
    X_trainval_org = X_trainval.copy()

    modelList = []
    full_feats = [c for c in df.columns if c not in ('Athlete ID', 'Date', 'injury')]
    featureRanking = pd.DataFrame()
    aucList = np.zeros(params["nbags"])
    best_train_thresh = np.zeros(params["nbags"])

    X_valorg = getBalancedSubset(X_trainval_org, params["samplesPerClass"])
    y_val_probList = pd.DataFrame()

    for bag in np.arange(params["nbags"]):
        X_train_bag = getBalancedSubset(X_trainval_org, params["samplesPerClass"])
        model, calib_model, X_val, y_val, leaf_embeddings, probability_outputs = trainModel(
            params, X_train_bag, X_valorg, X_train_means, X_train_std, params["calibrationType"]
        )
        modelList.append(calib_model)
        X_val_clean = X_val.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore')
        X_val_np = X_val_clean.to_numpy()
        y_val_prob = calib_model.predict_proba(X_val_np)

        plotCalibrationCurve(y_val, y_val_prob[:, 1], f'./{outdir}/calibrate_{exp}_{bag}.pdf')
        y_val_probList[f"Bag {bag}"] = y_val_prob[:, 1]
        featureRanking[f"Bag {bag}"] = model.feature_importances_

    plotCalibrationCurve(y_val, y_val_probList.mean(axis=1), f'./{outdir}/calibrate_bagging_{exp}.pdf')


    X_val_feat = (
        X_val.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore')
        .select_dtypes(include=[np.number])
    )
    features_per_step = X_val_feat.shape[1]
    X_seq_val = X_val_feat.to_numpy().reshape(-1, 1, features_per_step)  # seq_len = 1

    lstm_model, lstm_classifier, lstm_embeddings, lstm_probs = train_lstm_model(
        params,
        X_seq_val,
        y_val,
        input_dim=features_per_step,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    svm_model, y_pred_hybrid, y_prob_hybrid, metrics_hybrid = trainHybridModel(
        params,
        leaf_embeddings=leaf_embeddings,
        lstm_embeddings=lstm_embeddings,
        y_true=y_val,
        gbdt_probs=probability_outputs,  # from calibrated XGBoost
        lstm_probs=lstm_probs  # this should be generated after training LSTM
    )
    y_prediction = y_val_probList.mean(axis=1)

    optimal_threshold, best_f1 = getOptimalThreshold(y_val, y_prediction)
    print(f"Optimal Threshold on Validation: {optimal_threshold}")
    print(f"Best F1 Score: {best_f1}")

    print("🔁 Hybrid Model Validation Metrics:")
    for k, v in metrics_hybrid.items():
        print(f"{k}: {v:.4f}")

    outHybridFilename = f"./{outdir}/valhybrid.csv"
    with open(outHybridFilename, 'a' if path.exists(outHybridFilename) else 'w', newline='') as file:
        writer = csv.writer(file)
        if not path.exists(outHybridFilename):
            writer.writerow(["Desc", "Exp", "Y_Val", "Y_Prob", "Y_Pred"])
        for idx in range(len(y_val)):
            writer.writerow([outdir, exp, y_val[idx], y_prob_hybrid[idx], y_pred_hybrid[idx]])

    plotHybridEvaluation(y_val, y_prob_hybrid, title="Hybrid Validation",
                         filename=f"{outdir}/hybrid_val_eval_{exp}.pdf")

    # Test
    X_test_feat = (
        X_test.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore')
        .select_dtypes(include=[np.number])
    )
    features_per_step_test = X_test_feat.shape[1]
    X_seq_test = X_test_feat.to_numpy().reshape(-1, 1, features_per_step_test)  # seq_len = 1

    # Apply normalization first (Athlete ID is still available here)
    X_test_normalized = X_test.apply(lambda x: normalize2(x, X_test_means, X_test_std, x['Athlete ID']), axis=1)

    # Now drop columns that shouldn't go into the model
    X_test_clean = X_test_normalized.drop(columns=['injury', 'Date', 'Athlete ID'], errors='ignore')

    # Convert to NumPy array
    X_test_np = X_test_clean.to_numpy()
    leaf_embeddings_test = model.apply(X_test_np)
    y_test = np.array(X_test['injury']).astype(int)

    from scipy.special import expit  # sigmoid

    # Get GBDT probabilities
    gbdt_probs_test = calib_model.predict_proba(X_test_np)[:, 1]

    # Get LSTM probabilities from raw logits
    # LSTM probabilities on test (use the trained classifier head)
    lstm_model.eval()
    lstm_classifier.eval()
    with torch.no_grad():
        Xt = torch.tensor(X_seq_test, dtype=torch.float32).to(device)
        logits_test = lstm_classifier(lstm_model(Xt))
        lstm_probs_test = torch.sigmoid(logits_test).cpu().numpy().ravel()

    y_pred_hybrid_test, y_prob_hybrid_test, metrics_hybrid_test = applyHybridModel(
        svm_model=svm_model,
        lstm_model=lstm_model,
        X_test_seq=X_seq_test,
        leaf_embeddings_test=leaf_embeddings_test,
        y_test=y_test,
        validated_threshold=optimal_threshold,
        gbdt_probs_test=gbdt_probs_test,
        lstm_probs_test=lstm_probs_test,
        device=device # ensure same weights
    )

    print("🧪 Hybrid Model Test Metrics:")
    for k, v in metrics_hybrid_test.items():
        print(f"{k}: {v:.4f}")

    outHybridTestFilename = f"./{outdir}/testhybrid.csv"
    with open(outHybridTestFilename, 'a' if path.exists(outHybridTestFilename) else 'w', newline='') as file:
        writer = csv.writer(file)
        if not path.exists(outHybridTestFilename):
            writer.writerow(["Desc", "Exp", "Y_Test", "Y_Prob", "Y_Pred"])
        for idx in range(len(y_test)):
            writer.writerow([outdir, exp, y_test[idx], y_prob_hybrid_test[idx], y_pred_hybrid_test[idx]])

    plotHybridEvaluation(y_test, y_prob_hybrid_test, title="Hybrid Test",
                         filename=f"{outdir}/hybrid_test_eval_{exp}.pdf")



    outValBaggingFilename = f"./{outdir}/valbagging.csv"
    with open(outValBaggingFilename, 'a' if path.exists(outValBaggingFilename) else 'w', newline='') as file:
        writer = csv.writer(file)
        if not path.exists(outValBaggingFilename):
            writer.writerow(["Desc", "Exp", "Y_Val", "Y_Pred"])
        for idx in range(len(y_val)):
            writer.writerow([outdir, exp, y_val[idx], y_prediction[idx]])

    X_trainval_org = X_trainval_org.drop(
        X_trainval_org[~X_trainval_org['Athlete ID'].isin(X_train_bag['Athlete ID'].unique())].index, inplace=False)

    valSamples = pd.concat([
        X_trainval_org[X_trainval_org['injury'] == 0].sample(len(X_test[X_test['injury'] == 0])),
        X_trainval_org[X_trainval_org['injury'] == 1].sample(len(X_test[X_test['injury'] == 1]))
    ])

    val_thresh, val_auc, val_fpr, val_tpr, val_cm = applyBagging(
        modelList, valSamples, X_train_means, X_train_std, [], aucList,
        f'./{outdir}/calibrate_validation_{exp}.pdf'
    )

    test_thresh, test_auc, test_fpr, test_tpr, test_cm = applyBagging(
        modelList, X_test, X_test_means, X_test_std, val_thresh, aucList,
        f'./{outdir}/calibrate_test_{exp}.pdf'
    )

    results = getVariablesForPrint(val_cm, test_cm)
    writeResults(outdir, results, params, exp, test_thresh, test_auc, val_auc,
                 hybrid_val=metrics_hybrid, hybrid_test=metrics_hybrid_test, metrics_hybrid_test=metrics_hybrid_test)

    aggFeatureRanking = featureRanking.sum(axis=1)

    from sklearn.metrics import precision_score, recall_score, f1_score

    # For validation set
    val_TP = val_cm[1][1]
    val_FN = val_cm[1][0]
    val_FP = val_cm[0][1]
    val_TN = val_cm[0][0]

    val_true = np.array([1] * val_TP + [1] * val_FN + [0] * val_FP + [0] * val_TN)
    val_pred = np.array([1] * val_TP + [0] * val_FN + [1] * val_FP + [0] * val_TN)
    # Or, preferably, get the actual predictions used in applyBagging/validation set
    # But if not, use the below approach (if valSamples and predictions are accessible).

    # If you have the actual predictions/probabilities and true labels, use:
    # val_pred = (val_pred_proba >= val_thresh).astype(int)
    # val_true = val_true_labels

    # But with only confusion matrix:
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
    test_specificity = test_TN / (test_TN + test_FP) if (test_TN + test_FP) > 0 else 0.0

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
        "test_specificity": test_specificity,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1
    }



#Write results to a CSV file.
def writeResults(outdir, results, params, exp, test_thresh, test_auc, val_auc, hybrid_val=None, hybrid_test=None):
    resultsFilename = f"./{outdir}/resultsTest2.csv"
    injuries = results["val_TP"] + results["val_FN"]
    noninjuries = results["val_TN"] + results["val_FP"]

    hybrid_val_auc = hybrid_val["AUC"] if hybrid_val else ""
    hybrid_test_auc = hybrid_test["AUC"] if hybrid_test else ""

    if path.exists(resultsFilename):
        with open(resultsFilename, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                params["nTestAthletes"], params["nbags"], exp, injuries, noninjuries, test_thresh,
                val_auc, results["val_RE"], results["val_SP"], results["val_TP"], results["val_FP"],
                results["val_TN"], results["val_FN"], test_auc, results["test_RE"], results["test_SP"],
                results["test_TP"], results["test_FP"], results["test_TN"], results["test_FN"],
                hybrid_val_auc, hybrid_test_auc
            ])
    else:
        with open(resultsFilename, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                "N", "nbags", "exp",
                "injuries", "non-injuries", "thresh",
                "Val_AUC", "Val_RE", "Val_SP",
                "Val_TP", "Val_FP", "Val_TN", "Val_FN",
                "Test_AUC", "Test_RE", "Test_SP",
                "Test_TP", "Test_FP", "Test_TN", "Test_FN",
                "Hybrid_Val_AUC", "Hybrid_Test_AUC",
                # XGB hyper-params
                "xgb_max_depth", "xgb_n_estimators", "xgb_learning_rate",
                "xgb_subsample", "xgb_colsample_bytree", "xgb_gamma",
                "xgb_reg_alpha", "xgb_reg_lambda",
                # LSTM hyper-params
                "lstm_hidden_dim", "lstm_num_layers", "lstm_dropout",
                "lstm_learning_rate", "lstm_batch_size", "lstm_epochs",
                # SVM hyper-params
                "svm_C", "svm_gamma"
            ])

            writer.writerow([
                params["nTestAthletes"], params["nbags"], exp,
                injuries, noninjuries, test_thresh,
                val_auc, results["val_RE"], results["val_SP"],
                results["val_TP"], results["val_FP"],
                results["val_TN"], results["val_FN"],
                test_auc, results["test_RE"], results["test_SP"],
                results["test_TP"], results["test_FP"],
                results["test_TN"], results["test_FN"],
                hybrid_val_auc, hybrid_test_auc,
                # XGB hyper-params
                params["xgb_max_depth"], params["xgb_n_estimators"],
                params["xgb_learning_rate"], params["xgb_subsample"],
                params["xgb_colsample_bytree"], params["xgb_gamma"],
                params["xgb_reg_alpha"], params["xgb_reg_lambda"],
                # LSTM hyper-params
                params["lstm_hidden_dim"], params["lstm_num_layers"],
                params["lstm_dropout"], params["lstm_learning_rate"],
                params["lstm_batch_size"], params["lstm_epochs"],
                # SVM hyper-params
                params["svm_C"], params["svm_gamma"]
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
        "nExp": 150,  # Number of experiments to run.
        "samplesPerClass": 2048,  # Injury and non-injury samples for training.
        "approachList": ["day"],  # Only the day approach is supported.
        "XGBEstimatorsList": random.choice([256, 512]),
        "XGBDepthList": random.choice([2, 3]),
        # XGB
        "xgb_max_depth": random.choice([3, 5, 7, 9, 11]), # removed 9, 11
        "xgb_n_estimators": random.choice([100, 500, 1000]), # 1000
        "xgb_learning_rate": random.choice([0.01, 0.05, 0.1]), #0.1
        "xgb_subsample": random.choice([0.5, 0.7, 1.0]), #1.0
        "xgb_colsample_bytree": random.choice([0.5, 0.7, 1.0]), #1.0
        "xgb_gamma": random.choice([0, 1, 5]), #5
        "xgb_reg_alpha": random.choice([0, 0.1, 1.0]), #1.0
        "xgb_reg_lambda": random.choice([1.0, 10.0, 100.0]), #100
        # LSTM
        "lstm_hidden_dim": int(np.exp(np.random.uniform(np.log(20), np.log(200)))),
        "lstm_num_layers": random.choice([1, 2]),
        "lstm_dropout": random.choice([0.2, 0.3, 0.5]),
        "lstm_learning_rate": 10 ** np.random.uniform(-6, -2),
        "lstm_input_noise": random.uniform(0, 1),
        "lstm_batch_size": random.choice([32, 64, 128]),
        "lstm_epochs": 20,
        "lstm_patience": 3,
        # SVM
        "svm_C": 2.0 ** random.choice(list(range(-5, 16, 2))),
        "svm_gamma": 2.0 ** random.choice(list(range(-15, 4, 2)))
    }

    dataEx = loadData()

    val_auc = np.zeros(params["nExp"])
    test_auc = np.zeros(params["nExp"])

    y_val = [[0] * params["nExp"] for _ in range(len(params["approachList"]))]
    y_prediction = [[0] * params["nExp"] for _ in range(len(params["approachList"]))]

    for approachidx, approach in enumerate(params["approachList"]):
        dirname = f'{approach}_{params["samplesPerClass"]}'
        if not os.path.isdir(dirname):
            os.mkdir(dirname)

        for exp in np.arange(0, params["nExp"]):

            params = {
                "nTestAthletes": 10,  # Number of last athletes used as test set.
                "nbags": 9,  # Number of XGBoost models.
                "calibrationType": "sigmoid",  # Calibration type (Platt scaling).
                "nExp": 150,  # Number of experiments to run.
                "samplesPerClass": 2048,  # Injury and non-injury samples for training.
                "approachList": ["day"],  # Only the day approach is supported.
                "XGBEstimatorsList": random.choice([256, 512]),
                "XGBDepthList": random.choice([2, 3]),
                # XGB
                "xgb_max_depth": random.choice([3, 5, 7, 9, 11]),  # removed 9, 11
                "xgb_n_estimators": random.choice([100, 500, 1000]),  # 1000
                "xgb_learning_rate": random.choice([0.01, 0.05, 0.1]),  # 0.1
                "xgb_subsample": random.choice([0.5, 0.7, 1.0]),  # 1.0
                "xgb_colsample_bytree": random.choice([0.5, 0.7, 1.0]),  # 1.0
                "xgb_gamma": random.choice([0, 1, 5]),  # 5
                "xgb_reg_alpha": random.choice([0, 0.1, 1.0]),  # 1.0
                "xgb_reg_lambda": random.choice([1.0, 10.0, 100.0]),  # 100
                # LSTM
                "lstm_hidden_dim": int(np.exp(np.random.uniform(np.log(20), np.log(200)))),
                "lstm_num_layers": random.choice([1, 2]),
                "lstm_dropout": random.choice([0.2, 0.3, 0.5]),
                "lstm_learning_rate": 10 ** np.random.uniform(-6, -2),
                "lstm_input_noise": random.uniform(0, 1),
                "lstm_batch_size": random.choice([32, 64, 128]),
                "lstm_epochs": 20,
                "lstm_patience": 3,
                # SVM
                "svm_C": 2.0 ** random.choice(list(range(-5, 16, 2))),
                "svm_gamma": 2.0 ** random.choice(list(range(-15, 4, 2)))
            }

            print(f"Approach = {approach}, N = {params['nTestAthletes']}, nbags = {params['nbags']}, exp = {exp + 1}")
            results = runExperiment(params, approach, exp, dataEx)
            print(val_auc)
            print(test_auc)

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

            # 8) Log results
            output_csv = "EnsembleRandomSearch"
            # On the first trial, write the header (feature names plus trial/config columns)
            if exp == 0:
                header = [
                             "trial",
                             "nTestAthletes",
                             "nbags",
                             "calibrationType",
                             "samplesPerClass",
                             "xgb_max_depth",
                             "xgb_n_estimators",
                             "xgb_learning_rate",
                             "xgb_subsample",
                             "xgb_colsample_bytree",
                             "xgb_gamma",
                             "xgb_reg_alpha",
                             "xgb_reg_lambda",
                             "lstm_hidden_dim",
                             "lstm_num_layers",
                             "lstm_dropout",
                             "lstm_learning_rate",
                             "lstm_input_noise",
                             "lstm_batch_size",
                             "lstm_epochs",
                             "lstm_patience",
                             "svm_c",
                             "svm_patience",
                             "val_AUC", "val_Precision", "val_Recall", "val_F1",
                             "test_AUC", "test_Precision", "test_Recall", "test_F1"
                         ] + list(feature_names)
                with open(output_csv, "w", newline="") as f:
                    csv.writer(f).writerow(header)

            # Log everything in the correct order
            row = [
                      exp,
                      params["nTestAthletes"],
                      params["nbags"],
                      params["calibrationType"],
                      params["samplesPerClass"],
                      params["xgb_max_depth"],
                      params["xgb_n_estimators"],
                      params["xgb_learning_rate"],
                      params["xgb_subsample"],
                      params["xgb_colsample_bytree"],
                      params["xgb_gamma"],
                      params["xgb_reg_alpha"],
                      params["xgb_reg_lambda"],
                      params["lstm_hidden_dim"],
                      params["lstm_num_layers"],
                      params["lstm_dropout"],
                      params["lstm_learning_rate"],
                      params["lstm_input_noise"],
                      params["lstm_batch_size"],
                      params["lstm_epochs"],
                      params["lstm_patience"],
                      params["svm_C"],
                      params["svm_gamma"],
                      val_AUC, val_Precision, val_Recall, val_F1,
                      test_AUC, test_Precision, test_Recall, test_F1
                  ] + list(feature_ranking)
            with open(output_csv, "a", newline="") as f:
                csv.writer(f).writerow(row)



            if not path.exists(f"./{approach}_{params['samplesPerClass']}/featureranking.csv"):
                with open(f'./{approach}_{params["samplesPerClass"]}/featureranking.csv', 'w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(featureNames)



            if exp == 0:
                aggFeatureRanking = feature_ranking
            else:
                aggFeatureRanking = aggFeatureRanking.add(feature_ranking)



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


main()