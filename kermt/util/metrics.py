# Third-party portions originate from GROVER (Tencent AI Lab).
# MIT License
#
# Copyright (c) 2021 Tencent AI Lab.  All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# The following notice applies to NVIDIA-authored modifications only.
# Existing third-party attribution and license notices remain applicable.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use the NVIDIA modifications except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, the NVIDIA
# modifications are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
The evaluation metrics.
"""
import math

import numpy as np
from typing import List, Callable, Union

from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score, mean_absolute_error, r2_score, \
    precision_recall_curve, auc, recall_score, confusion_matrix, matthews_corrcoef as sk_matthews_corrcoef
from scipy.stats import spearmanr

def accuracy(targets: List[int], preds: List[float], threshold: float = 0.5) -> float:
    """
    Computes the accuracy of a binary prediction task using a given threshold for generating hard predictions.

    :param targets: A list of binary targets.
    :param preds: A list of prediction probabilities.
    :param threshold: The threshold above which a prediction is a 1 and below which (inclusive) a prediction is a 0
    :return: The computed accuracy.
    """
    hard_preds = [1 if p > threshold else 0 for p in preds]
    return accuracy_score(targets, hard_preds)


def recall(targets: List[int], preds: List[float], threshold: float = 0.5) -> float:
    """
    Computes the recall of a binary prediction task using a given threshold for generating hard predictions.

    :param targets: A list of binary targets.
    :param preds: A list of prediction probabilities.
    :param threshold: The threshold above which a prediction is a 1 and below which (inclusive) a prediction is a 0
    :return: The computed recall.
    """
    hard_preds = [1 if p > threshold else 0 for p in preds]
    return recall_score(targets, hard_preds)


def sensitivity(targets: List[int], preds: List[float], threshold: float = 0.5) -> float:
    """
    Computes the sensitivity of a binary prediction task using a given threshold for generating hard predictions.

    :param targets: A list of binary targets.
    :param preds: A list of prediction probabilities.
    :param threshold: The threshold above which a prediction is a 1 and below which (inclusive) a prediction is a 0
    :return: The computed sensitivity.
    """
    return recall(targets, preds, threshold)


def specificity(targets: List[int], preds: List[float], threshold: float = 0.5) -> float:
    """
    Computes the specificity of a binary prediction task using a given threshold for generating hard predictions.

    :param targets: A list of binary targets.
    :param preds: A list of prediction probabilities.
    :param threshold: The threshold above which a prediction is a 1 and below which (inclusive) a prediction is a 0
    :return: The computed specificity.
    """
    hard_preds = [1 if p > threshold else 0 for p in preds]
    tn, fp, _, _ = confusion_matrix(targets, hard_preds).ravel()
    return tn / float(tn + fp)


def matthews_corrcoef(targets: List[int], preds: List[float], threshold: float = 0.5) -> float:
    """
    Computes the Matthews correlation coefficient of a binary prediction task using a given threshold
    for generating hard predictions.

    :param targets: A list of binary targets.
    :param preds: A list of prediction probabilities.
    :param threshold: The threshold above which a prediction is a 1 and below which (inclusive) a prediction is a 0
    :return: The computed Matthews correlation coefficient.
    """
    hard_preds = [1 if p > threshold else 0 for p in preds]
    return sk_matthews_corrcoef(targets, hard_preds)


def rmse(targets: List[float], preds: List[float]) -> float:
    """
    Computes the root mean squared error.

    :param targets: A list of targets.
    :param preds: A list of predictions.
    :return: The computed rmse.
    """
    return math.sqrt(mean_squared_error(targets, preds))


def rae(targets: List[float], preds: List[float]) -> float:
    """Relative absolute error: total absolute error over that of a mean predictor.

    RAE = sum|y - yhat| / sum|y - mean(y)|, so 1.0 is "no better than predicting the mean"
    and 0.0 is perfect.
    """
    targets, preds = np.asarray(targets, dtype=float), np.asarray(preds, dtype=float)
    denom = np.sum(np.abs(targets - np.mean(targets)))
    if denom == 0:
        return float("nan")            # a constant target has no mean-predictor baseline
    return float(np.sum(np.abs(targets - preds)) / denom)


def st_rae(targets: List[float], preds: List[float],
           lower: List[float], upper: List[float]) -> float:
    """Soft-Threshold RAE: RAE that forgives predictions inside each target's credible interval.

    Error is the distance from the prediction to the NEAREST bound of the fitted
    dose-response curve's credible interval; a prediction anywhere inside the interval
    scores zero. This exists because low-activity compounds fall below the assay's lowest
    tested dose, so a plain MAE/RAE would penalise a model for missing a point estimate the
    assay itself cannot resolve.

    THE DENOMINATOR is the soft-threshold error of the predict-the-mean baseline -- the
    threshold applies to the baseline too, not only to the model -- so a constant predictor
    scores exactly 1.0. It is not the plain RAE denominator sum|y - mean(y)|.

    THE DENOMINATOR CHANGES ABSOLUTE VALUES, NEVER RANKINGS. It is a function of the targets
    and their intervals alone -- no predictions enter it -- so for a fixed evaluation set it is
    a constant and every arm is rescaled by the same factor. Selection under `--metric st_rae`
    is unaffected.

    Takes four arrays rather than two, so it does not fit get_metric_func's plain (targets,
    preds) signature. It is reached through the needs_bounds path instead, which passes the
    interval arrays as well, and it CAN drive --metric -- see modify_train_args, which requires
    --separate_val_bounds_path and --separate_val_path whenever --metric st_rae is selected.
    """
    targets = np.asarray(targets, dtype=float)
    preds = np.asarray(preds, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    # Distance outside [lower, upper]; zero inside. Bounds may arrive either way round.
    lo, hi = np.minimum(lower, upper), np.maximum(lower, upper)
    outside = np.maximum(0.0, np.maximum(lo - preds, preds - hi))
    # Where an interval is missing, fall back to the plain absolute error.
    missing = ~np.isfinite(lo) | ~np.isfinite(hi)
    outside = np.where(missing, np.abs(targets - preds), outside)
    # The baseline is scored the same way the model is: a constant predictor at mean(y),
    # charged only for the distance outside each interval. Falls back to absolute error on
    # cells with no interval, exactly as the numerator does.
    baseline = np.mean(targets)
    denom_terms = np.maximum(0.0, np.maximum(lo - baseline, baseline - hi))
    denom_terms = np.where(missing, np.abs(targets - baseline), denom_terms)
    denom = np.sum(denom_terms)
    if denom == 0:
        return float("nan")
    return float(np.sum(outside) / denom)


# st_rae takes (targets, preds, lower, upper) rather than (targets, preds). Callers that
# score generically test this flag rather than the function identity, so a future
# interval-aware metric only has to set it too.
st_rae.needs_bounds = True


def get_metric_func(metric: str) -> Callable[[Union[List[int], List[float]], List[float]], float]:
    """
    Gets the metric function corresponding to a given metric name.

    :param metric: Metric name.
    :return: A metric function which takes as arguments a list of targets and a list of predictions and returns.
    """
    # Note: If you want to add a new metric, please also update the parser argument --metric in parsing.py.
    if metric == 'auc':
        return roc_auc_score

    if metric == 'prc-auc':
        return prc_auc

    if metric == 'rae':
        return rae

    if metric == 'st_rae':
        return st_rae

    if metric == 'rmse':
        return rmse

    if metric == 'mae':
        return mean_absolute_error

    if metric == 'r2':
        return r2_score

    if metric == 'accuracy':
        return accuracy

    if metric == 'recall':
        return recall

    if metric == 'sensitivity':
        return sensitivity

    if metric == 'specificity':
        return specificity

    if metric == 'matthews_corrcoef':
        return matthews_corrcoef

    if metric == 'spearmanr':
        return spearman_r

    raise ValueError(f'Metric "{metric}" not supported.')


def prc_auc(targets: List[int], preds: List[float]) -> float:
    """
    Computes the area under the precision-recall curve.

    :param targets: A list of binary targets.
    :param preds: A list of prediction probabilities.
    :return: The computed prc-auc.
    """
    precision, recall, _ = precision_recall_curve(targets, preds)
    return auc(recall, precision)


def spearman_r(targets: List[float], preds: List[float]) -> float:
    """
    Computes Spearman's Rank correlation coefficient
    """

    return spearmanr(targets, preds).statistic