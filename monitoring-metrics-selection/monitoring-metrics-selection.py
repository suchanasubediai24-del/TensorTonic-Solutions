
import math

def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of monitoring metrics.
    """
    n = len(y_true)

    if system_type == "classification":
        tp = tn = fp = fn = 0

        for actual, predicted in zip(y_true, y_pred):
            if actual == 1 and predicted == 1:
                tp += 1
            elif actual == 0 and predicted == 0:
                tn += 1
            elif actual == 0 and predicted == 1:
                fp += 1
            elif actual == 1 and predicted == 0:
                fn += 1

        accuracy = (tp + tn) / n

        precision = tp / (tp + fp) if (tp + fp) != 0 else 0.0

        recall = tp / (tp + fn) if (tp + fn) != 0 else 0.0

        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) != 0 else 0.0)

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    elif system_type == "regression":
        errors = [actual - predicted
                  for actual, predicted in zip(y_true, y_pred)]

        mae = sum(abs(error) for error in errors) / n

        rmse = math.sqrt(sum(error ** 2 for error in errors) / n)

        return {
            "mae": mae,
            "rmse": rmse
        }

    elif system_type == "ranking":
        # Sort by descending predicted score.
        # Python sorting is stable, so tied scores retain input order.
        ranked_indices = sorted(
            range(n),
            key=lambda i: y_pred[i],
            reverse=True
        )

        top_3 = ranked_indices[:3]

        relevant_total = sum(1 for value in y_true if value == 1)
        relevant_top_3 = sum(1 for i in top_3 if y_true[i] == 1)

        precision_at_3 = relevant_top_3 / 3

        recall_at_3 = (
            relevant_top_3 / relevant_total
            if relevant_total != 0 else 0.0
        )

        return {
            "precision_at_3": precision_at_3,
            "recall_at_3": recall_at_3
        }
