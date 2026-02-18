def compute_metrics(results):
    tp = tn = fp = fn = 0

    for actual, predicted in results:
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1

    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) != 0 else 0
    gm = (tpr * tnr) ** 0.5

    return tpr, tnr, gm
