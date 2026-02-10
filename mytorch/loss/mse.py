from mytorch import Tensor


def MeanSquaredError(preds: Tensor, actual: Tensor):
    "TODO: implement Mean Squared Error loss"

    mean_squared_error = ((preds - actual) ** 2).sum() * (preds.shape[0] ** -1)

    return mean_squared_error
