from mytorch import Tensor


def CategoricalCrossEntropy(preds: Tensor, label: Tensor):
    "TODO: implement Categorical Cross Entropy loss"

    categorial_cross_entropy = -(preds.log() * label).sum()

    return categorial_cross_entropy
