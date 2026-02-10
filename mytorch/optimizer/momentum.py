from typing import List

import numpy as np

from mytorch.layer import Layer
from mytorch.optimizer import Optimizer

"TODO: (optional) implement Momentum optimizer"


class Momentum(Optimizer):
    def __init__(self, layers: List[Layer], learning_rate=0.01, momentum=0.9):
        super().__init__(layers)
        self.learning_rate = learning_rate
        self.momentum = momentum

        for layer in self.layers:
            layer.mom_w = np.zeros_like(layer.weight)

            if layer.need_bias:
                layer.mom_b = np.zeros_like(layer.bias)

    def step(self):
        for layer in self.layers:
            layer.mom_w = ((layer.mom_w + 1) * self.momentum - 1) * layer.weight.grad
            layer.weight += layer.mom_w * self.learning_rate

            if layer.need_bias:
                layer.mom_b = ((layer.mom_b + 1) * self.momentum - 1) * layer.bias.grad
                layer.bias += layer.mom_b * self.learning_rate
