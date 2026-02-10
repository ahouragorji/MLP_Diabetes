from typing import List

import numpy as np

from mytorch.layer import Layer
from mytorch.optimizer import Optimizer

"TODO: (optional) implement RMSprop optimizer"


class RMSprop(Optimizer):
    def __init__(
        self, layers: List[Layer], learning_rate=0.001, beta=0.9, epsilon=1e-8
    ):
        super().__init__(layers)
        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon

        for layer in self.layers:
            layer.sq_grad_w = np.zeros_like(layer.weight)

            if layer.need_bias:
                layer.sq_grad_b = np.zeros_like(layer.bias)

    def step(self):
        for layer in self.layers:
            layer.sq_grad_w = (self.decay * layer.sq_grad_w) + (1 - self.decay) * (
                layer.weight.grad**2
            )
            layer.weight -= (self.learning_rate * layer.weight.grad) / (
                np.sqrt(layer.sq_grad_w) + 1e-15
            )

            if layer.need_bias:
                layer.sq_grad_b = (self.decay * layer.sq_grad_b) + (1 - self.decay) * (
                    layer.bias.grad**2
                )
                layer.bias -= (self.learning_rate * layer.bias.grad) / (
                    np.sqrt(layer.sq_grad_b) + 1e-15
                )
