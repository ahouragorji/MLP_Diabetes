from typing import List

from mytorch.layer import Layer
from mytorch.optimizer import Optimizer


class SGD(Optimizer):
    def __init__(self, layers: List[Layer], learning_rate=0.001):
        super().__init__(layers)
        self.learning_rate = learning_rate

    def step(self):
       

        for layer in self.layers:
            if layer.weight.requires_grad:
                layer.weight.data -= self.learning_rate * layer.weight.grad.data

            if layer.need_bias and layer.bias.requires_grad:
                layer.bias.data -= self.learning_rate * layer.bias.grad.data
