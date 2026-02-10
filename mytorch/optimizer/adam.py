from typing import List

import numpy as np

from mytorch.layer import Layer
from mytorch.optimizer import Optimizer

"TODO: (optional) implement Adam optimizer"


class Adam(Optimizer):
    def __init__(
        self,
        layers: List[Layer],
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        super().__init__(layers)
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2

        for layer in self.layers:
            layer.m_w = np.zeros_like(layer.weight)
            layer.v_w = np.zeros_like(layer.weight)
            if layer.need_bias:
                layer.m_b = np.zeros_like(layer.bias)
                layer.v_b = np.zeros_like(layer.bias)

    def step(self):
        for layer in self.layers:
            layer.m_w = (self.beta1 * layer.m_w) + (1 - self.beta1) * layer.weight.grad
            layer.v_w = (self.beta2 * layer.v_w) + (1 - self.beta2) * (
                layer.weight.grad**2
            )

            m_w_corr = layer.m_w / (1 - self.beta1)
            v_w_corr = layer.v_w / (1 - self.beta2)

            layer.weight -= (self.learning_rate * m_w_corr) / (
                np.sqrt(v_w_corr) + 1e-15
            )

            if layer.need_bias:
                layer.m_b = (self.beta1 * layer.m_b) + (
                    1 - self.beta1
                ) * layer.bias.grad
                layer.v_b = (self.beta2 * layer.v_b) + (1 - self.beta2) * (
                    layer.bias.grad**2
                )

                m_b_corr = layer.m_b / (1 - self.beta1)
                v_b_corr = layer.v_b / (1 - self.beta2)

                layer.bias -= (self.learning_rate * m_b_corr) / (
                    np.sqrt(v_b_corr) + 1e-15
                )

        self.iter_count += 1
