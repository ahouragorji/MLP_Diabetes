from mytorch import Tensor
from mytorch.layer import Layer
from mytorch.util import initializer


class Linear(Layer):
    def __init__(
        self, inputs: int, outputs: int, need_bias: bool = False, mode="xavier"
    ) -> None:
        self.inputs = inputs
        self.outputs = outputs
        self.need_bias = need_bias
        self.weight: Tensor = None
        self.bias: Tensor = None
        self.initialize_mode = mode

        self.initialize()

    def forward(self, x: Tensor) -> Tensor:
        "TODO: implement forward pass"
        result = x @ self.weight
        if self.need_bias:
            result += self.bias
        return result

    def initialize(self):
        "TODO: initialize weight by initializer function (mode)"
        self.weight = Tensor(
            data=initializer((self.inputs, self.outputs), mode=self.initialize_mode),
            requires_grad=True,
        )

        "TODO: initialize bias by initializer function (zero mode)"
        if self.need_bias:
            self.bias = Tensor(
                data=initializer((self.outputs, 1), mode="zero"), requires_grad=True
            )

    def zero_grad(self):
        "TODO: implement zero grad"
        if self.weight.requires_grad:
            self.weight.zero_grad()
        if self.need_bias and self.bias.requires_grad:
            self.bias.zero_grad()

    def parameters(self):
        "TODO: return weights and bias"
        params = [self.weight]
        if self.need_bias:
            params.append(self.bias)
        return params

    def __str__(self) -> str:
        return "linear - total param: {} - in: {}, out: {}".format(
            self.inputs * self.outputs, self.inputs, self.outputs
        )
