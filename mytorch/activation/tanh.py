from mytorch import Tensor


def tanh(x: Tensor) -> Tensor:
    """
    TODO: (optional) implement tanh function
    hint: you can do it using function you've implemented (not directly define grad func)
    """

    data = (x.exp() - (-x).exp()) * ((x.exp() + (-x).exp()) ** -1)

    return data
