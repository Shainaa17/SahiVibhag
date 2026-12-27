import numpy as np


class BaseOptimizer:
    def __init__(self, lr=0.01):
        self.lr = float(lr)
        self.updates = 0

    def reset(self):
        self.updates = 0

    def step(self, params, grads):
        raise NotImplementedError


class BatchGD(BaseOptimizer):
    def __init__(self, lr=0.01):
        super().__init__(lr=lr)

    def step(self, params, grads):
        self.updates += 1
        for k in params:
            params[k] -= self.lr * grads[k]


class SGD(BaseOptimizer):
    def __init__(self, lr=0.01):
        super().__init__(lr=lr)

    def step(self, params, grads):
        self.updates += 1
        for k in params:
            params[k] -= self.lr * grads[k]


class MiniBatchGD(BaseOptimizer):
    def __init__(self, lr=0.01):
        super().__init__(lr=lr)

    def step(self, params, grads):
        self.updates += 1
        for k in params:
            params[k] -= self.lr * grads[k]


class MomentumGD(BaseOptimizer):
    def __init__(self, lr=0.01, beta=0.9):
        super().__init__(lr=lr)
        self.beta = float(beta)
        self.v = {}

    def reset(self):
        super().reset()
        self.v = {}

    def step(self, params, grads):
        self.updates += 1
        for k in params:
            if k not in self.v:
                self.v[k] = np.zeros_like(params[k])
            self.v[k] = self.beta * self.v[k] + self.lr * grads[k]
            params[k] -= self.v[k]


class RMSProp(BaseOptimizer):
    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        super().__init__(lr=lr)
        self.rho = float(rho)
        self.eps = float(eps)
        self.cache = {}

    def reset(self):
        super().reset()
        self.cache = {}

    def step(self, params, grads):
        self.updates += 1
        for k in params:
            if k not in self.cache:
                self.cache[k] = np.zeros_like(params[k])
            self.cache[k] = self.rho * self.cache[k] + (1.0 - self.rho) * (grads[k] ** 2)
            params[k] -= self.lr * grads[k] / (np.sqrt(self.cache[k]) + self.eps)


class Adam(BaseOptimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr=lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m = {}
        self.v = {}
        self.t = 0

    def reset(self):
        super().reset()
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        self.updates += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (grads[k] ** 2)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def get_optimizer(name, lr=0.01, beta=0.9, rho=0.9, beta1=0.9, beta2=0.999, eps=1e-8):
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("batch_gd", "batch", "bgd"):
        return BatchGD(lr=lr)
    if key == "sgd":
        return SGD(lr=lr)
    if key in ("mini_batch_gd", "minibatch_gd", "minibatch", "mbgd"):
        return MiniBatchGD(lr=lr)
    if key in ("momentum", "momentum_gd", "sgd_momentum"):
        return MomentumGD(lr=lr, beta=beta)
    if key == "rmsprop":
        return RMSProp(lr=lr, rho=rho, eps=eps)
    if key == "adam":
        return Adam(lr=lr, beta1=beta1, beta2=beta2, eps=eps)
    raise ValueError(f"Unknown optimizer: {name}")
