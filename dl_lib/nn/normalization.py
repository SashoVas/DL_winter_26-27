import torch

from dl_lib.nn.module import Module


class BatchNorm1d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.gamma = torch.ones(num_features, requires_grad=True)
        self.beta = torch.zeros(num_features, requires_grad=True)
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)
        self.momentum = momentum
        self.eps = eps

    def forward(self, x):

        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            with torch.no_grad():
                unbiased_var = x.var(dim=0, unbiased=True)
                self.running_mean = (
                    self.running_mean * (1 - self.momentum) + mean * self.momentum
                )
                self.running_var = (
                    self.running_var * (1 - self.momentum)
                    + unbiased_var * self.momentum
                )
        else:
            mean = self.running_mean
            var = self.running_var

        return (self.gamma * (x - mean)) / (torch.sqrt(var + self.eps)) + self.beta

    def parameters(self):
        return [self.gamma, self.beta]


class LayerNorm(Module):
    def __init__(
        self,
        normalized_shape: int,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.gamma = torch.ones(normalized_shape, requires_grad=True)
        self.beta = torch.zeros(normalized_shape, requires_grad=True)
        self.eps = eps

    def parameters(self):
        return [self.gamma, self.beta]

    def forward(self, x):

        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)

        return (self.gamma * (x - mean)) / (torch.sqrt(var + self.eps)) + self.beta


class BatchNorm2d(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()

        self.gamma = torch.ones(1, num_features, 1, 1, requires_grad=True)
        self.beta = torch.zeros(1, num_features, 1, 1, requires_grad=True)

        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)
        self.momentum = momentum
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        unbatched = x.dim() == 3
        if unbatched:
            x = x.unsqueeze(0)
        if self.training:
            mean = x.mean(dim=(0, -1, -2))
            var = x.var(dim=(0, -1, -2), unbiased=False)
            with torch.no_grad():
                unbiased_var = x.var(dim=(0, -1, -2), unbiased=True)
                self.running_mean = (
                    self.running_mean * (1 - self.momentum) + mean * self.momentum
                )
                self.running_var = (
                    self.running_var * (1 - self.momentum)
                    + unbiased_var * self.momentum
                )
        else:
            mean = self.running_mean
            var = self.running_var

        res = (self.gamma * (x - mean.view(1, self.num_features, 1, 1))) / (
            (torch.sqrt(var.view(1, self.num_features, 1, 1) + self.eps)) + self.beta
        )
        return res.squeeze(0) if unbatched else res

    def parameters(self):
        return [self.gamma, self.beta]


class GroupNorm2d(Module):
    def __init__(
        self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True
    ):
        super().__init__()
        self.gamma: torch.Tensor | None = None
        self.beta: torch.Tensor | None = None
        if affine:
            self.gamma = torch.ones(1, num_channels, 1, 1, requires_grad=True)
            self.beta = torch.zeros(1, num_channels, 1, 1, requires_grad=True)
        self.num_groups = num_groups
        self.channels_per_group = num_channels // num_groups
        self.eps = eps

    def forward(self, x):
        unbatched = x.dim() == 3
        if unbatched:
            x = x.unsqueeze(0)

        mean = torch.zeros_like(x)
        var = torch.zeros_like(x)
        for group in range(self.num_groups):
            mean[
                :,
                group * self.channels_per_group : (group + 1) * self.channels_per_group,
                :,
                :,
            ] = x[
                :,
                group * self.channels_per_group : (group + 1) * self.channels_per_group,
                :,
                :,
            ].mean(dim=(-1, -2, -3), keepdim=True)
            var[
                :,
                group * self.channels_per_group : (group + 1) * self.channels_per_group,
                :,
                :,
            ] = x[
                :,
                group * self.channels_per_group : (group + 1) * self.channels_per_group,
                :,
                :,
            ].var(dim=(-1, -2, -3), keepdim=True, unbiased=False)
        # mean = x.mean(dim=(0, -1, -2))
        # var = x.var(dim=(0, -1, -2), unbiased=False)
        if self.gamma is not None and self.beta is not None:
            res = (self.gamma * (x - mean)) / (torch.sqrt(var + self.eps)) + self.beta
        else:
            res = (x - mean) / (torch.sqrt(var + self.eps))
        return res.squeeze(0) if unbatched else res

    def parameters(self) -> list[torch.Tensor]:
        if self.gamma is None or self.beta is None:
            return []
        return [self.gamma, self.beta]
