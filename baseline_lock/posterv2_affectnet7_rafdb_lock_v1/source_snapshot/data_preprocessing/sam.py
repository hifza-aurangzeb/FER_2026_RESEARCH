import torch


class SAM(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        base_optimizer,
        rho=0.05,
        adaptive=False,
        **kwargs,
    ):
        if rho < 0.0:
            raise ValueError(
                f"rho must be non-negative, received {rho}"
            )

        defaults = {
            "rho": rho,
            "adaptive": adaptive,
            **kwargs,
        }

        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer(
            self.param_groups,
            **kwargs,
        )

        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()

        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for parameter in group["params"]:
                if parameter.grad is None:
                    continue

                self.state[parameter]["old_p"] = (
                    parameter.data.clone()
                )

                perturbation = (
                    torch.pow(parameter, 2)
                    if group["adaptive"]
                    else 1.0
                )

                perturbation = (
                    perturbation
                    * parameter.grad
                    * scale.to(parameter)
                )

                parameter.add_(perturbation)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue

                old_parameter = self.state[
                    parameter
                ].pop("old_p", None)

                if old_parameter is None:
                    raise RuntimeError(
                        "SAM second_step called before first_step."
                    )

                parameter.data.copy_(old_parameter)

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is None:
            raise RuntimeError(
                "SAM requires a closure when step() is used."
            )

        closure = torch.enable_grad()(closure)

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0][
            "params"
        ][0].device

        norms = []

        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue

                multiplier = (
                    torch.abs(parameter)
                    if group["adaptive"]
                    else 1.0
                )

                norms.append(
                    (
                        multiplier * parameter.grad
                    ).norm(p=2).to(shared_device)
                )

        if not norms:
            return torch.tensor(
                0.0,
                device=shared_device,
            )

        return torch.norm(
            torch.stack(norms),
            p=2,
        )

    def state_dict(self):
        return {
            "sam_state": super().state_dict(),
            "base_optimizer_state": (
                self.base_optimizer.state_dict()
            ),
        }

    def load_state_dict(self, state_dict):
        if (
            "sam_state" in state_dict
            and "base_optimizer_state" in state_dict
        ):
            super().load_state_dict(
                state_dict["sam_state"]
            )

            self.base_optimizer.load_state_dict(
                state_dict["base_optimizer_state"]
            )

            self.param_groups = (
                self.base_optimizer.param_groups
            )
        else:
            # Backward compatibility with older checkpoints.
            super().load_state_dict(state_dict)
            self.base_optimizer.param_groups = (
                self.param_groups
            )
