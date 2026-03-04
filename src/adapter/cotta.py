from copy import deepcopy

import torch
import torch.nn as nn

from src.adapter.base_adapter import BaseAdapter
from src.utils.custom_transforms import get_tta_transforms
from src.utils.loss_func import softmax_entropy


class CoTTA(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(CoTTA, self).__init__(cfg, model, optimizer)

        self.mt_alpha = cfg.ADAPTER.CoTTA.MT_ALPHA
        self.rst_m = cfg.ADAPTER.CoTTA.RST_M
        self.ap = cfg.ADAPTER.CoTTA.AP
        self.n_aug = cfg.ADAPTER.CoTTA.N_AUG

        # Save initial state for stochastic restore and build teacher/anchor.
        self.model_state = deepcopy(self.model.state_dict())
        self.optimizer_state = deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None
        self.model_ema = self.build_ema(self.model)
        self.model_anchor = self.build_ema(self.model)
        self.transform = get_tta_transforms(cfg)

    def reset(self):
        if self.model_state is None:
            raise RuntimeError("cannot reset without saved model state")
        self.model.load_state_dict(self.model_state, strict=True)
        if self.optimizer is not None and self.optimizer_state is not None:
            self.optimizer.load_state_dict(self.optimizer_state)
        self.model_ema = self.build_ema(self.model)
        self.model_anchor = self.build_ema(self.model)

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer, label=None):
        outputs = model(batch_data)

        with torch.no_grad():
            anchor_prob = torch.softmax(self.model_anchor(batch_data), dim=1).max(1)[0]
            standard_ema = self.model_ema(batch_data)

            outputs_emas = []
            for _ in range(self.n_aug):
                outputs_ema_aug = self.model_ema(self.transform(batch_data)).detach()
                outputs_emas.append(outputs_ema_aug)

            if anchor_prob.mean(0) < self.ap:
                outputs_ema = torch.stack(outputs_emas).mean(0)
            else:
                outputs_ema = standard_ema

        loss = softmax_entropy(outputs, outputs_ema).mean(0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        self.model_ema = self.update_ema_variables(self.model_ema, self.model, self.mt_alpha)

        # Stochastic restore from initial source model.
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            mask = (torch.rand_like(param) < self.rst_m).to(param.dtype)
            with torch.no_grad():
                param.data = self.model_state[name].to(param.device) * mask + param.data * (1.0 - mask)

        return outputs_ema

    @staticmethod
    def update_ema_variables(ema_model, model, alpha_teacher):
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1 - alpha_teacher) * param[:].data[:]
        return ema_model

    def configure_model(self, model: nn.Module):
        model.train()
        model.requires_grad_(True)
        return model
