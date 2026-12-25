from __future__ import annotations

import torch
from ultralytics.models.yolo.detect import DetectionValidator


class RemappedValidator(DetectionValidator):

    remap: dict[int, int] = {}

    def init_metrics(self, model) -> None:
        super().init_metrics(model)
        # 指标表格中的类别名称按数据集配置显示，而不是模型自带的类别名称
        self.names = {int(k): v for k, v in self.data["names"].items()}
        self.metrics.names = self.names

    def postprocess(self, preds):
        outputs = super().postprocess(preds)
        for out in outputs:
            if out["cls"].numel() == 0:
                continue
            src = out["cls"].long()
            lut = torch.full((int(src.max().item()) + 1,), -1, dtype=torch.long, device=src.device)
            for s, dst in self.remap.items():
                if s < len(lut):
                    lut[s] = dst
            mapped = torch.where(src < len(lut), lut[src.clamp(min=0)], torch.full_like(src, -1))
            keep = mapped >= 0
            for key, value in list(out.items()):
                if torch.is_tensor(value) and value.shape[:1] == out["cls"].shape[:1]:
                    out[key] = value[keep]
            out["cls"] = mapped[keep].to(out["cls"].dtype)
        return outputs


def make_remap_validator(mapping: dict[int, int]):
    return type("RemappedValidator", (RemappedValidator,), {"remap": dict(mapping)})
