from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .images import RENDER_VERSION


def model_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_model(num_classes=5, pretrained=False):
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def transform(training=False):
    from torchvision import transforms as T
    ops = [T.Grayscale(num_output_channels=3), T.Resize((224, 224))]
    if training:
        ops.append(T.RandomAffine(degrees=12, translate=(0.06, 0.06), scale=(0.9, 1.1), fill=0))
    ops += [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return T.Compose(ops)


class Classifier:
    def __init__(self, checkpoint, calibration, device="cpu", require_confirmed=False):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.classes = state["classes"]
        if self.classes != ["S", "G", "R", "T", "UNKNOWN"] or state["render_version"] != RENDER_VERSION:
            raise ValueError("Class order or preprocessing does not match this engine")
        self.model = build_model(len(self.classes))
        self.model.load_state_dict(state["state_dict"])
        self.model.to(self.device).eval()
        self.personal_layer=None
        if 'personalization' in state:
            from .personalized_metric import PersonalizedMetric
            self.personal_layer=PersonalizedMetric(state['personalization'],self.device)
        self.transform = transform()
        self.calibration = json.loads(Path(calibration).read_text(encoding="utf-8"))
        c = self.calibration
        if c["checkpoint_sha256"] != model_hash(checkpoint):
            raise ValueError("Calibration belongs to a different classifier")
        if require_confirmed and c.get("deployment_confirmed") is not True:
            raise ValueError("Evaluate/calibrate on real air-writing validation data before live SPI")
        if require_confirmed and state.get("smoke_test", False):
            raise ValueError("A synthetic/smoke-test checkpoint cannot drive real SPI")
        if not (0 <= c["threshold"] <= 1 and 0 <= c["margin"] <= 1):
            raise ValueError("Invalid acceptance thresholds")

    def predict(self, image, include_probabilities=False):
        with self.torch.inference_mode():
            inputs=self.transform(image).unsqueeze(0).to(self.device)
            novelty=None;base_label=None;base_score=None
            if self.personal_layer is None:
                logits=self.model(inputs)
            else:
                features=self.model.avgpool(self.model.features(inputs)).flatten(1)
                logits=self.model.classifier(features)
                base_probabilities=logits.softmax(1)[0]
                base_index=int(base_probabilities.argmax())
                base_label=self.classes[base_index];base_score=float(base_probabilities[base_index])
                logits,novelty=self.personal_layer.apply(logits,features)
            probabilities=logits.softmax(dim=1)[0]
            values, indices = probabilities.topk(2)
        label = self.classes[int(indices[0])]
        score, margin = float(values[0]), float(values[0]-values[1])
        accepted = (label != "UNKNOWN" and score >= self.calibration["threshold"]
                    and margin >= self.calibration["margin"])
        if novelty is not None:accepted=bool(accepted and novelty['passed'][0])
        result={"label": label, "score": score, "margin": margin, "accepted": accepted,
                "decision_label":label if accepted else "UNKNOWN"}
        if novelty is not None:
            result.update({'base_label':base_label,'base_score':base_score,
                'personalization_hit':bool(novelty['personal_hit'][0]),
                'novelty':{key:bool(value[0]) if key in ('passed','personal_hit','sg_specialist_hit') else float(value[0]) for key,value in novelty.items()},
                'rejection_reason':'novelty_rejected' if label!='UNKNOWN' and not novelty['passed'][0] else None})
        if include_probabilities:
            result['probabilities']=dict(zip(self.classes,probabilities.cpu().tolist()))
        return result
