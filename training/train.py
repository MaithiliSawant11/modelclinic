"""Rebuild both ONNX models, fine-tuning the final CodeBERT layer and task head."""
import argparse
from pathlib import Path
import tempfile

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType

from corpus import ISSUES, training_families

OUT = Path(__file__).resolve().parents[1] / "models"


def pool(hidden, mask):
    weights = mask.unsqueeze(-1).float()
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)


class Encoder(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def forward(self, input_ids, attention_mask):
        hidden = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        features = pool(hidden, attention_mask)
        if self.head is None:
            return nn.functional.normalize(features, dim=-1)
        return self.head(features)


def fine_tune(base, tokenizer):
    examples = [item for family in training_families() for item in family]
    labels = torch.tensor([[float(str(i) in tags) for i in range(len(ISSUES))] for tags, _ in examples])
    encoded = tokenizer([text for _, text in examples], padding=True, return_tensors="pt")
    # The first eleven blocks stay frozen. Reuse their outputs for every epoch.
    base.eval().requires_grad_(False)
    with torch.no_grad():
        cached = torch.cat([
            base(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-2]
            for ids, mask in zip(encoded.input_ids.split(16), encoded.attention_mask.split(16))
        ])
    block = base.encoder.layer[-1].requires_grad_(True).train()
    head = nn.Sequential(nn.LayerNorm(base.config.hidden_size), nn.Linear(base.config.hidden_size, len(ISSUES)))
    optimizer = torch.optim.AdamW([{"params": block.parameters(), "lr": 6e-5},
                                   {"params": head.parameters(), "lr": 0.002}])
    counts = labels.sum(0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(labels) - counts) / counts)
    for epoch in range(9):
        total = 0.
        for indices in torch.randperm(len(labels)).split(24):
            mask = encoded.attention_mask[indices]
            attention = (1.0 - mask[:, None, None, :].float()) * torch.finfo(torch.float32).min
            state = block(cached[indices], attention_mask=attention)[0]
            scores = head(pool(state, mask))
            loss = loss_fn(scores, labels[indices])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(block.parameters()) + list(head.parameters()), 1.)
            optimizer.step()
            total += loss.item() * len(indices)
        print(f"epoch {epoch+1}, training loss {total / len(labels):.4f}", flush=True)
    return head


def export(source, name):
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    base = AutoModel.from_pretrained(source, attn_implementation="eager")
    head = fine_tune(base, tokenizer) if name == "codebert" else None
    network = Encoder(base, head).eval()
    sample = tokenizer(["fit_scaler(x)", "show()"], padding=True, return_tensors="pt")
    tokenizer.backend_tokenizer.save(str(OUT / f"{name}.json"))
    with tempfile.TemporaryDirectory() as tmp:
        fp = str(Path(tmp) / "model.onnx")
        axes = {0: "batch", 1: "tokens"}
        torch.onnx.export(network, (sample.input_ids, sample.attention_mask), fp,
                          input_names=["input_ids", "attention_mask"], output_names=["scores"],
                          dynamic_axes={"input_ids": axes, "attention_mask": axes, "scores": {0: "batch"}},
                          opset_version=17, dynamo=False)
        quantize_dynamic(fp, str(OUT / f"{name}.onnx"), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gather"])
    print(name, "exported", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mini", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--code", default="microsoft/codebert-base")
    args = parser.parse_args()
    torch.manual_seed(72)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    export(args.mini, "minilm")
    export(args.code, "codebert")
