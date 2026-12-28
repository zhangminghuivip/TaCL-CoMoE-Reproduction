"""Run the published TaCL-CoMoE objective through the supplied MoELoRA entry point."""
import json

import torch
from torch.nn import functional as F
from transformers import HfArgumentParser, Seq2SeqTrainingArguments

import src.MLoRA.main as mlora_main
from src.MLoRA.arguments import DataTrainingArguments, ModelArguments
from src.MLoRA.losses import SupConLoss


class PaperTrainer(mlora_main.Seq2SeqTrainer):
    # Objective supplied in the paper repository, commit f8a46af40dbd15d911bb032ef3afd61026fc54fe.
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        task_ids = inputs.get("task_id")
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        if labels is None or task_ids is None:
            return (loss, outputs) if return_outputs else loss

        criterion = SupConLoss(loss_scaling_factor=0.1, temperature=0.1)
        (hate_feats, hate_labels) = ([], [])
        (stance_feats, stance_labels) = ([], [])
        ner_feats = []
        topic_feats = []
        for (i, (batch_label, batch_task_id)) in enumerate(zip(labels, task_ids)):
            valid_ids = batch_label[batch_label != -100].tolist()
            if not valid_ids:
                continue
            text = self.tokenizer.decode(valid_ids, skip_special_tokens=True)
            if batch_task_id.item() == 1:
                hate_label = self.get_hate_label(text)
                hate_feats.append(outputs.hate_pred[i])
                hate_labels.append(hate_label)
                print(f'hate_labels: {hate_label}')
            if batch_task_id.item() == 2:
                ner_feats.append(outputs.ner_pred[i])
            elif batch_task_id.item() == 3:
                stance_label = self.get_stance_label(text)
                stance_feats.append(outputs.stance_pred[i])
                stance_labels.append(stance_label)
                print(f'stance_label: {stance_label}')
            elif batch_task_id.item() == 4:
                topic_feats.append(outputs.topic_pred[i])
        device = inputs['task_id'].device
        hate_contrastive_loss = torch.tensor(0.0, device=device)
        stance_contrastive_loss = torch.tensor(0.0, device=device)
        ner_contrastive_loss = torch.tensor(0.0, device=device)
        topic_contrastive_loss = torch.tensor(0.0, device=device)
        if hate_feats:
            hate_tensor = F.normalize(torch.stack(hate_feats), p=2.0, dim=1)
            if hate_tensor.dim() == 4:
                hate_tensor = hate_tensor.squeeze(1)
            hate_label_tensor = torch.tensor(hate_labels, device=hate_tensor.device)
            hate_contrastive_loss = criterion(hate_tensor, hate_label_tensor)

        if stance_feats:
            stance_tensor = F.normalize(torch.stack(stance_feats), p=2.0, dim=1)
            if stance_tensor.dim() == 4:
                stance_tensor = stance_tensor.squeeze(1)
            stance_label_tensor = torch.tensor(stance_labels, device=stance_tensor.device)
            stance_contrastive_loss = criterion(stance_tensor, stance_label_tensor)
        if ner_feats:
            ner_tensor = F.normalize(torch.stack(ner_feats), p=2.0, dim=1)
            if ner_tensor.dim() == 4:
                ner_tensor = ner_tensor.squeeze(1)
            ner_contrastive_loss = criterion(ner_tensor)

        if topic_feats:
            topic_tensor = F.normalize(torch.stack(topic_feats), p=2.0, dim=1)
            if topic_tensor.dim() == 4:
                topic_tensor = topic_tensor.squeeze(1)
            topic_contrastive_loss = criterion(topic_tensor)

        loss = loss + 0.001 * hate_contrastive_loss + 0.001 * stance_contrastive_loss + 0.001 * ner_contrastive_loss + 0.001 * topic_contrastive_loss
        metrics = {
            "hate-detection": float(hate_contrastive_loss.detach()),
            "stance-detection": float(stance_contrastive_loss.detach()),
            "NER": float(ner_contrastive_loss.detach()),
            "topic_classification": float(topic_contrastive_loss.detach()),
        }
        print("TACL CONTRASTIVE LOSSES:", json.dumps(metrics), flush=True)
        return (loss, outputs) if return_outputs else loss

    def get_hate_label(self, text):
        text = text.lower()
        if 'hate' in text:
            return 1
        elif 'normal' in text:
            return 0
        else:
            return 2

    def get_stance_label(self, text):
        if '1' in text:
            return 1
        elif '0' in text:
            return 0
        else:
            return 2

if __name__ == "__main__":
    mlora_main.Seq2SeqTrainer = PaperTrainer
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    mlora_main.main(parser)
