import math

import lightning as pl
import torch
from torch import optim
from torchmetrics.text import BLEUScore, ROUGEScore
from transformers import AutoModel  # type: ignore
from yacs.config import CfgNode  # type: ignore

from mol2cap.backbones.graph.momu import MoMu
from mol2cap.backbones.lang.t5 import T5ForMultimodalConditionalGeneration
from mol2cap.backbones.vision.swin import SwinTransformer

torch.serialization.add_safe_globals([CfgNode])

from huggingface_hub import PyTorchModelHubMixin


class T5MultimodalModel(pl.LightningModule, PyTorchModelHubMixin):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.bleu_score = BLEUScore()
        self.rouge_score = ROUGEScore(rouge_keys=("rouge1", "rouge2", "rougeL"))
        use_cuda = bool(getattr(args, "cuda", False)) and torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        self._model_device = device
        # Initialize multimodal text-based model
        self.t5_model = T5ForMultimodalConditionalGeneration.from_pretrained(
            args.t5.pretrained_model_name_or_path,
            n_attention_heads=args.multimodal.n_attention_heads,
            use_visual_feature=args.multimodal.use_visual_feature,
            use_smiles_feature=args.multimodal.use_smiles_feature,
            use_graph_feature=args.multimodal.use_graph_feature,
            use_forget_gate=args.multimodal.use_forget_gate,
            text_feature_dim=args.multimodal.text_feature_dim,
            visual_feature_dim=args.multimodal.visual_feature_dim,
            smiles_feature_dim=args.multimodal.smiles_feature_dim,
            graph_feature_dim=args.multimodal.graph_feature_dim,
            intermidate_dim=args.multimodal.intermediate_dim,
            fusion_encoder_layers=args.multimodal.fusion_encoder_layers,
            fusion_decoder_layers=args.multimodal.fusion_decoder_layers,
        )
        self.t5_model.to(device)

        if args.multimodal.use_visual_feature:
            # Initialize visual model
            self.swin_model = SwinTransformer.from_pretrained(
                args.swin.pretrained_model_name_or_path
            ).to(device)

            if not args.multimodal.trainable_visual:
                self.swin_model.eval()
                for p in self.swin_model.parameters():
                    p.requires_grad = False

        if args.multimodal.use_smiles_feature:
            # Initialize text model
            self.roberta_model = AutoModel.from_pretrained(
                args.roberta.pretrained_model_name_or_path
            )
            self.roberta_model.to(device)

            if not args.multimodal.trainable_smiles:
                self.roberta_model.eval()
                for p in self.roberta_model.parameters():
                    p.requires_grad = False

        if args.multimodal.use_graph_feature:
            self.graph_model = MoMu.from_pretrained(
                args.momu.pretrained_model_name_or_path
            ).to(device)
            if not args.multimodal.trainable_graph:
                self.graph_model.eval()
                for p in self.graph_model.parameters():
                    p.requires_grad = False

    def resize_token_embeddings(self, len_embeddings):
        self.t5_model.resize_token_embeddings(len_embeddings)

    def __prepare_inputs(self, batch):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        smiles_input_ids = batch["smiles_input_ids"]
        smiles_attention_mask = batch["smiles_attention_mask"]
        labels = batch["labels"]
        images = batch["images"]
        graph = batch["graph"]

        t5_device = next(self.t5_model.parameters()).device
        input_ids = input_ids.to(t5_device)
        attention_mask = attention_mask.to(t5_device)
        labels = labels.to(t5_device)

        if self.args.multimodal.use_smiles_feature:
            roberta_device = next(self.roberta_model.parameters()).device
            smiles_input_ids = smiles_input_ids.to(roberta_device)
            smiles_attention_mask = smiles_attention_mask.to(roberta_device)

        if self.args.multimodal.use_visual_feature:
            swin_device = next(self.swin_model.parameters()).device
            images = images.to(swin_device)

        if self.args.multimodal.use_graph_feature:
            graph_device = next(self.graph_model.parameters()).device
            graph = graph.to(graph_device)

        image_features = None
        smiles_features = None
        graph_features = None
        graph_attention_mask = None

        if self.args.multimodal.use_visual_feature:
            if self.args.multimodal.trainable_visual:
                image_features = self.swin_model.forward_features(images, avgpool=False)
            else:
                with torch.no_grad():
                    image_features = self.swin_model.forward_features(
                        images, avgpool=False
                    )

        if self.args.multimodal.use_smiles_feature:
            if self.args.multimodal.trainable_smiles:
                smiles_features = self.roberta_model(
                    input_ids=smiles_input_ids, attention_mask=smiles_attention_mask
                ).last_hidden_state
            else:
                with torch.no_grad():
                    smiles_features = self.roberta_model(
                        input_ids=smiles_input_ids, attention_mask=smiles_attention_mask
                    ).last_hidden_state

        if self.args.multimodal.use_graph_feature:
            if self.args.multimodal.trainable_graph:
                _, graph_features, graph_attention_mask = (
                    self.graph_model.encode_structure(graph)
                )
            else:
                with torch.no_grad():
                    _, graph_features, graph_attention_mask = (
                        self.graph_model.encode_structure(graph)
                    )

            graph_attention_mask = graph_attention_mask.int().to(graph_features.device)
        return (
            input_ids,
            attention_mask,
            smiles_attention_mask,
            graph_attention_mask,
            labels,
            image_features,
            smiles_features,
            graph_features,
        )

    def prepare_inputs(self, batch):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        smiles_input_ids = batch["smiles_input_ids"]
        smiles_attention_mask = batch["smiles_attention_mask"]
        labels = batch["labels"]
        images = batch["images"]
        graph = batch["graph"]

        t5_device = next(self.t5_model.parameters()).device
        input_ids = input_ids.to(t5_device)
        attention_mask = attention_mask.to(t5_device)
        labels = labels.to(t5_device)

        if self.args.multimodal.use_smiles_feature:
            roberta_device = next(self.roberta_model.parameters()).device
            smiles_input_ids = smiles_input_ids.to(roberta_device)
            smiles_attention_mask = smiles_attention_mask.to(roberta_device)

        if self.args.multimodal.use_visual_feature:
            swin_device = next(self.swin_model.parameters()).device
            images = images.to(swin_device)

        if self.args.multimodal.use_graph_feature:
            graph_device = next(self.graph_model.parameters()).device
            graph = graph.to(graph_device)

        image_features = None
        smiles_features = None
        graph_features = None
        graph_attention_mask = None

        if self.args.multimodal.use_visual_feature:
            if self.args.multimodal.trainable_visual:
                image_features = self.swin_model.forward_features(images, avgpool=False)
            else:
                with torch.no_grad():
                    image_features = self.swin_model.forward_features(
                        images, avgpool=False
                    )

        if self.args.multimodal.use_smiles_feature:
            if self.args.multimodal.trainable_smiles:
                smiles_features = self.roberta_model(
                    input_ids=smiles_input_ids, attention_mask=smiles_attention_mask
                ).last_hidden_state
            else:
                with torch.no_grad():
                    smiles_features = self.roberta_model(
                        input_ids=smiles_input_ids, attention_mask=smiles_attention_mask
                    ).last_hidden_state

        if self.args.multimodal.use_graph_feature:
            if self.args.multimodal.trainable_graph:
                _, graph_features, graph_attention_mask = (
                    self.graph_model.encode_structure(graph)
                )
            else:
                with torch.no_grad():
                    _, graph_features, graph_attention_mask = (
                        self.graph_model.encode_structure(graph)
                    )

            graph_attention_mask = graph_attention_mask.int().to(graph_features.device)
        return (
            input_ids,
            attention_mask,
            smiles_attention_mask,
            graph_attention_mask,
            labels,
            image_features,
            smiles_features,
            graph_features,
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        labels=None,
        image_features=None,
        smiles_features=None,
        smiles_attention_mask=None,
        graph_features=None,
        graph_attention_mask=None,
    ):
        labels[labels == self.args.tokenizer.pad_token_id] = -100

        output = self.t5_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            image_features=image_features,
            smiles_features=smiles_features,
            smiles_attention_mask=smiles_attention_mask,
            graph_features=graph_features,
            graph_attention_mask=graph_attention_mask,
            output_attentions=True,  # ADD HERE
        )

        return output.loss, output.logits

    def forward2(
        self,
        input_ids,
        attention_mask,
        labels=None,
        image_features=None,
        smiles_features=None,
        smiles_attention_mask=None,
        graph_features=None,
        graph_attention_mask=None,
    ):
        labels[labels == self.args.tokenizer.pad_token_id] = -100

        output = self.t5_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            image_features=image_features,
            smiles_features=smiles_features,
            smiles_attention_mask=smiles_attention_mask,
            graph_features=graph_features,
            graph_attention_mask=graph_attention_mask,
            output_attentions=True,  # ADD HERE
        )

        return output

    def training_step(self, batch, batch_idx):
        (
            input_ids,
            attention_mask,
            smiles_attention_mask,
            graph_attention_mask,
            labels,
            image_features,
            smiles_features,
            graph_features,
        ) = self.__prepare_inputs(batch)
        loss, _ = self(
            input_ids,
            attention_mask,
            labels,
            image_features,
            smiles_features,
            smiles_attention_mask,
            graph_features,
            graph_attention_mask,
        )
        batch_size = input_ids.size(0)
        self.log("train_loss", loss, prog_bar=True, logger=True, batch_size=batch_size)

        return loss

    def validation_step(self, batch, batch_idx):
        (
            input_ids,
            attention_mask,
            smiles_attention_mask,
            graph_attention_mask,
            labels,
            image_features,
            smiles_features,
            graph_features,
        ) = self.__prepare_inputs(batch)
        batch_size = input_ids.size(0)
        loss, _ = self(
            input_ids,
            attention_mask,
            labels,
            image_features,
            smiles_features,
            smiles_attention_mask,
            graph_features,
            graph_attention_mask,
        )
        self.log("eval_loss", loss, prog_bar=True, logger=True, batch_size=batch_size)

        # Generate Predictions with full batch, not just smiles,
        #  because generate_captioning calls prepare_inputs and expects a full batch
        preds = self.generate_captioning(batch)
        targets = batch["caption"]

        # Compute BLEU and ROUGE scores for the batch
        batch_bleu = self.bleu_score(preds, [[t] for t in targets])
        rouge_scores = self.rouge_score(preds, targets)

        self.log(
            "val/bleu4",
            batch_bleu,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            "val/rouge1",
            rouge_scores["rouge1_fmeasure"],
            on_step=True,
            on_epoch=True,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            "val/rouge2",
            rouge_scores["rouge2_fmeasure"],
            on_step=True,
            on_epoch=True,
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            "val/rougeL",
            rouge_scores["rougeL_fmeasure"],
            on_step=True,
            on_epoch=True,
            logger=True,
            batch_size=batch_size,
        )

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.args.lr)
        train_data_len = self.args.train_size // self.args.grad_accum
        max_iter = self.args.epochs * train_data_len
        warmup_steps = int(max_iter * self.args.warmup_ratio)
        scheduler = {
            "scheduler": self.cosine_scheduler(optimizer, max_iter, warmup_steps),
            "name": "learning_rate",
            "interval": "step",
        }
        return [optimizer], [scheduler]

    def generate_captioning(
        self,
        inputs,
        max_length=512,
        num_beams=1,
        do_sample=False,
        temperature=1.0,
        decoder_start_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    ):
        (
            input_ids,
            attention_mask,
            smiles_attention_mask,
            graph_attention_mask,
            labels,
            image_features,
            smiles_features,
            graph_features,
        ) = self.__prepare_inputs(inputs)
        outputs = self.t5_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_features=image_features,
            smiles_features=smiles_features,
            smiles_attention_mask=smiles_attention_mask,
            graph_features=graph_features,
            graph_attention_mask=graph_attention_mask,
            decoder_start_token_id=decoder_start_token_id,
            max_length=max_length,
            num_beams=num_beams,
            do_sample=do_sample,
            temperature=temperature,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        outputs = [
            s.replace("<unk>", "").replace("<pad>", "").replace("</s>", "").strip()
            for s in self.tokenizer.batch_decode(outputs)
        ]

        return outputs

    @staticmethod
    def cosine_scheduler(optimizer, training_steps, warmup_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return current_step / max(1, warmup_steps)
            progress = current_step - warmup_steps
            progress /= max(1, training_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
