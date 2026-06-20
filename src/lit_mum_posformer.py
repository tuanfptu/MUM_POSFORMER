import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pytorch_lightning as pl
from einops import rearrange

# Add third_party/PosFormer to system path to import modules
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "third_party" / "PosFormer"))

from Pos_Former.datamodule import Batch, vocab, vocab_size, label_make_muti
from Pos_Former.model.posformer import PosFormer
from Pos_Former.utils.utils import (
    ExpRateRecorder, Hypothesis, ce_loss_all, ce_loss, to_bi_tgt_out
)


class LitMumPosFormer(pl.LightningModule):
    def __init__(
        self,
        d_model: int = 256,
        growth_rate: int = 24,
        num_layers: int = 16,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.3,
        dc: int = 32,
        cross_coverage: bool = True,
        self_coverage: bool = True,
        beam_size: int = 10,
        max_len: int = 200,
        alpha: float = 1.0,
        early_stopping: bool = False,
        temperature: float = 1.0,
        learning_rate: float = 0.0001,
        patience: int = 20,
        init_checkpoint: str = None,
        mask_ratio: float = 0.15,
        lambda_latex: float = 1.0,
        lambda_mask: float = 0.0,
        lambda_count: float = 0.0,
        lambda_tree: float = 0.0,
        error_weighting: Dict[str, Any] = None,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Initialize core PosFormer model
        self.model = PosFormer(
            d_model=d_model,
            growth_rate=growth_rate,
            num_layers=num_layers,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            dc=dc,
            cross_coverage=cross_coverage,
            self_coverage=self_coverage,
        )

        # 1. Initialize MLM task parameters
        if lambda_mask > 0.0:
            print(f"Initializing MLM (Masked Token) task with ratio {mask_ratio}")
            self.mask_token_embed = nn.Parameter(torch.randn(1, 1, d_model))

        # 2. Initialize Symbol Count task parameters
        if lambda_count > 0.0:
            print(f"Initializing Symbol Count task")
            self.symbol_count_head = nn.Sequential(
                nn.Linear(d_model, 128),
                nn.ReLU(),
                nn.Linear(128, vocab_size),
            )
            self.total_count_head = nn.Sequential(
                nn.Linear(d_model, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
            )

        # 3. Load baseline weights if provided
        if init_checkpoint:
            print(f"Loading base checkpoint weights from: {init_checkpoint}")
            checkpoint = torch.load(init_checkpoint, map_location="cpu")
            state_dict = checkpoint.get("state_dict", checkpoint)
            
            # Remove lit model prefix 'model.' to match internal self.model keys
            cleaned_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("model."):
                    cleaned_state_dict[k[6:]] = v
                else:
                    cleaned_state_dict[k] = v

            missing, unexpected = self.model.load_state_dict(cleaned_state_dict, strict=False)
            print(f"Loaded checkpoint. Missing: {len(missing)} keys, Unexpected: {len(unexpected)} keys.")

        # 4. Load error weights for Error-weighted Loss
        self.error_weights = {}
        if error_weighting and error_weighting.get("enabled"):
            prev_preds_dir = Path(error_weighting["previous_predictions"])
            train_json = prev_preds_dir / "predictions_train.json"
            if train_json.exists():
                print(f"Loading error weighting definitions from: {train_json}")
                with open(train_json, "r", encoding="utf-8") as f:
                    preds = json.load(f)
                max_w = error_weighting.get("max_weight", 2.0)
                min_w = error_weighting.get("min_weight", 1.0)
                for record in preds:
                    img_id = record["image_id"]
                    correct = record["correct"]
                    self.error_weights[img_id] = min_w if correct else max_w
                print(f"Loaded error weights for {len(self.error_weights)} images.")
            else:
                print(f"Warning: train predictions JSON not found at: {train_json}. Loss weighting disabled.")

        self.exprate_recorder = ExpRateRecorder()

    def forward(
        self, img: torch.FloatTensor, img_mask: torch.LongTensor, tgt: torch.LongTensor, logger
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        return self.model(img, img_mask, tgt, logger)

    def forward_decoder_with_mask(
        self, decoder, feature: torch.FloatTensor, mask: torch.LongTensor, tgt: torch.LongTensor, is_masked: torch.BoolTensor = None
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        """Custom forward pass for the Transformer decoder allowing token masking."""
        _, l = tgt.size()
        tgt_mask = decoder._build_attention_mask(l)
        tgt_pad_mask = tgt == vocab.PAD_IDX
        tgt_vocab = tgt

        tgt_emb = decoder.word_embed(tgt)  # [b, l, d]

        # Inject learnable mask token embedding at masked positions
        if is_masked is not None:
            tgt_emb = torch.where(is_masked.unsqueeze(-1), self.mask_token_embed, tgt_emb)

        tgt_emb = decoder.pos_enc(tgt_emb)  # [b, l, d]
        tgt_emb = decoder.norm(tgt_emb)

        h = feature.shape[1]
        src = rearrange(feature, "b h w d -> (h w) b d")
        src_mask = rearrange(mask, "b h w -> b (h w)")
        tgt_emb = rearrange(tgt_emb, "b l d -> l b d")

        out, attn = decoder.model(
            tgt=tgt_emb,
            memory=src,
            height=h,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_mask,
            tgt_vocab=tgt_vocab,
        )

        out_rearrange = rearrange(out, "l b d -> b l d")
        out = decoder.proj(out_rearrange)
        return out, attn

    def training_step(self, batch: Batch, _):
        device = batch.imgs.device
        b = len(batch.indices)

        # 1. Target processing
        tgt, out = to_bi_tgt_out(batch.indices, device)

        # 2. Masking tokens if MLM is enabled
        lambda_mask = self.hparams.lambda_mask
        is_masked = None
        if lambda_mask > 0.0:
            can_mask = (tgt != vocab.PAD_IDX) & (tgt != vocab.SOS_IDX) & (tgt != vocab.EOS_IDX)
            r = torch.rand(tgt.shape, device=device)
            is_masked = can_mask & (r < self.hparams.mask_ratio)

        # 3. Vision backbone encoding
        feature, mask = self.model.encoder(batch.imgs, batch.mask)
        feature = torch.cat((feature, feature), dim=0)  # [2b, h, w, d]
        mask = torch.cat((mask, mask), dim=0)

        # 4. Decode main sequence
        out_hat, _ = self.forward_decoder_with_mask(
            self.model.decoder, feature, mask, tgt, is_masked=is_masked
        )

        # 5. Decode positions and layers (Tree task)
        tgt_list = tgt.cpu().numpy().tolist()
        muti_labels = label_make_muti.tgt2muti_label(tgt_list)
        muti_labels_tensor = torch.FloatTensor(muti_labels).to(device)
        out_layernum, out_pos, _ = self.model.posdecoder(feature, mask, tgt, muti_labels_tensor)

        layer_num, final_pos = label_make_muti.out2layernum_and_pos(tgt_list)
        layer_num_tensor = torch.LongTensor(layer_num).to(device)
        final_pos_tensor = torch.LongTensor(final_pos).to(device)

        _, layer_loss, pos_loss = ce_loss_all(
            out_hat, out, out_layernum, layer_num_tensor, out_pos, final_pos_tensor
        )

        # 6. Calculate Sequence Loss L_latex (with optional sample error weighting)
        error_cfg = self.hparams.error_weighting
        if error_cfg and error_cfg.get("enabled"):
            min_w = error_cfg.get("min_weight", 1.0)
            weights = [self.error_weights.get(img_id, min_w) for img_id in batch.img_bases]
            weights_tensor = torch.tensor(weights, dtype=torch.float, device=device)
            weights_tensor = torch.cat((weights_tensor, weights_tensor), dim=0)  # [2b]

            loss_none = ce_loss(out_hat, out, reduction="none").view(2 * b, -1)
            non_pad_mask = (out != vocab.PAD_IDX).float()
            sample_loss = (loss_none * non_pad_mask).sum(dim=-1) / (non_pad_mask.sum(dim=-1) + 1e-8)
            L_latex = (sample_loss * weights_tensor).mean()
        else:
            L_latex = ce_loss(out_hat, out)

        self.log("train_loss_latex", L_latex, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_loss_pos", pos_loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log("train_loss_layernum", layer_loss, on_step=False, on_epoch=True, sync_dist=True)

        total_loss = self.hparams.lambda_latex * L_latex

        # 7. Add MLM Loss
        if lambda_mask > 0.0:
            if is_masked.any():
                L_mask = F.cross_entropy(out_hat[is_masked], out[is_masked], ignore_index=vocab.PAD_IDX)
            else:
                L_mask = torch.tensor(0.0, device=device)
            self.log("train_loss_mask", L_mask, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            total_loss += lambda_mask * L_mask

        # 8. Add Symbol Count Loss
        lambda_count = self.hparams.lambda_count
        if lambda_count > 0.0:
            pooled = feature.mean(dim=(1, 2))  # [2b, d]
            pred_freq = self.symbol_count_head(pooled)  # [2b, vocab_size]
            pred_total = self.total_count_head(pooled).squeeze(-1)  # [2b]

            # Construct counts
            freq_target = torch.zeros(b, vocab_size, device=device)
            total_count_target = torch.zeros(b, device=device)
            for i, indices in enumerate(batch.indices):
                for idx in indices:
                    if idx != vocab.PAD_IDX and idx != vocab.SOS_IDX and idx != vocab.EOS_IDX:
                        freq_target[i, idx] += 1
                        total_count_target[i] += 1
            freq_target = torch.cat((freq_target, freq_target), dim=0)
            total_count_target = torch.cat((total_count_target, total_count_target), dim=0)

            L_freq = F.l1_loss(pred_freq, freq_target)
            L_total = F.l1_loss(pred_total, total_count_target)
            L_count = L_freq + L_total

            self.log("train_loss_count", L_count, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            total_loss += lambda_count * L_count

        # 9. Add Tree Loss
        lambda_tree = self.hparams.lambda_tree
        if lambda_tree > 0.0:
            L_tree = layer_loss + pos_loss
            self.log("train_loss_tree", L_tree, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            total_loss += lambda_tree * L_tree

        self.log("train_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        return total_loss

    def validation_step(self, batch: Batch, _):
        device = batch.imgs.device
        b = len(batch.indices)
        tgt, out = to_bi_tgt_out(batch.indices, device)
        
        # Check MLM
        lambda_mask = self.hparams.lambda_mask
        is_masked = None
        if lambda_mask > 0.0:
            can_mask = (tgt != vocab.PAD_IDX) & (tgt != vocab.SOS_IDX) & (tgt != vocab.EOS_IDX)
            r = torch.rand(tgt.shape, device=device)
            is_masked = can_mask & (r < self.hparams.mask_ratio)

        # Forward encoder
        feature, mask = self.model.encoder(batch.imgs, batch.mask)
        feature = torch.cat((feature, feature), dim=0)  # [2b, h, w, d]
        mask = torch.cat((mask, mask), dim=0)

        # Main LaTeX output
        out_hat, _ = self.forward_decoder_with_mask(
            self.model.decoder, feature, mask, tgt, is_masked=is_masked
        )

        # PosDecoder output
        tgt_list = tgt.cpu().numpy().tolist()
        muti_labels = label_make_muti.tgt2muti_label(tgt_list)
        muti_labels_tensor = torch.FloatTensor(muti_labels).to(device)
        out_layernum, out_pos, _ = self.model.posdecoder(feature, mask, tgt, muti_labels_tensor)

        layer_num, final_pos = label_make_muti.out2layernum_and_pos(tgt_list)
        layer_num_tensor = torch.LongTensor(layer_num).to(device)
        final_pos_tensor = torch.LongTensor(final_pos).to(device)

        loss, layer_loss, pos_loss = ce_loss_all(
            out_hat, out, out_layernum, layer_num_tensor, out_pos, final_pos_tensor
        )

        self.log("val_loss_latex", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_loss_pos", pos_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_loss_layernum", layer_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        total_val_loss = self.hparams.lambda_latex * loss

        # Log MLM validation loss
        if lambda_mask > 0.0:
            if is_masked.any():
                L_mask = F.cross_entropy(out_hat[is_masked], out[is_masked], ignore_index=vocab.PAD_IDX)
            else:
                L_mask = torch.tensor(0.0, device=device)
            self.log("val_loss_mask", L_mask, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            total_val_loss += lambda_mask * L_mask

        # Log Symbol Count validation loss
        lambda_count = self.hparams.lambda_count
        if lambda_count > 0.0:
            pooled = feature.mean(dim=(1, 2))  # [2b, d]
            pred_freq = self.symbol_count_head(pooled)
            pred_total = self.total_count_head(pooled).squeeze(-1)

            # Construct counts
            freq_target = torch.zeros(b, vocab_size, device=device)
            total_count_target = torch.zeros(b, device=device)
            for i, indices in enumerate(batch.indices):
                for idx in indices:
                    if idx != vocab.PAD_IDX and idx != vocab.SOS_IDX and idx != vocab.EOS_IDX:
                        freq_target[i, idx] += 1
                        total_count_target[i] += 1
            freq_target = torch.cat((freq_target, freq_target), dim=0)
            total_count_target = torch.cat((total_count_target, total_count_target), dim=0)

            L_freq = F.l1_loss(pred_freq, freq_target)
            L_total = F.l1_loss(pred_total, total_count_target)
            L_count = L_freq + L_total

            self.log("val_loss_count", L_count, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            total_val_loss += lambda_count * L_count

        # Log Tree validation loss
        lambda_tree = self.hparams.lambda_tree
        if lambda_tree > 0.0:
            L_tree = layer_loss + pos_loss
            self.log("val_loss_tree", L_tree, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            total_val_loss += lambda_tree * L_tree

        self.log("val_loss", total_val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        hyps = self.approximate_joint_search(batch.imgs, batch.mask)
        self.exprate_recorder([h.seq for h in hyps], batch.indices)
        self.log("val_ExpRate", self.exprate_recorder, prog_bar=True, on_step=False, on_epoch=True)

    def test_step(self, batch: Batch, _):
        start_time = time.time()
        hyps = self.approximate_joint_search(batch.imgs, batch.mask)
        inference_time = time.time() - start_time
        self.exprate_recorder([h.seq for h in hyps], batch.indices)
        return batch.img_bases, [vocab.indices2label(h.seq) for h in hyps], inference_time

    def approximate_joint_search(self, img: torch.FloatTensor, mask: torch.LongTensor) -> List[Hypothesis]:
        return self.model.beam_search(img, mask, **self.hparams)

    def configure_optimizers(self):
        # We optimize all parameters (including baseline weights and new heads)
        optimizer = optim.SGD(
            self.parameters(),
            lr=self.hparams.learning_rate,
            momentum=0.9,
            weight_decay=1e-4,
        )
        
        reduce_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.25,
            patience=self.hparams.patience // self.trainer.check_val_every_n_epoch,
        )
        scheduler = {
            "scheduler": reduce_scheduler,
            "monitor": "val_ExpRate",
            "interval": "epoch",
            "frequency": self.trainer.check_val_every_n_epoch,
            "strict": True,
        }
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
