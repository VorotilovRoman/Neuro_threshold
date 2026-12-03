"""Mask and training-parameter contracts shared by segmentation workers."""

import numpy as np
from utils_new.import_export.images import read_index_mask


def validate_mask_files(paths, num_classes, ignore_index=None, *, check=lambda:None):
    """Read EVERY source mask before training; never silently relabel bad IDs."""
    for path in paths:
        check()
        mask = read_index_mask(path, ignore_index=ignore_index)
        if mask.ndim != 2 or mask.dtype.kind not in "bui":
            raise ValueError(f"{path}: нужна одноканальная индексная маска, не RGB.")
        if num_classes > 1:
            valid = (mask >= 0) & (mask < num_classes)
            if ignore_index is not None:
                valid |= mask == ignore_index
            if not valid.all():
                raise ValueError(
                    f"{path}: индексы маски {np.unique(mask[~valid])[:10].tolist()} вне диапазона 0..{num_classes - 1}."
                )


def apply_decoder_dropout(model, probability):
    """SMP U-Net has no decoder_dropout argument. Apply it to decoder features.

    A forward hook adds no state_dict keys and is disabled by model.eval().
    Inference/export therefore use the same original network parameter names.
    """
    if not np.isfinite(probability) or not 0 <= probability < 1:
        raise ValueError("Dropout должен быть в диапазоне [0, 1).")
    if probability:
        from torch.nn import functional

        model.decoder.register_forward_hook(
            lambda module, inputs, output: functional.dropout2d(
                output, p=probability, training=module.training
            )
        )


def build_semantic_model(cfg):
    """Same SMP architecture for training and checkpoint inference, no activation."""
    import segmentation_models_pytorch as smp

    weights = (
        cfg["encoder_weights"] if cfg["pretrained"] and not cfg["model_path"] else None
    )
    common = dict(
        encoder_name=cfg["encoder"] if cfg["kind"] in ("unet", "segformer") else cfg["backbone"],
        encoder_weights=weights,
        in_channels=3,
        classes=cfg["num_classes"],
    )
    if cfg["architecture"] in ("unet", "unetplusplus"):
        constructor = (
            smp.UnetPlusPlus if cfg["architecture"] == "unetplusplus" else smp.Unet
        )
        model = constructor(
            **common,
            decoder_channels=cfg["decoder_channels"],
            decoder_use_batchnorm=True,
        )
        apply_decoder_dropout(model, cfg["dropout"])
    elif cfg["architecture"] == "segformer":
        model = smp.Segformer(
            **common, decoder_segmentation_channels=cfg["decoder_segmentation_channels"]
        )
        apply_decoder_dropout(model, cfg["dropout"])
    else:
        constructor = (
            smp.DeepLabV3Plus
            if cfg["architecture"] == "deeplabv3plus"
            else smp.DeepLabV3
        )
        model = constructor(
            **common,
            encoder_output_stride=cfg["output_stride"],
            decoder_atrous_rates=cfg["atrous_rates"],
        )
    return model
