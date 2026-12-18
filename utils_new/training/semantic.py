"""Shared semantic-segmentation training for U-Net, DeepLab and SegFormer."""

from concurrent.futures import CancelledError
from datetime import datetime
from pathlib import Path
import math
import random
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils_new.configuration.training import semantic_config
from utils_new.dataset.segmentation import ImageMaskDataset
from utils_new.import_export.mask_yaml import load_training_sources
from utils_new.import_export.training import (
    read_model_meta,
    read_semantic_checkpoint,
    read_weights,
    save_weights,
    save_model_meta,
    save_training_history,
    save_training_reports,
)
from utils_new.import_export.json_objects import write_json_atomic
from utils_new.segmentation.model_metrics import (
    confusion_matrix,
    metrics_from_confusion,
    prediction_labels,
)
from utils_new.training.losses import get_loss_function
from utils_new.training.optimization import (
    ModelEMA,
    PolyLRSchedulerIter,
    _forward_safe,
    predict_batch_multiscale,
    get_optimizer,
    get_scheduler,
    layerwise_optimizer,
    resolve_device,
    set_encoder_phase,
    set_bn_eval,
    probe_batch_size,
    singleton_batchnorm,
)
from utils_new.training.protocol import StopRequest, TrainingStatus, CANCELLED


def stop_check(stop):
    if stop.is_set():
        raise CancelledError("Обучение остановлено.")


def timed_batches(loader, stop, status, title):
    """Check cancellation before/after IO, including the first DataLoader batch."""
    if status: status.stage(title + ': запуск DataLoader')
    stop_check(stop)
    iterator = iter(loader)
    for index in range(len(loader)):
        stop_check(stop)
        if status: status.stage(f'{title}, batch {index+1}/{len(loader)}: чтение снимков/масок', announce=index==0)
        start = monotonic()
        item = next(iterator)
        stop_check(stop)
        yield index, item, monotonic()-start


def build_model(cfg):
    from utils_new.segmentation.training_contracts import build_semantic_model

    model = build_semantic_model(cfg)
    if cfg["model_path"]:
        model.load_state_dict(read_weights(cfg["model_path"]), strict=True)
    return model


def automatic_class_weights(dataset, classes, ignore_index, *, check=lambda:None):
    from utils_new.import_export.images import read_index_mask

    count = np.zeros(max(2, classes), dtype=np.int64)
    for path in dataset.mask_paths:
        check()
        values = read_index_mask(path, ignore_index=ignore_index)
        if ignore_index is not None:
            values = values[values != ignore_index]
        if classes == 1:
            values = (values > 0).astype(np.int64)
        count += np.bincount(values.ravel().astype(np.int64), minlength=len(count))
    if classes == 1:
        return [float(count[0] / count[1]) if count[0] and count[1] else 1.0]
    return (count.sum() / (classes * np.maximum(count, 1))).tolist()


def optimize_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    cfg,
    stop,
    *,
    ema=None,
    poly=None,
    scaler=None,
    status=None,
):
    model.train()
    if cfg["two_phase_training"] and (cfg["_frozen"] or cfg["freeze_bn_second_phase"]):
        set_bn_eval(model.encoder)
    use_fp16 = (
        cfg["use_amp"] and device.type == "cuda" and not torch.cuda.is_bf16_supported()
    )
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    total, samples, pending, steps = 0.0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)

    def step():
        nonlocal pending, steps
        if not pending:
            return
        stop_check(stop)
        if status: status.stage(title + ': шаг оптимизатора/градиенты', announce=False)
        if use_fp16:
            scaler.unscale_(optimizer)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(pending)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        if not torch.isfinite(norm) and not use_fp16:
            raise ValueError("Градиенты содержат NaN/Inf.")
        if use_fp16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if torch.isfinite(norm):
            steps += 1
            cfg['_optimizer_steps'] = cfg.get('_optimizer_steps', 0) + 1
            if ema is not None:
                ema.update(model)
            if poly is not None:
                poly.step()
        optimizer.zero_grad(set_to_none=True)
        pending = 0

    epoch = cfg.get('_epoch', 1)
    title = f'Эпоха {epoch}/{cfg["epochs"]}, обучение'
    last_log = monotonic()
    for index, (images, masks), io_seconds in timed_batches(loader, stop, status, title):
        start = monotonic()
        stop_check(stop)
        if status: status.stage(f'{title}, batch {index+1}/{len(loader)}: передача на {device}', announce=index==0)
        images, masks = images.to(device), masks.to(device)
        valid = (
            masks != cfg["ignore_index"]
            if cfg["ignore_index"] is not None
            else torch.ones_like(masks, dtype=torch.bool)
        )
        if valid.any():
            stop_check(stop)
            if status: status.stage(f'{title}, batch {index+1}/{len(loader)}: forward/loss', announce=index==0)
            with singleton_batchnorm(model, len(images)):
                outputs = _forward_safe(model, images, cfg["use_amp"], device)
                loss = criterion(outputs, masks)
            if not torch.isfinite(loss):
                raise ValueError("Потери обучения содержат NaN/Inf.")
            weighted = loss * len(images)
            stop_check(stop)
            if status: status.stage(f'{title}, batch {index+1}/{len(loader)}: backward', announce=index==0)
            if use_fp16:
                scaler.scale(weighted).backward()
            else:
                weighted.backward()
            pending += len(images)
            samples += len(images)
            total += float(loss.detach()) * len(images)
        if (index + 1) % cfg["accum_steps"] == 0:
            step()
        if status:
            status.batch('train', epoch, cfg['epochs'], index+1, len(loader))
            if index==0 or index+1==len(loader) or monotonic()-last_log>=10:
                status.log(f'[TRAIN] epoch={epoch}/{cfg["epochs"]}; batch={index+1}/{len(loader)}; '
                           f'loss={total/samples if samples else float("nan"):.6f}; read={io_seconds:.2f}s; step={monotonic()-start:.2f}s')
                last_log = monotonic()
    step()
    if not samples or not steps:
        raise ValueError("Нет корректного шага оптимизации: проверьте маски/AMP.")
    return total / samples


class EvaluationSample:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg["seed"])
        self.scores = None
        self.labels = np.empty(0, np.int64)
        self.priorities = np.empty(0)
        self.examples = []

    def add(self, outputs, masks, images):
        channels = outputs.shape[1]
        scores = (
            (outputs.sigmoid() if channels == 1 else outputs.softmax(1))
            .permute(0, 2, 3, 1)
            .detach()
            .cpu()
            .numpy()
            .reshape(-1, channels)
        )
        labels = masks.detach().cpu().numpy().reshape(-1)
        valid = (
            labels != self.cfg["ignore_index"]
            if self.cfg["ignore_index"] is not None
            else np.ones(labels.shape, bool)
        )
        scores, labels = scores[valid], labels[valid]
        # Bound the total probability array even with hundreds of classes.
        limit = max(1, min(self.cfg["pr_pixels"], 2000000 // channels))
        keys = self.rng.random(len(labels))
        if len(labels) > limit:
            chosen = np.argpartition(keys, limit - 1)[:limit]
            scores, labels, keys = scores[chosen], labels[chosen], keys[chosen]
        self.scores = (
            scores if self.scores is None else np.concatenate((self.scores, scores))
        )
        self.labels = np.concatenate((self.labels, labels))
        self.priorities = np.concatenate((self.priorities, keys))
        if len(self.labels) > limit:
            chosen = np.argpartition(self.priorities, limit - 1)[:limit]
            self.scores, self.labels, self.priorities = (
                self.scores[chosen],
                self.labels[chosen],
                self.priorities[chosen],
            )
        predicted = (
            prediction_labels(outputs, self.cfg["num_classes"], self.cfg["threshold"])
            .cpu()
            .numpy()
        )
        for image, target, prediction in zip(
            images.cpu(), masks.cpu().numpy(), predicted
        ):
            if len(self.examples) >= 8:
                break
            if self.cfg["normalize"]:
                image = (
                    image * torch.tensor([0.229, 0.224, 0.225])[:, None, None]
                    + torch.tensor([0.485, 0.456, 0.406])[:, None, None]
                )
            self.examples.append(
                (image.permute(1, 2, 0).numpy().clip(0, 1), target, prediction)
            )


@torch.inference_mode()
def evaluate(model, loader, criterion, device, cfg, stop, *, retain_samples=False, status=None, phase='val'):
    model.eval()
    total, samples = 0.0, 0
    matrix = torch.zeros(
        max(2, cfg["num_classes"]), max(2, cfg["num_classes"]), dtype=torch.long
    )
    retained = EvaluationSample(cfg) if retain_samples else None
    epoch = cfg.get('_epoch', 1)
    title = f'Эпоха {epoch}/{cfg["epochs"]}, {phase}'
    for index, (images, masks), _ in timed_batches(loader, stop, status, title):
        stop_check(stop)
        if status: status.stage(f'{title}, batch {index+1}/{len(loader)}: forward/метрики', announce=index==0)
        images, masks = images.to(device), masks.to(device)
        if cfg["ignore_index"] is not None and not (masks != cfg["ignore_index"]).any():
            continue
        outputs = (
            predict_batch_multiscale(
                model, images, device, cfg["infer_scales"], cfg["use_amp"]
            )
            if cfg["multi_scale_infer"]
            else _forward_safe(model, images, cfg["use_amp"], device)
        )
        loss = criterion(outputs, masks)
        if not torch.isfinite(loss):
            raise ValueError("Валидация содержит NaN/Inf.")
        total += float(loss) * len(images)
        samples += len(images)
        matrix += confusion_matrix(
            outputs,
            masks,
            cfg["num_classes"],
            threshold=cfg["threshold"],
            ignore_index=cfg["ignore_index"],
        ).cpu()
        if retained is not None:
            retained.add(outputs, masks, images)
        if status:
            if phase=='val': status.batch('val', epoch, cfg['epochs'], index+1, len(loader))
            if index==0 or index+1==len(loader): status.log(f'[EVAL] {phase}: batch={index+1}/{len(loader)}')
    if not samples or not matrix.sum():
        raise ValueError("Нет размеченных пикселей для оценки.")
    return (
        total / samples,
        metrics_from_confusion(matrix, cfg["num_classes"]),
        matrix,
        retained,
    )


def _validate_epoch(model, ema, loader, criterion, device, cfg, stop, status, log):
    """Only validation can select between averaged and current parameters."""
    candidate = ema.ema if ema else model
    if not loader:
        return candidate, None, None, None
    loss, metrics, matrix, _ = evaluate(
        candidate, loader, criterion, device, cfg, stop, status=status
    )
    if (ema and cfg["num_classes"] <= 2 and matrix[1].sum() > 0
            and metrics["Recall"] < 0.01):
        log('[EMA] Recall на val ниже 1%. Проверка текущих весов без усреднения.')
        live_loss, live_metrics, live_matrix, _ = evaluate(
            model, loader, criterion, device, cfg, stop, status=status, phase='val-live'
        )
        log(f'[EMA] IoU на val: EMA={metrics["IoU"]:.6f}, модель={live_metrics["IoU"]:.6f}')
        if (live_metrics["IoU"], -live_loss) > (metrics["IoU"], -loss):
            return model, live_loss, live_metrics, live_matrix
    return candidate, loss, metrics, matrix


def run_training(params, kind, *, stop=None, log=print, status=None):
    if status is None:
        stop = stop or StopRequest()
        with TrainingStatus(log, stop=stop) as reporter:
            return run_training(params, kind, stop=stop, log=log, status=reporter)
    cfg = semantic_config(params, kind)
    stop = stop or StopRequest()
    stop_check(stop)
    status.stage('Проверка параметров и метаданных модели')
    model_meta = read_semantic_checkpoint(cfg['model_path'], require_metadata=False)[1] if cfg['model_path'] else {}
    for key in (
        "architecture",
        "encoder",
        "backbone",
        "decoder_channels",
        "decoder_segmentation_channels",
        "dropout",
        "input_size",
        "num_classes",
        "output_stride",
        "atrous_rates",
        "normalize",
        "resize_mode",
    ):
        if key in model_meta:
            cfg[key] = model_meta[key]
    cfg = semantic_config(cfg, kind)
    source = cfg["unet_yaml"] or cfg["deeplab_yaml"] or cfg["dataset_path"]
    if not source:
        raise ValueError("Не указан источник датасета.")
    status.stage('Чтение источника датасета: ' + str(source))
    data = load_training_sources(source, cfg["num_classes"])
    stop_check(stop)
    if (
        cfg["model_path"]
        and model_meta.get("num_classes", data["num_classes"]) != data["num_classes"]
    ):
        raise ValueError("Число классов модели не соответствует датасету.")
    cfg["num_classes"] = data["num_classes"]
    device = resolve_device(cfg["device"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    status.stage(f'Проверка train: {len(data["splits"]["train"])} пар снимков/масок')
    train = ImageMaskDataset(
        data["splits"]["train"],
        cfg["input_size"],
        cfg["num_classes"],
        cfg["ignore_index"],
        cfg["augmentations"],
        normalize=cfg["normalize"],
        resize_mode=cfg["resize_mode"],
        check=lambda:stop_check(stop),
    )
    status.stage('Проверка масок и размеров val/test')
    datasets = {
        key: ImageMaskDataset(
            pairs,
            cfg["input_size"],
            cfg["num_classes"],
            cfg["ignore_index"],
            normalize=cfg["normalize"],
            resize_mode=cfg["resize_mode"],
            is_train=False,
            check=lambda:stop_check(stop),
        )
        if pairs
        else None
        for key, pairs in data["splits"].items()
        if key != "train"
    }
    if isinstance(cfg["class_weights"], str) and cfg["class_weights"] == "auto":
        status.stage('Расчёт весов классов по маскам train')
        cfg["class_weights"] = automatic_class_weights(
            train, cfg["num_classes"], cfg["ignore_index"], check=lambda:stop_check(stop)
        )
    stop_check(stop)
    status.stage('Создание функции потерь')
    criterion = get_loss_function(
        cfg["loss"],
        cfg["num_classes"],
        cfg["ignore_index"],
        cfg["class_weights"],
        cfg["loss_weights"],
        device,
    )
    encoder = cfg["backbone"] if kind == "deeplab" else cfg["encoder"]
    status.stage(f'Создание {cfg["architecture"]}, encoder={encoder}; pretrained={cfg["pretrained"]} (при необходимости загрузка весов)')
    model = build_model(cfg)
    stop_check(stop)
    status.stage(f'Размещение модели на {device}')
    model = model.to(device)
    batch = cfg["batch_size"]
    if cfg["auto_batch"] or batch == -1:
        precision = "AMP" if cfg["use_amp"] and device.type == "cuda" else "FP32"
        status.stage(f"Подбор batch ({precision})")
        batch = probe_batch_size(
            model, criterion, train, device, log=log, check=lambda:stop_check(stop),
            use_amp=cfg["use_amp"], use_ema=cfg["use_ema"],
        )
    status.stage('Подготовка DataLoader')
    cfg["batch_size"] = batch
    stop_check(stop)
    from utils_new.training.optimization import seed_worker

    generator = torch.Generator().manual_seed(cfg["seed"])
    loader_args = dict(
        batch_size=batch,
        num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )
    loader = DataLoader(train, shuffle=True, generator=generator, **loader_args)
    eval_loaders = {
        key: DataLoader(ds, shuffle=False, **loader_args) if ds else None
        for key, ds in datasets.items()
    }
    root = Path(cfg["project_path"] or ("runs/" + kind))
    if cfg["name"]:
        root = root / cfg["name"]
    base = root
    serial = 2
    while root.exists() and any(root.iterdir()):
        root = base.with_name(base.name + f"_{serial}")
        serial += 1
    root = root.resolve()
    weights = root / "weights"
    weights.mkdir(parents=True)
    from utils_new.import_export.dataset_sources import persist_source
    persistent_source = persist_source(source, root / 'dataset_source')
    for key in ('dataset_path', 'unet_yaml', 'deeplab_yaml'):
        if cfg.get(key) == str(source):
            cfg[key] = persistent_source
    write_json_atomic(root / "args.json", cfg)
    write_json_atomic(root / "split.json", data)
    log(f"RESULT_DIR:{root}")
    log(
        f"[DATA] train={len(train)}, val={len(datasets['val']) if datasets['val'] else 0}, test={len(datasets['test']) if datasets['test'] else 0}; batch={batch}, device={device}"
    )
    amp_enabled = cfg['use_amp'] and device.type=='cuda'
    amp_dtype = 'bfloat16' if amp_enabled and torch.cuda.is_bf16_supported() else 'float16' if amp_enabled else 'float32'
    log(f'[RUNTIME] Torch={torch.__version__}; CUDA build={torch.version.cuda}; device={device}; compute={amp_dtype}')
    log(f'[AMP] enabled={amp_enabled}; '
        f'Тренировка начинается ниже. Веса best/last записываются после эпохи и валидации; '
        f'при безопасной остановке после шага — interrupted_epoch_*.pth.')
    if batch == 1 or len(train) % batch == 1:
        log(
            "[BN] Для одиночного снимка используются сохранённые running-статистики BatchNorm."
        )
    frozen = cfg["two_phase_training"] and cfg["freeze_epochs"] > 0
    set_encoder_phase(
        model,
        frozen=frozen,
        last_n=cfg["unfreeze_last_n_stages"]
        if cfg["two_phase_training"] and not frozen
        else None,
    )
    cfg["_frozen"] = frozen

    def optimization(phase_epochs):
        # Freezing removes encoder gradients. The newly initialized head still
        # needs the requested learning rate.
        lr = cfg["lr"]
        opt = (
            layerwise_optimizer(
                model,
                cfg["optimizer"],
                lr,
                cfg["momentum"],
                cfg["weight_decay"],
                cfg["layerwise_decay"],
            )
            if cfg["use_layerwise_lr"]
            else get_optimizer(
                model, cfg["optimizer"], lr, cfg["momentum"], cfg["weight_decay"]
            )
        )
        scheduler = (
            PolyLRSchedulerIter(
                opt,
                math.ceil(len(loader) / cfg["accum_steps"]) * phase_epochs,
                cfg["poly_power"],
            )
            if cfg["scheduler"].lower() == "poly"
            else get_scheduler(opt, cfg["scheduler"], phase_epochs)
        )
        return opt, scheduler

    status.stage('Создание оптимизатора, scheduler и AMP/EMA')
    optimizer, scheduler = optimization(
        cfg["freeze_epochs"] if frozen else cfg["epochs"]
    )
    ema = ModelEMA(model, cfg["ema_decay"], device) if cfg["use_ema"] else None
    if ema:
        log(f'[EMA] Плавный старт до decay={ema.decay}, статистика BatchNorm копируется из модели.')
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=cfg["use_amp"]
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported(),
    )
    history = []
    best_loss = float("inf")
    best_iou_key = (-math.inf, -math.inf)
    phase_loss, phase_iou = math.inf, -math.inf
    stale = 0
    epoch = 0
    cfg['_optimizer_steps'] = 0
    metadata = dict(
        {key: value for key, value in cfg.items() if not key.startswith("_")},
        dataset_path=data["root"],
        device_used=str(device),
        output_activation="sigmoid" if cfg["num_classes"] == 1 else "softmax",
        preprocessing_version="semantic-opencv-v1",
        class_names=data.get('class_names', []),
        annotation_class_offset=data.get('mask_class_offset', 1),
        image_resize_interpolation="linear",
        output_kind="logits",
    )
    try:
        for epoch in range(1, cfg["epochs"] + 1):
            stop_check(stop)
            cfg['_epoch'] = epoch
            log(f'[EPOCH START] {epoch}/{cfg["epochs"]}; train batches={len(loader)}; val batches={len(eval_loaders["val"]) if eval_loaders["val"] else 0}')
            if frozen and epoch == cfg["freeze_epochs"] + 1:
                frozen = False
                cfg["_frozen"] = False
                set_encoder_phase(
                    model, frozen=False, last_n=cfg["unfreeze_last_n_stages"]
                )
                optimizer, scheduler = optimization(
                    cfg["epochs"] - cfg["freeze_epochs"]
                )
                phase_loss, phase_iou, stale = math.inf, -math.inf, 0
                log(
                    "[PHASE] Backbone разморожен; оптимизатор и scheduler второй фазы созданы."
                )
            lrs = [group["lr"] for group in optimizer.param_groups]
            log(f'[OPT] encoder_frozen={frozen}, lr={min(lrs):.3g}…{max(lrs):.3g}')
            train_loss = optimize_epoch(
                model,
                loader,
                criterion,
                optimizer,
                device,
                cfg,
                stop,
                ema=ema,
                poly=scheduler if isinstance(scheduler, PolyLRSchedulerIter) else None,
                scaler=scaler,
                status=status,
            )
            eval_model, val_loss, metrics, val_matrix = _validate_epoch(
                model, ema, eval_loaders["val"], criterion, device, cfg, stop, status, log
            )
            weights_source = "model" if eval_model is model else "ema"
            selection_loss = val_loss if val_loss is not None else train_loss
            iou = metrics["IoU"] if metrics else -math.inf
            if selection_loss < phase_loss or iou > phase_iou:
                stale = 0
                phase_loss = min(phase_loss, selection_loss)
                phase_iou = max(phase_iou, iou)
            else:
                stale += 1
            row = dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                iou=metrics["IoU"] if metrics else None,
                dice=metrics["Dice"] if metrics else None,
                f1=metrics["F1"] if metrics else None,
                precision=metrics["Precision"] if metrics else None,
                recall=metrics["Recall"] if metrics else None,
                accuracy=metrics["Accuracy"] if metrics else None,
                encoder_frozen=frozen,
                lr_min=min(lrs),
                lr_max=max(lrs),
                weights_source=weights_source,
            )
            if val_matrix is not None and cfg["num_classes"] <= 2:
                pixels = int(val_matrix.sum())
                actual, predicted = int(val_matrix[1].sum()), int(val_matrix[:, 1].sum())
                row.update(val_fg_fraction=actual / pixels, val_pred_fraction=predicted / pixels)
                if actual and metrics["Recall"] < 0.01:
                    log(f'[VAL][WARNING] Найдено менее 1% пикселей объектов при пороге {cfg["threshold"]}. '
                        f'Доля объектов в эталоне {actual / pixels:.4%}, в прогнозе {predicted / pixels:.4%}. '
                        'Проверьте маски, параметры обучения и порог на val.')
            history.append(row)
            status.stage(f'Сохранение весов и метрик эпохи {epoch}')
            checkpoint_meta = dict(
                metadata,
                epoch=epoch,
                epochs_completed=epoch,
                status="completed_epoch",
                epoch_complete=True,
                optimizer_steps=cfg['_optimizer_steps'],
                validation_metrics=metrics,
                best_val_loss=val_loss,
                best_iou=metrics["IoU"] if metrics else None,
                weights_source=weights_source,
                encoder_frozen=frozen,
                date=datetime.now().isoformat(),
            )
            if selection_loss < best_loss:
                best_loss = selection_loss
                save_weights(
                    weights / "best_loss.pth",
                    eval_model,
                    dict(
                        checkpoint_meta,
                        selection_metric="val_loss"
                        if val_loss is not None
                        else "train_loss",
                    ),
                )
            if metrics and (iou, -selection_loss) > best_iou_key:
                best_iou_key = (iou, -selection_loss)
                save_weights(
                    weights / "best_iou.pth",
                    eval_model,
                    dict(checkpoint_meta, selection_metric="IoU"),
                )
            save_weights(weights / "last.pth", eval_model, checkpoint_meta)
            save_training_history(root, history)
            if scheduler is not None and not isinstance(scheduler, PolyLRSchedulerIter):
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(selection_loss)
                else:
                    scheduler.step()
            log(
                f"PROGRESS:{min(100, int(epoch / cfg['epochs'] * 100))}:{epoch}:{cfg['epochs']}"
            )
            log(f"[EPOCH] {row}")
            if stale >= cfg["patience"] and not (frozen and cfg["unfreeze_epochs"]):
                log(f'[STOP] Нет улучшения loss или IoU за {stale} эпох текущей фазы.')
                break
        stop_check(stop)
        selected = weights / (
            "best_iou.pth" if (weights / "best_iou.pth").exists() else "best_loss.pth"
        )
        model.load_state_dict(read_weights(selected), strict=True)
        model.eval()
        selected_meta = read_model_meta(selected)
        retained = None
        matrix = None
        final_metrics = None
        if eval_loaders["val"]:
            _, final_metrics, matrix, retained = evaluate(
                model,
                eval_loaders["val"],
                criterion,
                device,
                cfg,
                stop,
                retain_samples=cfg["plots"],
                status=status, phase='val-final',
            )
        log("METRICS: " + __import__("json").dumps(final_metrics))
        if eval_loaders["test"]:
            _, test_metrics, _, _ = evaluate(
                model, eval_loaders["test"], criterion, device, cfg, stop, status=status, phase='test'
            )
            write_json_atomic(
                root / "test_metrics.json", dict(
                    test_metrics, checkpoint=str(selected), epoch=selected_meta["epoch"],
                    weights_source=selected_meta["weights_source"],
                )
            )
            selected_meta["test_metrics"] = test_metrics
            save_model_meta(selected_meta, selected)
            log("TEST_METRICS: " + __import__("json").dumps(test_metrics))
        if cfg["plots"]:
            status.stage('Построение итоговых отчётов')
            try:
                sample = (
                    (retained.scores, retained.labels) if retained is not None else None
                )
                train_samples = []
                # Use a deterministic dataset view; rendering must not consume training augmentations.
                visual = ImageMaskDataset(
                    train.pairs[:4],
                    cfg["input_size"],
                    cfg["num_classes"],
                    cfg["ignore_index"],
                    normalize=cfg["normalize"],
                    resize_mode=cfg["resize_mode"],
                    is_train=False,
                )
                display = EvaluationSample(cfg)
                with torch.inference_mode():
                    for image, mask in visual:
                        output = _forward_safe(
                            model, image[None].to(device), False, device
                        )
                        display.add(
                            output, mask[None].to(device), image[None].to(device)
                        )
                train_samples = display.examples
                save_training_reports(
                    root,
                    history,
                    matrix.numpy() if matrix is not None else None,
                    sample,
                    retained.examples if retained else (),
                    train_samples,
                )
            except Exception as error:
                log(f"[REPORT][WARNING] Веса сохранены; отчёт не построен: {error}")
        log("[MODEL] Для экспорта весов используйте вкладку «Экспорт модели».")
        log("SUCCESS")
        return 0
    except CancelledError:
        interrupted = dict(
            metadata,
            epoch=epoch,
            epochs_completed=len(history),
            status="stopped",
            encoder_frozen=frozen,
            weights_source="ema" if ema else "model",
            epoch_complete=False,
            optimizer_steps=cfg['_optimizer_steps'],
            validation_metrics=None,
            best_val_loss=None,
            best_iou=None,
        )
        status.stage('Безопасная остановка: сохранение текущих весов')
        if cfg['_optimizer_steps']:
            target = weights / f"interrupted_epoch_{epoch}.pth"
            save_weights(target, ema.ema if ema else model, interrupted)
            log(f'CHECKPOINT:{target}')
        else:
            log('CANCELLED: ни один шаг оптимизатора не завершён; обученных весов ещё нет.')
        write_json_atomic(root / 'status.json', interrupted)
        save_training_history(root, history)
        log(f'CANCELLED: завершённых эпох={len(history)}; шагов оптимизатора={cfg["_optimizer_steps"]}.')
        return CANCELLED
