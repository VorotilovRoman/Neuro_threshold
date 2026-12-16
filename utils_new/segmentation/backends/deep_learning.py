"""Lazy model adapters for semantic segmentation and YOLO inference."""
# deep_learning_ops.py
import json
import os
import sys
import time

import cv2
import numpy as np

from utils_new.segmentation.model_output import decode_output
from utils_new.configuration.training import PAD_RESIZE_MODES, VALID_TRAIN_RESIZE_MODES, VALID_INFERENCE_RESIZE_MODES


# ------------------ Логирование с немедленным выводом ------------------
def _log(msg):
    print(msg)
    sys.stdout.flush()

from importlib.util import find_spec

TORCH_AVAILABLE = find_spec('torch') is not None
ONNX_AVAILABLE = find_spec('onnxruntime') is not None


# Допустимые режимы ресайза
# Inference preserves the full frame; centered pads may be black or white.


class BaseSegmentor:
    """Базовый класс для всех сегментаторов."""
    def __init__(self, model_path=None, device='cpu'):
        self.model = None
        self.model_path = model_path
        self.device = device
        self.metadata = {}

    def load(self, **kwargs):
        raise NotImplementedError

    def predict(self, image, **kwargs):
        raise NotImplementedError

    def predict_result(self, image, **kwargs):
        from utils_new.segmentation.result import ModelPrediction

        return ModelPrediction.semantic(self.predict(image, **kwargs), self.metadata)


class TorchSegmentor(BaseSegmentor):
    """Базовый класс для PyTorch моделей."""
    def __init__(self, model_path=None, device='cpu'):
        super().__init__(model_path, device)
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed")

    def _get_device(self):
        # Поддержка режима "auto"
        import torch
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        elif self.device == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        elif self.device == 'mps' and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')

    # ------------------------------------------------------------
    # Разрешение режима ресайза для ИНФЕРЕНСА
    # ------------------------------------------------------------
    def _resolve_resize_mode(self):
        """
        Возвращает эффективный режим ресайза для ИНФЕРЕНСА.
        Возвращает hard или padding с чёрным/белым заполнением.

        Логика:
          • metadata['resize_mode'] == 'hard'            → 'hard';
          • keep_aspect_pad / keep_aspect_pad_white сохраняют свой цвет полей;
          • metadata['resize_mode'] == 'random_crop'     → берём
            metadata['inference_resize_mode'] (задаётся пользователем в UI);
            если не задано — безопасный дефолт 'keep_aspect_pad'
            (не теряет информацию о кадре);
          • backward compat: старое поле metadata['keep_aspect_ratio'] (bool).
        """
        mode = self.metadata.get('resize_mode')

        if mode in VALID_INFERENCE_RESIZE_MODES:
            return mode
        if mode == 'random_crop':
            inference_mode = self.metadata.get('inference_resize_mode')
            if inference_mode in VALID_INFERENCE_RESIZE_MODES:
                return inference_mode
            # Safe default — не теряем кадр
            return 'keep_aspect_pad'

        # Backward compat со старым bool-полем
        if self.metadata.get('keep_aspect_ratio', False):
            return 'keep_aspect_pad'
        return 'hard'

    # ------------------------------------------------------------
    # Общий препроцессинг
    # ------------------------------------------------------------
    def _preprocess(self, image, input_size):
        """
        Ресайз + опциональный padding + опциональная нормализация.

        Режим инференса берётся из self._resolve_resize_mode() —
        hard или padding (чёрные/белые поля). Никаких кропов —
        информация о кадре не теряется.

        Возвращает:
            tensor, (orig_h, orig_w), (new_h, new_w), pad_info
            pad_info = (pad_left, pad_top, new_h, new_w) — для обратного вырезания
                       рабочей области из маски.
        """
        import torchvision.transforms as T
        _log(f"[Preprocess] Входное изображение: shape={image.shape}, dtype={image.dtype}")

        # --- Каналы в RGB ---
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        h, w = image.shape[:2]
        normalize = bool(self.metadata.get('normalize', False))
        resize_mode = self._resolve_resize_mode()

        if isinstance(input_size, int):
            tgt_h, tgt_w = input_size, input_size
        else:
            tgt_h, tgt_w = input_size

        from utils_new.images.processing import resize_segmentation_pair
        image, _, pad_info = resize_segmentation_pair(image,None,(tgt_h,tgt_w),resize_mode)

        # --- Тензор + нормализация ---
        ops = [T.ToTensor()]
        if normalize:
            ops.append(T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ))
        tensor = T.Compose(ops)(image).unsqueeze(0)
        _log(f"[Preprocess] Тензор shape={tensor.shape}, device={self._get_device()}, "
             f"normalize={normalize}, resize_mode={resize_mode}")
        return tensor, (h, w), (tgt_h, tgt_w), pad_info

    # ------------------------------------------------------------
    # Обратное преобразование маски к исходному размеру
    # ------------------------------------------------------------
    def _postprocess_mask(self, mask_np, orig_size, pad_info, resize_mode):
        """
        Приводит маску (H', W') к исходному (orig_h, orig_w).

        Для padding с чёрными/белыми полями:
            вырезаем padding-область, затем ресайзим NEAREST.
        Для 'hard':
            просто ресайзим NEAREST.
        """
        if resize_mode in PAD_RESIZE_MODES:
            pl, pt, nh, nw = pad_info
            # Обрезаем padding (если рабочая область меньше целевого квадрата)
            mask_np = mask_np[pt:pt + nh, pl:pl + nw]

        mask_np = cv2.resize(
            mask_np, (orig_size[1], orig_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        return mask_np


class UNetSegmentor(TorchSegmentor):
    """
    Сегментатор U-Net с использованием библиотеки segmentation_models_pytorch.
    Новые checkpoints содержат метаданные; raw state_dict требует *_meta.json.

    Поддерживает:
        num_classes = 1  → бинарная через sigmoid + threshold
        num_classes = 2  → «фон + один объект»: softmax[:, 1] + threshold
        num_classes > 2  → multiclass через softmax + argmax

    Препроцессинг:
        normalize           — ImageNet-нормализация (bool)
        resize_mode         — 'hard' / 'keep_aspect_pad' / 'keep_aspect_pad_white' / 'random_crop'
                              (random_crop на инференсе заменяется на
                               inference_resize_mode, см. _resolve_resize_mode)
        inference_resize_mode — hard или padding (чёрный/белый), используется только
                                если обучение шло с random_crop.
    """
    def load(self, weights_path=None, encoder=None, input_size=None):
        """
        Загружает модель U-Net.

        Параметры:
            weights_path (str): путь к файлу весов (.pth)
            encoder (str): игнорируется, если есть метафайл
            input_size (int): игнорируется, если есть метафайл

        Исключения:
            FileNotFoundError: если файл весов или метафайл не найден
            ValueError: если метафайл имеет неверный формат
        """
        import json

        import segmentation_models_pytorch as smp
        import torch

        if not weights_path or not os.path.exists(weights_path):
            raise FileNotFoundError(f"Файл модели U-Net не найден: {weights_path}")

        from utils_new.import_export.training import read_semantic_checkpoint

        state_dict, meta = read_semantic_checkpoint(weights_path)
        # --- Архитектурные параметры ---
        encoder_name = meta.get('encoder')
        input_size_val = meta.get('input_size')
        num_classes = meta.get('num_classes', 1)
        decoder_channels = meta.get('decoder_channels', (256, 128, 64, 32, 16))
        architecture = meta.get('architecture', 'unet').lower()
        if architecture not in ('unet', 'unet++', 'unetplusplus'):
            raise ValueError(f'Неизвестная архитектура U-Net: {architecture}')

        if not encoder_name or not input_size_val:
            raise ValueError(
                "Метафайл должен содержать поля 'encoder' и 'input_size'.\n"
                f"Текущее содержимое: {meta}"
            )


        # --- Модель (ВЫБОР АРХИТЕКТУРЫ) ---
        if architecture in ('unet++', 'unetplusplus'):
            self.model = smp.UnetPlusPlus(
                encoder_name=encoder_name,
                encoder_weights=None,
                in_channels=3,
                classes=num_classes,
                decoder_channels=decoder_channels,
            )
        else:
            self.model = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=None,
                in_channels=3,
                classes=num_classes,
                decoder_channels=decoder_channels,
            )

        # --- Веса ---

        cleaned = {k: v for k, v in state_dict.items()
                   if not k.endswith('num_batches_tracked')}
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        missing = [key for key in missing if not key.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise ValueError(f"Веса U-Net не соответствуют архитектуре: missing={missing[:5]}, unexpected={unexpected[:5]}")

        self.model.to(self._get_device())
        self.model.eval()
        _log(f"[UNet] Модель загружена, устройство: {self._get_device()}")



        # --- Формируем metadata ТОЛЬКО из того, что реально есть в файле ---
        # Ключевое отличие: если параметра нет в meta — мы НЕ записываем
        # его со значением по умолчанию. Это позволяет UI различить
        # «параметр известен из обучения» vs «параметр неизвестен,
        # пользователь должен выбрать сам».
        self.metadata = {
            **meta,
            'model_type': 'U-Net++' if architecture in ('unet++', 'unetplusplus') else 'U-Net',
            'architecture': architecture,
            'encoder': encoder_name,
            'input_size': input_size_val,
            'num_classes': num_classes,
            'decoder_channels': decoder_channels,
            'weights_path': weights_path,
        }

        # --- normalize: добавляем только если был в файле ---
        if 'normalize' in meta:
            self.metadata['normalize'] = bool(meta['normalize'])

        # --- resize_mode: добавляем только если был в файле ---
        # Обратная совместимость: старый bool-ключ keep_aspect_ratio
        if 'resize_mode' in meta and meta['resize_mode'] in VALID_TRAIN_RESIZE_MODES:
            self.metadata['resize_mode'] = meta['resize_mode']
            self.metadata['keep_aspect_ratio'] = meta['resize_mode'] in PAD_RESIZE_MODES
        elif 'keep_aspect_ratio' in meta:
            # Старое поле: конвертируем в новый формат
            self.metadata['resize_mode'] = ('keep_aspect_pad'
                                            if meta['keep_aspect_ratio'] else 'hard')
            self.metadata['keep_aspect_ratio'] = bool(meta['keep_aspect_ratio'])

        # --- inference_resize_mode: добавляем только если был в файле
        # (или если train resize_mode == random_crop и мы хотим явный
        # safe-default, чтобы пользователю не пришлось выбирать заново
        # при перезагрузке). ---
        if 'inference_resize_mode' in meta and \
                meta['inference_resize_mode'] in VALID_INFERENCE_RESIZE_MODES:
            self.metadata['inference_resize_mode'] = meta['inference_resize_mode']
        elif self.metadata.get('resize_mode') == 'random_crop':
            # Для random_crop даём безопасный дефолт — keep_aspect_pad
            self.metadata['inference_resize_mode'] = 'keep_aspect_pad'

        _log(f"[UNet] Метаданные загружены: encoder={encoder_name}, "
             f"input_size={input_size_val}, num_classes={num_classes}")
        _log(f"[UNet]   присутствуют в meta: "
             f"normalize={'yes' if 'normalize' in self.metadata else 'NO'}, "
             f"resize_mode={'yes' if 'resize_mode' in self.metadata else 'NO'}, "
             f"inference_resize_mode="
             f"{'yes' if 'inference_resize_mode' in self.metadata else 'NO'}")




    def predict(self, image, threshold=0.5):
        """
        Инференс U-Net.

        Логика по num_classes:
            1 → sigmoid + threshold
            2 → softmax[:, 1] + threshold (фон + объект)
           >2 → softmax + argmax (истинный multiclass)

        Параметр threshold игнорируется для num_classes > 2.
        """
        import torch
        start_time = time.time()

        input_size = self.metadata.get('input_size', 512)
        num_classes = self.metadata.get('num_classes', 1)
        train_resize_mode = self.metadata.get('resize_mode', '?')
        resize_mode = self._resolve_resize_mode()

        _log(f"[{getattr(self, 'log_name', 'UNet')} predict] Начало: shape={image.shape}, "
             f"num_classes={num_classes}, threshold={threshold}, "
             f"train_resize_mode={train_resize_mode}, "
             f"inference_resize_mode={resize_mode}")

        tensor, orig_size, _, pad_info = self._preprocess(image, input_size)
        device = self._get_device()
        tensor = tensor.to(device)

        h_in, w_in = tensor.shape[-2:]
        stride = int(getattr(getattr(self.model, "encoder", None), "output_stride", 32))
        nh, nw = ((h_in + stride - 1) // stride) * stride, ((w_in + stride - 1) // stride) * stride
        tensor = torch.nn.functional.pad(tensor, (0, nw - w_in, 0, nh - h_in))
        with torch.no_grad():
            logits = self.model(tensor)   # [1, C, H, W]
            if logits.ndim != 4 or logits.shape[1] != num_classes:
                raise ValueError("Выход семантической модели не соответствует num_classes из метаданных.")
            if tuple(logits.shape[-2:]) != (nh, nw):
                logits = torch.nn.functional.interpolate(logits, size=(nh, nw), mode='bilinear', align_corners=False)
            mask_np = decode_output(logits[..., :h_in, :w_in].cpu().numpy(), threshold=threshold,
                                    target_shape=(h_in, w_in))

        _log(f"[{getattr(self, 'log_name', 'UNet')} predict] Предсказание shape={mask_np.shape}, "
             f"min={mask_np.min()}, max={mask_np.max()}")

        # Обратный ресайз к исходному размеру (без center crop)
        mask_np = self._postprocess_mask(mask_np, orig_size, pad_info, resize_mode)

        elapsed = time.time() - start_time
        _log(f"[{getattr(self, 'log_name', 'UNet')} predict] Готово за {elapsed:.3f} сек. "
             f"Выходная маска shape={mask_np.shape}")
        return mask_np



class SegFormerSegmentor(UNetSegmentor):
    """SMP MiT + SegFormer MLP head; shared semantic preprocessing/decoding."""
    log_name = "SegFormer"

    def load(self, weights_path=None, model_path=None):
        from utils_new.configuration.training import semantic_config
        from utils_new.import_export.training import read_semantic_checkpoint
        from utils_new.segmentation.training_contracts import build_semantic_model
        from utils_new.training.optimization import resolve_device

        path = weights_path or model_path or self.model_path
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Файл SegFormer не найден: {path}")
        state, meta = read_semantic_checkpoint(path)
        required = ('architecture', 'encoder', 'decoder_segmentation_channels',
                    'num_classes', 'input_size', 'normalize', 'resize_mode')
        if any(key not in meta for key in required):
            raise ValueError('SegFormer: нужны метаданные архитектуры, MiT, декодера и предобработки. Используйте checkpoint проекта или raw state_dict с *_meta.json от обучения.')
        # Training source paths and optimizer state are provenance, not inputs
        # to inference. A moved/deleted dataset must not prevent loading weights.
        architecture = {key: meta[key] for key in (*required, 'dropout') if key in meta}
        cfg = semantic_config(dict(architecture, model_path=str(path), pretrained=False), 'segformer')
        model = build_semantic_model(cfg)
        model.load_state_dict(state, strict=True)
        device = self._get_device()
        model.to(device)
        model.eval()
        self.device = str(device)
        self.model = model
        self.model_path = str(path)
        self.metadata = dict(meta, model_type='SegFormer', output_kind='logits')
        if meta['resize_mode'] == 'random_crop':
            self.metadata.setdefault('inference_resize_mode', 'keep_aspect_pad')
        _log(f"[SegFormer] Загружена {cfg['encoder']}, classes={cfg['num_classes']}, input_size={cfg['input_size']}, device={self.device}")

    def _get_device(self):
        # Preserve explicit device indices (cuda:1, etc.) rather than silently
        # routing an unsupported device name to CPU.
        from utils_new.training.optimization import resolve_device
        return resolve_device(self.device)


class DeepLabV3Segmentor(TorchSegmentor):
    """
    Сегментатор DeepLabV3 / DeepLabV3+ на основе segmentation_models_pytorch.
    При загрузке требует файл *_meta.json рядом с весами.

    Поддерживает:
        num_classes = 1  → sigmoid + threshold
        num_classes = 2  → softmax[:, 1] + threshold
        num_classes > 2  → argmax, целые ID классов сохраняются без масштабирования

    Препроцессинг:
        normalize             — ImageNet-нормализация (bool)
        resize_mode           — 'hard' / 'keep_aspect_pad' / 'keep_aspect_pad_white' / 'random_crop'
                                (random_crop на инференсе заменяется на
                                 inference_resize_mode, см. _resolve_resize_mode)
        inference_resize_mode — hard или padding (чёрный/белый), используется только
                                если обучение шло с random_crop.

    Архитектура:
        meta['architecture']  — 'deeplabv3plus' | 'deeplabv3'
                                (если нет — считается deeplabv3plus для обратной совместимости)
    """
    def load(self, weights_path=None, backbone=None, output_stride=None):
        """
        Загружает модель DeepLabV3/V3+.

        Параметры:
            weights_path (str): путь к файлу весов (.pth) — обязателен
            backbone (str): игнорируется, если в *_meta.json есть 'backbone'
            output_stride (int): игнорируется, если есть в *_meta.json

        Исключения:
            FileNotFoundError: если файл весов не найден
            ValueError: если отсутствует *_meta.json
        """
        import json

        import segmentation_models_pytorch as smp
        import torch

        if not weights_path or not os.path.exists(weights_path):
            raise FileNotFoundError(f"Файл модели DeepLab не найден: {weights_path}")

        from utils_new.import_export.training import read_semantic_checkpoint

        state_dict, meta = read_semantic_checkpoint(weights_path)
        # ---------- Архитектурные параметры ----------
        architecture = str(meta.get('architecture', 'deeplabv3plus')).lower()
        if architecture in ('deeplabv3plus', 'deeplabv3+'):
            architecture = 'deeplabv3plus'
        elif architecture == 'deeplabv3':
            architecture = 'deeplabv3'
        else:
            raise ValueError(f"Неизвестная архитектура DeepLab: {architecture}")

        # Backbone: приоритет — meta, затем аргумент, затем дефолт
        backbone_name = meta.get('backbone') or backbone or 'resnet50'

        # Output stride: приоритет — meta, затем аргумент, затем дефолт
        output_stride_val = meta.get('output_stride', output_stride if output_stride else 16)
        try:
            output_stride_val = int(output_stride_val)
        except (TypeError, ValueError):
            output_stride_val = 16

        num_classes = int(meta.get('num_classes', 21))
        input_size_val = meta.get('input_size', 513)
        output_activation = str(meta.get('output_activation', 'argmax')).lower()
        if output_activation not in ('argmax', 'softmax', 'sigmoid'):
            output_activation = 'argmax'

        # ---------- Atrous rates ----------
        # Приоритет: meta → авто по OS
        atrous_rates_meta = meta.get('atrous_rates')
        if atrous_rates_meta:
            try:
                atrous_rates = tuple(int(r) for r in atrous_rates_meta)
            except (TypeError, ValueError):
                atrous_rates = None
        else:
            atrous_rates = None

        if atrous_rates is None:
            atrous_rates = {
                32: (3, 6, 9),
                16: (6, 12, 18),
                8:  (12, 24, 36),
            }.get(output_stride_val, (6, 12, 18))

        # ---------- Создание модели ----------
        _log(f"[DeepLab] Создаю {architecture}: backbone={backbone_name}, "
             f"OS={output_stride_val}, atrous_rates={atrous_rates}, "
             f"classes={num_classes}")

        if architecture == 'deeplabv3plus':
            self.model = smp.DeepLabV3Plus(
                encoder_name=backbone_name,
                encoder_weights=None,       # веса загрузим из файла
                in_channels=3,
                classes=num_classes,
                encoder_output_stride=output_stride_val,
                decoder_atrous_rates=atrous_rates,
                decoder_use_batchnorm=True,
            )
        else:  # deeplabv3
            self.model = smp.DeepLabV3(
                encoder_name=backbone_name,
                encoder_weights=None,
                in_channels=3,
                classes=num_classes,
                encoder_output_stride=output_stride_val,
                decoder_atrous_rates=atrous_rates,
            )

        # ---------- Загрузка весов ----------
        cleaned = {k: v for k, v in state_dict.items()
                   if not k.endswith('num_batches_tracked')}
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        missing = [key for key in missing if not key.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise ValueError(f"Веса DeepLab не соответствуют архитектуре: missing={missing[:5]}, unexpected={unexpected[:5]}")

        self.model.to(self._get_device())
        self.model.eval()
        _log(f"[DeepLab] Модель загружена, устройство: {self._get_device()}")

        # ---------- Формируем metadata ----------
        self.metadata = {
            **meta,
            'model_type': 'DeepLabV3+' if architecture == 'deeplabv3plus' else 'DeepLabV3',
            'architecture': architecture,
            'backbone': backbone_name,
            'output_stride': output_stride_val,
            'atrous_rates': list(atrous_rates),
            'input_size': int(input_size_val),
            'num_classes': num_classes,
            'output_activation': output_activation,
            'weights_path': weights_path,
        }

        # normalize: только если был в meta
        if 'normalize' in meta:
            self.metadata['normalize'] = bool(meta['normalize'])

        # resize_mode: с backward-compat
        if 'resize_mode' in meta and meta['resize_mode'] in VALID_TRAIN_RESIZE_MODES:
            self.metadata['resize_mode'] = meta['resize_mode']
            self.metadata['keep_aspect_ratio'] = meta['resize_mode'] in PAD_RESIZE_MODES
        elif 'keep_aspect_ratio' in meta:
            self.metadata['resize_mode'] = ('keep_aspect_pad'
                                            if meta['keep_aspect_ratio'] else 'hard')
            self.metadata['keep_aspect_ratio'] = bool(meta['keep_aspect_ratio'])

        # inference_resize_mode
        if 'inference_resize_mode' in meta and \
                meta['inference_resize_mode'] in VALID_INFERENCE_RESIZE_MODES:
            self.metadata['inference_resize_mode'] = meta['inference_resize_mode']
        elif self.metadata.get('resize_mode') == 'random_crop':
            self.metadata['inference_resize_mode'] = 'keep_aspect_pad'

        _log(f"[DeepLab] Метаданные: arch={architecture}, backbone={backbone_name}, "
             f"OS={output_stride_val}, input_size={input_size_val}, "
             f"num_classes={num_classes}, activation={output_activation}")
        _log(f"[DeepLab]   в meta: "
             f"normalize={'yes' if 'normalize' in self.metadata else 'NO'}, "
             f"resize_mode={'yes' if 'resize_mode' in self.metadata else 'NO'}, "
             f"inference_resize_mode="
             f"{'yes' if 'inference_resize_mode' in self.metadata else 'NO'}")

    def predict(self, image, threshold=0.5):
        """
        Инференс DeepLabV3/V3+.

        Логика по num_classes:
            1 → sigmoid + threshold
            2 → softmax[:, 1] + threshold
           >2 → argmax, индексы классов сохраняются

        Параметр threshold игнорируется для num_classes > 2.
        """
        import torch
        start_time = time.time()

        input_size = self.metadata.get('input_size', 513)
        num_classes = self.metadata.get('num_classes', 21)
        output_activation = "sigmoid" if num_classes == 1 else "softmax"
        train_resize_mode = self.metadata.get('resize_mode', '?')
        resize_mode = self._resolve_resize_mode()

        _log(f"[DeepLab predict] Начало: shape={image.shape}, "
             f"num_classes={num_classes}, activation={output_activation}, "
             f"threshold={threshold}, train_rm={train_resize_mode}, "
             f"infer_rm={resize_mode}")

        tensor, orig_size, _, pad_info = self._preprocess(image, input_size)
        device = self._get_device()
        tensor = tensor.to(device)

        # smp.DeepLabV3/V3+ требуют кратности output_stride.
        # Паддим до кратности из метаданных и обрезаем обратно.
        h_in, w_in = tensor.shape[-2], tensor.shape[-1]
        stride = int(self.metadata.get("output_stride", 16))
        nh = ((h_in + stride - 1) // stride) * stride
        nw = ((w_in + stride - 1) // stride) * stride
        if nh != h_in or nw != w_in:
            tensor = torch.nn.functional.pad(
                tensor, (0, nw - w_in, 0, nh - h_in), mode='constant', value=0
            )


        with torch.no_grad():
            logits = self.model(tensor)  # [1, C, H, W]
            if logits.ndim != 4 or logits.shape[1] != num_classes:
                raise ValueError("Выход DeepLab не соответствует num_classes из метаданных.")
            if tuple(logits.shape[-2:]) != (nh, nw):
                logits = torch.nn.functional.interpolate(logits, size=(nh, nw), mode='bilinear', align_corners=False)
            logits = logits[..., :h_in, :w_in]
            # Training workers use mutually exclusive CE classes for C >= 2.
            mask_np = decode_output(logits.cpu().numpy(), threshold=threshold,
                                    target_shape=(h_in, w_in))

        _log(f"[DeepLab predict] Предсказание shape={mask_np.shape}, "
             f"min={mask_np.min()}, max={mask_np.max()}")

        # Обратный ресайз к исходному размеру
        mask_np = self._postprocess_mask(mask_np, orig_size, pad_info, resize_mode)

        elapsed = time.time() - start_time
        _log(f"[DeepLab predict] Готово за {elapsed:.3f} сек. "
             f"Выходная маска shape={mask_np.shape}")
        return mask_np






# =============================================================================
# YOLO
# =============================================================================
class YOLOSegmentor(BaseSegmentor):
    """
    YOLO сегментатор (любая версия: v8, v11, v26, ...).
    Модель загружается из файла .pt.

    Тип вывода определяется автоматически по результату инференса:
        • segmentation — если у результата есть .masks: используем их как есть;
        • OBB         — если у результата есть .obb: для каждой OBB-детекции
                        берём bbox, внутри ROI применяем Otsu (THRESH_BINARY_INV),
                        результат маскируем полигоном OBB;
        • detect      — если есть .boxes: для каждого бокса внутри ROI применяем Otsu.

    Параметры инференса: conf, iou, imgsz, save, allow_box_otsu.
    Detect/OBB + Otsu доступны только при явном allow_box_otsu=True.
    """
    def load(self, model_path=None):
        try:
            from runtime_policy import configure_ultralytics
            configure_ultralytics()
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics is required for YOLO")
        _log(f"[YOLO] Загрузка модели из {model_path}")
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model not found: {model_path}")
        from utils_new.import_export.model_load import load_yolo
        self.model = load_yolo(model_path)
        model_name = os.path.basename(model_path)
        self.metadata = {
            'model_type': 'YOLO-seg',
            'model_path': model_path,
            'model_name': model_name,
            'device': self.device,
            'task': getattr(self.model, 'task', 'unknown'),
        }
        self.metadata.update(getattr(self.model, 'neuro_metadata', {}))
        _log(f"[YOLO] Модель загружена, task={self.metadata['task']}, "
             f"устройство по умолчанию: {self.device}")

    @staticmethod
    def _otsu_inside_roi(image, x1, y1, x2, y2):
        """
        Возвращает бинарную маску (uint8, 0/255) для ROI [x1:x2, y1:y2]
        методом Otsu (THRESH_BINARY_INV) — «тёмный объект на светлом фоне».
        """
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        _, roi_mask = cv2.threshold(
            roi_gray, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        return roi_mask

    def _infer(self, image, conf=0.25, iou=0.45, imgsz=640, save=False, sahi=None, sahi_cancel=lambda:False, sahi_progress=None):
        device_arg = None if self.device == 'auto' else self.device
        if sahi is not None:
            from utils_new.dataset.sahi import predict_yolo
            return predict_yolo(self.model,image,sahi=sahi,cancel=sahi_cancel,progress=sahi_progress,conf=conf,iou=iou,imgsz=imgsz,
                                save=save,device=device_arg)[0]
        return self.model.predict(image, conf=conf, iou=iou, imgsz=imgsz, save=save,
                                  verbose=False, retina_masks=True, device=device_arg)[0]

    def predict_result(self, image, conf=0.25, iou=0.45, imgsz=640, save=False, allow_box_otsu=False,
                       sahi=None, sahi_cancel=lambda:False, sahi_progress=None):
        from utils_new.annotations.adapters import from_ultralytics_result
        from utils_new.annotations.masks import annotation_binary_mask
        from utils_new.annotations.model import ImageSize
        from utils_new.segmentation.result import InferenceObject, ModelPrediction

        if self.metadata.get('task') == 'classify':
            raise ValueError('Классификатор YOLO не предсказывает маски или геометрию объектов.')
        result = (self._infer(image, conf, iou, imgsz, save, sahi, sahi_cancel, sahi_progress) if sahi is not None
                  else self._infer(image, conf, iou, imgsz, save))
        size = ImageSize(image.shape[1], image.shape[0])
        annotations = from_ultralytics_result(result, size)
        masks = getattr(result, 'masks', None)
        sparse_segment = bool(getattr(result, 'sparse_segment', False))
        if masks is not None and len(masks) and not sparse_segment:
            values = masks.data.cpu().numpy() if hasattr(masks.data, 'cpu') else np.asarray(masks.data)
            if values.shape[1:] != image.shape[:2]:
                import torch
                from ultralytics.utils.ops import scale_masks

                values = scale_masks(torch.as_tensor(values)[None], image.shape[:2])[0].numpy()
            boxes = result.boxes
            classes = boxes.cls.cpu().numpy() if hasattr(boxes.cls, 'cpu') else np.asarray(boxes.cls)
            if values.ndim != 3 or len(classes) != len(values) or not np.isfinite(values).all():
                raise ValueError('YOLO: число масок/классов не совпадает или маски содержат NaN/Inf.')
            entries = tuple(InferenceObject(int(class_id), (mask > .5).astype(np.uint8) * 255)
                            for class_id, mask in zip(classes, values))
            return ModelPrediction(image.shape[:2], entries)
        # Sparse SAHI polygons have no dense masks.data; rasterize their
        # native contours through the shared canonical adapter. As for native
        # segmentation, the optional BBox/Otsu hybrid must not alter them.
        if sparse_segment:
            allow_box_otsu = False
        entries = []
        for annotation in annotations:
            mask = annotation_binary_mask(annotation, size) * 255
            native = annotation
            if allow_box_otsu:
                ys, xs = np.nonzero(mask)
                if not len(xs):
                    continue
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                crop = self._otsu_inside_roi(image, x0, y0, x1, y1)
                if crop is None:
                    continue
                filtered = np.zeros_like(mask)
                filtered[y0:y1, x0:x1] = crop
                mask &= filtered
                native = None
            entries.append(InferenceObject(annotation.class_id, mask, native))
        return ModelPrediction(image.shape[:2], tuple(entries),
                               mask_kind='otsu_hybrid' if allow_box_otsu else 'rasterized_geometry')

    def predict(self, image, conf=0.25, iou=0.45, imgsz=640, save=False, allow_box_otsu=False):
        start_time = time.time()
        original_h, original_w = image.shape[:2]
        _log(f"[YOLO predict] Начало, изображение ({original_h}, {original_w}), "
             f"conf={conf}, iou={iou}, imgsz={imgsz}, save={save}")

        r = self._infer(image, conf, iou, imgsz, save)
        combined_mask = np.zeros((original_h, original_w), dtype=np.uint8)

        # ============== 1. SEGMENTATION ==============
        masks = getattr(r, 'masks', None)
        if masks is not None and len(masks) > 0:
            try:
                masks_np = masks.data.cpu().numpy()          # (N, H', W')
            except AttributeError:
                masks_np = np.asarray(masks.data)
            _log(f"[YOLO predict] Тип вывода: SEGMENTATION, "
                 f"{masks_np.shape[0]} масок, размер внутри модели: "
                 f"{masks_np.shape[1]}x{masks_np.shape[2]}")

            if masks_np.shape[1:] != (original_h, original_w):
                # Official inverse letterbox transform for backends returning padded masks.
                import torch
                from ultralytics.utils.ops import scale_masks
                masks_np = scale_masks(torch.as_tensor(masks_np)[None], (original_h, original_w))[0].numpy()
            combined_mask = (np.max(masks_np, axis=0) > .5).astype(np.uint8) * 255
            object_pixels = int(np.sum(combined_mask > 127))
            _log(f"[YOLO predict] Маска (segmentation): "
                 f"объектных пикселей {object_pixels} "
                 f"({100 * object_pixels / combined_mask.size:.2f}%)")
            elapsed = time.time() - start_time
            _log(f"[YOLO predict] Готово за {elapsed:.3f} сек. "
                 f"Выходная маска shape={combined_mask.shape}")
            return combined_mask

        # ============== 2. OBB ==============
        obb = getattr(r, 'obb', None)
        if obb is not None and len(obb) > 0:
            if not allow_box_otsu:
                raise ValueError("Модель OBB не предсказывает пиксельную маску. Загрузите *-seg.pt или явно включите гибрид Otsu внутри боксов.")
            try:
                corners_all = obb.xyxyxyxy.cpu().numpy()     # (N, 4, 2)
            except AttributeError:
                corners_all = np.asarray(obb.xyxyxyxy)

            n = len(corners_all)
            _log(f"[YOLO predict] Тип вывода: OBB, {n} детекций. "
                 f"Otsu внутри bbox, маскирование полигоном OBB.")

            for corners in corners_all:
                pts = corners.reshape(-1, 2).astype(np.int32)
                x1 = max(0, int(pts[:, 0].min()))
                y1 = max(0, int(pts[:, 1].min()))
                x2 = min(original_w, int(pts[:, 0].max()) + 1)
                y2 = min(original_h, int(pts[:, 1].max()) + 1)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue

                roi_mask = self._otsu_inside_roi(image, x1, y1, x2, y2)
                if roi_mask is None:
                    continue

                poly_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                shifted = pts - np.array([x1, y1])
                cv2.fillPoly(poly_mask, [shifted], 255)
                roi_mask = cv2.bitwise_and(roi_mask, poly_mask)

                combined_mask[y1:y2, x1:x2] = np.maximum(
                    combined_mask[y1:y2, x1:x2], roi_mask
                )

            object_pixels = int(np.sum(combined_mask > 127))
            _log(f"[YOLO predict] Маска (OBB): объектных пикселей "
                 f"{object_pixels} ({100 * object_pixels / combined_mask.size:.2f}%)")
            elapsed = time.time() - start_time
            _log(f"[YOLO predict] Готово за {elapsed:.3f} сек. "
                 f"Выходная маска shape={combined_mask.shape}")
            return combined_mask

        # ============== 3. DETECT (boxes) ==============
        boxes = getattr(r, 'boxes', None)
        if boxes is not None and len(boxes) > 0:
            if not allow_box_otsu:
                raise ValueError("Detection-модель не предсказывает пиксельную маску. Загрузите *-seg.pt или явно включите гибрид Otsu внутри боксов.")
            try:
                xyxy_all = boxes.xyxy.cpu().numpy()          # (N, 4)
            except AttributeError:
                xyxy_all = np.asarray(boxes.xyxy)

            n = len(xyxy_all)
            _log(f"[YOLO predict] Тип вывода: DETECT, {n} боксов. "
                 f"Otsu внутри bbox.")

            for box in xyxy_all:
                x1 = max(0, int(box[0]))
                y1 = max(0, int(box[1]))
                x2 = min(original_w, int(box[2]))
                y2 = min(original_h, int(box[3]))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue

                roi_mask = self._otsu_inside_roi(image, x1, y1, x2, y2)
                if roi_mask is None:
                    continue

                combined_mask[y1:y2, x1:x2] = np.maximum(
                    combined_mask[y1:y2, x1:x2], roi_mask
                )

            object_pixels = int(np.sum(combined_mask > 127))
            _log(f"[YOLO predict] Маска (detect): объектных пикселей "
                 f"{object_pixels} ({100 * object_pixels / combined_mask.size:.2f}%)")
            elapsed = time.time() - start_time
            _log(f"[YOLO predict] Готово за {elapsed:.3f} сек. "
                 f"Выходная маска shape={combined_mask.shape}")
            return combined_mask

        # ============== 4. Пусто ==============
        task = getattr(self.model, 'task', 'unknown')
        _log(f"[YOLO predict] Модель не вернула ни масок, ни боксов "
             f"(task={task}). Возвращаем нулевую маску.")
        return combined_mask


# =============================================================================
# ONNX
# =============================================================================
class ONNXSegmentor(BaseSegmentor):
    """One RGB float32 NCHW input, one semantic output. Metadata is mandatory.

    The sidecar <stem>_meta.json specifies preprocessing and output semantics;
    input_size may supply dynamic spatial dimensions. No output-type guessing.
    """
    def _load_metadata(self, model_path, embedded=None):
        meta_path = os.path.splitext(model_path)[0] + '_meta.json'
        if not os.path.isfile(meta_path) and not embedded:
            raise ValueError("Для ONNX / NCNN нужен файл <имя>_meta.json: input_size, normalize, resize_mode, output_kind (logits/probabilities/labels). Экспорт проекта создаёт метаданные автоматически.")
        sidecar = {}
        if os.path.isfile(meta_path):
            with open(meta_path, encoding='utf-8') as stream:
                sidecar = json.load(stream)
        if not isinstance(sidecar, dict) or embedded is not None and not isinstance(embedded, dict):
            raise ValueError('Метаданные модели должны быть JSON-объектом.')
        embedded = embedded or {}
        for key in ('normalize', 'resize_mode', 'inference_resize_mode', 'input_size', 'num_classes',
                    'output_kind', 'annotation_class_offset', 'mask_class_offset', 'foreground_class_id',
                    'class_names', 'threshold'):
            if key in embedded and key in sidecar and embedded[key] != sidecar[key]:
                raise ValueError(f'JSON не соответствует встроенным метаданным ONNX: {key}')
        self.metadata = dict(embedded, **sidecar)
        if not isinstance(self.metadata, dict):
            raise ValueError("Метаданные модели должны быть JSON-объектом.")
        required = {'input_size', 'normalize', 'resize_mode'}
        if not required <= self.metadata.keys():
            raise ValueError(f"В ONNX метаданных отсутствуют: {sorted(required - self.metadata.keys())}")
        # Project exports explicitly use the raw network head (logits).
        if 'output_kind' not in self.metadata:
            if self.metadata.get('model_type') not in ('U-Net', 'DeepLabV3', 'DeepLabV3+', 'unet', 'unet++'):
                raise ValueError("Укажите output_kind в ONNX метаданных: logits, probabilities или labels.")
            self.metadata['output_kind'] = 'logits'
        size = self.metadata['input_size']
        dimensions = (size, size) if isinstance(size, int) else size
        if (not isinstance(dimensions, (tuple, list)) or len(dimensions) != 2
                or any(type(value) is not int or value < 1 for value in dimensions)):
            raise ValueError("input_size: положительное целое число или [H, W].")
        if not isinstance(self.metadata['normalize'], bool):
            raise ValueError("normalize должен быть true или false.")
        if self.metadata['output_kind'] not in ('logits', 'probabilities', 'labels'):
            raise ValueError("output_kind: logits, probabilities или labels.")
        classes = self.metadata.get('num_classes')
        if classes is not None and (type(classes) is not int or classes < 1):
            raise ValueError('num_classes должен быть положительным целым.')
        mode = self.metadata['resize_mode']
        if mode == 'random_crop':
            mode = self.metadata.get('inference_resize_mode', 'keep_aspect_pad')
        if mode not in VALID_INFERENCE_RESIZE_MODES:
            raise ValueError('resize_mode инференса: hard, keep_aspect_pad или keep_aspect_pad_white.')

    def load(self, model_path):
        from utils_new.import_export.model_load import reject_gguf

        reject_gguf(model_path)
        if not ONNX_AVAILABLE:
            raise ImportError("onnxruntime is not installed")
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        encoded = self.session.get_modelmeta().custom_metadata_map.get('neuro_semantic')
        self._load_metadata(model_path, json.loads(encoded) if encoded else None)
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4 or inputs[0].type != 'tensor(float)':
            raise ValueError("Поддерживается один вход NCHW float32; для другой модели нужен отдельный адаптер.")
        shape = inputs[0].shape
        if isinstance(shape[0], int) and shape[0] != 1 or shape[1] != 3:
            raise ValueError("ONNX: нужен batch=1 (или динамический) и 3 канала RGB.")
        if len(self.session.get_outputs()) != 1:
            raise ValueError("Ожидается один выход семантической сегментации.")
        output_shape = self.session.get_outputs()[0].shape
        if self.metadata['output_kind'] != 'labels' and len(output_shape) == 4 and isinstance(output_shape[1], int):
            channels = output_shape[1]
            if 'num_classes' in self.metadata and self.metadata['num_classes'] != channels:
                raise ValueError('ONNX: num_classes в метаданных отличается от числа каналов выхода.')
            self.metadata['num_classes'] = channels
        self.model_path = model_path

    def _input_shape(self):
        return self.session.get_inputs()[0].shape

    def _run_tensor(self, tensor):
        return self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]

    def predict(self, image, threshold=None):
        shape = self._input_shape()
        configured = self.metadata['input_size']
        configured = (configured, configured) if isinstance(configured, int) else configured
        h_in, w_in = [dimension if isinstance(dimension, int) and dimension > 0 else configured[i]
                      for i, dimension in enumerate(shape[2:])]
        if min(h_in, w_in) < 1:
            raise ValueError("ONNX input_size должен содержать положительные H, W.")
        # Same RGB, /255, ImageNet normalization and centered padding as Torch.
        # Reuse preprocessing geometry without importing Torch or torchvision.
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else
                           cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        original = rgb.shape[:2]
        mode = self.metadata['resize_mode']
        if mode == 'random_crop':
            mode = self.metadata.get('inference_resize_mode', 'keep_aspect_pad')
        if mode not in VALID_INFERENCE_RESIZE_MODES:
            raise ValueError("ONNX resize_mode: hard, keep_aspect_pad или keep_aspect_pad_white.")
        from utils_new.images.processing import resize_segmentation_pair
        prepared, _, (left, top, nh, nw) = resize_segmentation_pair(rgb, None, (h_in,w_in), mode)
        prepared = prepared.astype(np.float32) / 255
        if self.metadata['normalize']:
            prepared = (prepared - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        tensor = np.ascontiguousarray(prepared.transpose(2, 0, 1)[None])
        output = self._run_tensor(tensor)
        if self.metadata['output_kind'] != 'labels':
            values = np.asarray(output)
            if values.ndim != 4 or values.shape[0] != 1 or min(values.shape[1:]) < 1:
                raise ValueError('Семантическая ONNX/NCNN модель должна вернуть [1,C,H,W], не detection-выход.')
            classes = self.metadata.get('num_classes')
            if classes is not None and values.shape[1] != classes:
                raise ValueError('Число каналов выхода не соответствует num_classes в метаданных.')
        threshold = self.metadata.get('threshold', .5) if threshold is None else threshold
        mask = decode_output(output, output_kind=self.metadata['output_kind'], threshold=threshold,
                             target_shape=(h_in, w_in))
        mask = mask[top:top + nh, left:left + nw]
        return cv2.resize(mask, (original[1], original[0]), interpolation=cv2.INTER_NEAREST)


class NCNNSegmentor(ONNXSegmentor):
    """Same semantic preprocessing/decoding as ONNX; fixed-size CPU NCNN."""
    def load(self, model_path):
        from utils_new.import_export.model_load import NCNNRuntime, ncnn_param

        param = ncnn_param(model_path)
        self._load_metadata(str(param))
        size = self.metadata['input_size']
        dimensions = size if isinstance(size, (tuple, list)) else (size, size)
        if any(value % 32 for value in dimensions):
            raise ValueError("NCNN: используйте экспорт с фиксированными H/W, кратными 32.")
        self.runtime = NCNNRuntime(param)
        if len(self.runtime.inputs) != 1 or len(self.runtime.outputs) != 1:
            raise ValueError("Семантический NCNN: нужен один вход и один выход.")
        self.model_path = str(param)

    def _input_shape(self):
        size = self.metadata['input_size']
        return [1, 3, *(size if isinstance(size, (tuple, list)) else (size, size))]

    def _run_tensor(self, tensor):
        return self.runtime.run(tensor)[0]


class PortableSegmentor(BaseSegmentor):
    def load(self, model_path):
        from pathlib import Path
        from utils_new.import_export.model_load import reject_gguf

        reject_gguf(model_path)
        path = Path(model_path)
        cls = NCNNSegmentor if path.is_dir() or path.suffix.lower() == '.param' else ONNXSegmentor
        self.backend = cls(device='cpu')
        self.backend.load(str(path))
        self.metadata = self.backend.metadata
        self.model_path = str(path)

    def predict(self, image, **kwargs):
        return self.backend.predict(image, **kwargs)


# =============================================================================
# Фабрика
# =============================================================================
def create_segmentor(model_type, **kwargs):
    segmentors = {
        'U-Net': UNetSegmentor,
        'DeepLabV3+': DeepLabV3Segmentor,
        'DeepLabV3': DeepLabV3Segmentor,      # <--- добавить
        'SegFormer': SegFormerSegmentor,
        'YOLOv8-seg': YOLOSegmentor,
        'YOLO-seg': YOLOSegmentor,
        'ONNX / NCNN': PortableSegmentor,
    }
    if model_type not in segmentors:
        raise ValueError(f"Unknown model type: {model_type}")
    segmentor_class = segmentors[model_type]
    if segmentor_class is None:
        raise NotImplementedError(f"Model {model_type} not yet implemented")
    return segmentor_class(**kwargs)
