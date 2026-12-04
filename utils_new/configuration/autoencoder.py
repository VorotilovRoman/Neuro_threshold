"""Validated AE model and training configurations, independent of Torch and Qt."""

from dataclasses import asdict, dataclass, field, fields
from math import isfinite

TRAIN_PREPROCESSING_VERSIONS = ("ae-pil-v1", "bga-percentile-pil-v1")
PREPROCESSING_VERSIONS = (*TRAIN_PREPROCESSING_VERSIONS, "legacy-opencv-v1")
ARCHITECTURES = ("conv", "conv_gn", "unet", "unet_v2", "residual", "convnext_v2", 'mae', 'fcmae')
AE_PROFILES = ('bga_conv_ae_128', 'conv_bn_baseline', 'conv_bn', 'conv_gn', 'unet', 'unet_v2_edge_gan',
               'residual_ae', 'residual_vae', 'convnext_v2_ae', 'convnext_v2_vae', 'mae_vit_compact', 'fcmae_convnextv2')


def recommend_training_config(values, train_count, *, augmentation='conservative'):
    """Explicit starting recipe, based on train only; never alter the architecture.

    Dataset size cannot establish normality, invariance or available GPU memory.
    Keep those choices explicit, and preserve the model/loss/calibration contract.
    """
    _integer(train_count, 'train_count')
    if augmentation not in ('none', 'conservative', 'rotation_invariant'):
        raise ValueError('Аугментации: none, conservative или rotation_invariant.')
    cfg = TrainConfig.from_dict(values).to_dict()
    model = cfg['model']; masked = model['arch'] in ('mae', 'fcmae')
    tier = 'small' if train_count < 500 else 'medium' if train_count < 5000 else 'large'
    epochs, patience, batch = {'small': (200, 30, 8), 'medium': (120, 25, 16),
                               'large': (80, 15, 32)}[tier]
    if masked:epochs = {'small': 300, 'medium': 200, 'large': 150}[tier]
    # A conservative FP32 starting bound, not AutoBatch or a VRAM guarantee.
    budget = (4 if masked else 8 if model['arch']=='convnext_v2' else 16)*256*256
    batch = min(batch, train_count, max(1, budget//(model['img_h']*model['img_w'])))
    lr = .00015 if masked else .0003
    cfg.update(epochs=epochs, patience=patience, batch_size=batch, lr=lr,
               min_lr=.000001 if masked else .00001, weight_decay=.05 if masked else .0001,
               val_split=.2, seed=42, num_workers=0, grad_clip=5.,
               augmentation=augmentation!='none', translate=.02 if augmentation!='none' else 0.,
               degrees=15. if augmentation=='rotation_invariant' else 0.,
               hflip=augmentation=='rotation_invariant', vflip=augmentation=='rotation_invariant',
               brightness=0., contrast=0., noise_std=0.,
               beta_vae_warmup_epochs=min(20, epochs//5) if cfg['beta_vae_target'] else 0)
    if cfg['use_gan']:cfg['gan_start_epoch']=epochs//2
    cfg = TrainConfig.from_dict(cfg).to_dict()
    notes = ['Стартовая рекомендация, а не найденный оптимум; выбирайте по независимой val.',
             'AdamW + CosineAnnealing; FP32. Batch уточните по памяти устройства.',
             'Архитектура, разрешение, потери и режим калибровки сохранены.',
             'val_split применяется только при отсутствии val в YAML; test не участвует в подборе.',
             'Яркость, контраст и шум выключены: они могут изменить признаки дефектов.']
    if train_count < 20:notes.append('Очень мало train-снимков: метрики нестабильны, соберите больше независимых примеров.')
    if augmentation=='rotation_invariant':notes.append('Повороты ±15° и отражения допустимы только при инвариантности задачи; геометрия входа и цели одинакова.')
    if cfg['calibrate_thresholds']:notes.append('Калибровка требует только нормальных calibration/val; число снимков не подтверждает их нормальность.')
    if cfg['use_gan']:notes.append('GAN сохранён по выбранному профилю; на малом наборе начните сравнение с отключённым GAN.')
    if model['preprocessing_version']=='bga-percentile-pil-v1':
        notes.append('Статья BGA: 312 нормальных снимков, 128×128 и MSE. Эти параметры оптимизации рекомендованы, а не опубликованы в статье.')
    return dict(config=cfg, train_count=train_count, tier=tier, augmentation=augmentation, notes=notes)


def application_config(values=None):
    """Versioned, model-independent postprocessing recipe (not training settings)."""
    from copy import deepcopy
    defaults=dict(roi='full',polarity='auto',roi_sigma=1.,roi_components='largest',fill_holes=True,
                  roi_erode=0,roi_morphology=[],metric='mae',sigma=0.,threshold_mode='percentile',
                  percentile=99.,absolute_threshold=.1,mad_coefficient=4.,median_size=0,
                  min_area=1.,max_area=0.,units='model',min_mean_error=0.,min_peak_error=0.,
                  min_circularity=0.,max_eccentricity=0.,min_solidity=0.,max_aspect_ratio=0.,
                  min_border_distance=0.,min_contrast=0.,
                  connectivity=8,morphology=[],merge=False,image_rule='candidates',image_threshold=.1,
                  output_mode='segment',class_id=0)
    values=values or {}
    if not isinstance(values,dict) or values.keys()-defaults.keys():raise ValueError('Неизвестные параметры применения AE/VAE.')
    cfg=deepcopy(dict(defaults,**values))
    choices=dict(roi=('full','mask','yolo','otsu_input','otsu_reconstruction',
                      'otsu_input_circle','otsu_reconstruction_circle','otsu_input_ellipse','otsu_reconstruction_ellipse'),polarity=('auto','dark','bright'),
                 roi_components=('largest','all'),metric=('mae','mse','positive','negative','ssim'),threshold_mode=('percentile','absolute','calibrated','mad','hybrid'),
                 units=('model','source','percent'),image_rule=('candidates','mean','max','area'),output_mode=('detect','obb','segment'))
    for key,options in choices.items():
        if cfg[key] not in options:raise ValueError(f'{key}: {options}')
    for key in ('roi_sigma','sigma','absolute_threshold','min_area','max_area','image_threshold','mad_coefficient','min_mean_error','min_peak_error','min_border_distance','min_contrast','max_aspect_ratio'):_number(cfg[key],key)
    if type(cfg['median_size']) is not int or cfg['median_size'] not in (0,3,5):
        raise ValueError('Медианный фильтр: 0, 3 или 5 px.')
    for key in ('min_circularity','max_eccentricity','min_solidity'):
        _number(cfg[key],key,0,1)
    _number(cfg['percentile'],'percentile',0,100)
    if not 0<cfg['percentile']<100:raise ValueError('Перцентиль должен быть между 0 и 100.')
    if cfg['max_area'] and cfg['max_area']<cfg['min_area']:raise ValueError('Максимальная площадь меньше минимальной.')
    _integer(cfg['roi_erode'],'roi_erode',0);_integer(cfg['class_id'],'class_id',0)
    for key in ('fill_holes','merge'):
        if type(cfg[key]) is not bool:raise ValueError(f'{key}: требуется bool.')
    if cfg['connectivity'] not in (4,8):raise ValueError('Связность: 4 или 8.')
    for name in ('morphology','roi_morphology'):
        if not isinstance(cfg[name],list):raise ValueError('Морфология: список операций.')
        for step in cfg[name]:
            if set(step)-{'operation','kernel_px','iterations','shape'} or step.get('operation') not in ('erode','dilate','open','close'):
                raise ValueError('Некорректная операция морфологии.')
            _integer(step.get('kernel_px'),'kernel_px',0)
            _integer(step.get('iterations',1),'iterations')
            if step.get('shape','Rectangle') not in ('Rectangle','Ellipse','Cross'):raise ValueError('Неизвестная форма ядра.')
    return cfg


def _integer(value, name, low=1):
    if type(value) is not int or value < low:
        raise ValueError(f"{name}: требуется целое число ≥ {low}.")
    return value


def _number(value, name, low=0, high=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not isfinite(value)
        or value < low
        or (high is not None and value > high)
    ):
        raise ValueError(f"{name}: недопустимое значение {value!r}.")
    return value


def normalize_model_config(values, *, arch=None):
    if not isinstance(values, dict):
        raise ValueError("Config модели должен быть объектом.")
    cfg = dict(values)
    cfg["arch"] = arch or cfg.get("arch", "conv")
    if cfg["arch"] not in ARCHITECTURES or cfg.get("model_type") not in ("ae", "vae"):
        raise ValueError("Неизвестная архитектура или model_type AE/VAE.")
    if cfg['arch'] in ('residual', 'convnext_v2'):
        cfg.setdefault('blocks_per_stage', 2)
        _integer(cfg['blocks_per_stage'], 'blocks_per_stage')
    if cfg['arch'] in ('unet', 'unet_v2'):
        cfg.setdefault('skip_mode', 'full')
        if cfg['skip_mode'] not in ('full', 'none'):
            raise ValueError('skip_mode: full или none.')
    masked = cfg['arch'] in ('mae','fcmae')
    if masked:
        if cfg['model_type'] != 'ae':raise ValueError('MAE/FCMAE используют model_type=ae, без VAE KL.')
        for key,value in dict(patch_size=16 if cfg['arch']=='mae' else 32,mask_ratio=.75 if cfg['arch']=='mae' else .6,
                              mask_eval_seed=723,encoder_dim=192,encoder_depth=4,encoder_heads=6,
                              decoder_dim=128,decoder_depth=2,decoder_heads=4,blocks_per_stage=2).items():
            cfg.setdefault(key,value)
        for key in ('patch_size','encoder_dim','encoder_depth','encoder_heads','decoder_dim','decoder_depth','decoder_heads','blocks_per_stage'):
            _integer(cfg[key],key)
        _integer(cfg['mask_eval_seed'],'mask_eval_seed',0)
        _number(cfg['mask_ratio'],'mask_ratio',0,1)
        if not 0 < cfg['mask_ratio'] < 1:raise ValueError('mask_ratio должен быть между 0 и 1.')
        if cfg['arch']=='fcmae' and cfg['patch_size']!=32:raise ValueError('FCMAE: patch_size=32 (stride encoder).')
        if cfg['arch']=='mae':
            for prefix in ('encoder','decoder'):
                if cfg[prefix+'_dim']%cfg[prefix+'_heads'] or cfg[prefix+'_dim']%4:
                    raise ValueError('MAE: embedding dim кратен heads и 4 для 2D sin/cos позиций.')
    stride = cfg['patch_size'] if masked else 16 if cfg["arch"] in ("conv", "conv_gn") else 8
    for key in ("img_h", "img_w"):
        if _integer(cfg.get(key), key, stride) % stride:
            raise ValueError(f"{key} должен быть кратным {stride}.")
    if type(cfg.get("in_channels")) is not int or cfg["in_channels"] not in (1, 3):
        raise ValueError("in_channels должен быть 1 или 3.")
    defaults = dict(
        keep_aspect=True,
        pad_value=0,
        model_in_channels=cfg["in_channels"] + int(cfg.get("use_edge_channel", False)),
        out_channels=cfg["in_channels"],
        use_edge_channel=cfg.get("model_in_channels", cfg["in_channels"])
        > cfg["in_channels"],
        preprocessing_version="legacy-opencv-v1",
        vae_use_mean=False,
        norm_type="gn",
        base=32,
        bottleneck_dilations=(2, 4),
        edge_kernel="scharr",
        median_kernel=3,
        edge_lo=0.10,
        edge_hi=0.35,
        logvar_min=-10.0,
        logvar_max=10.0,
    )
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    if masked:
        if cfg['arch']=='fcmae' and (type(cfg['base']) is not int or cfg['base']<2):
            raise ValueError('FCMAE: base >= 2 для LayerNorm stem.')
        if (cfg['img_h']//stride)*(cfg['img_w']//stride)<2:
            raise ValueError('MAE/FCMAE: нужны минимум два patches, скрытые и видимые.')
        cfg['latent_channels'] = cfg['encoder_dim'] if cfg['arch']=='mae' else cfg['base']*8
    if cfg["preprocessing_version"] not in PREPROCESSING_VERSIONS:
        raise ValueError("Неизвестная версия предобработки AE.")
    if cfg['preprocessing_version'] == 'bga-percentile-pil-v1' and (
        cfg['in_channels'] != 1 or cfg['keep_aspect'] or cfg['use_edge_channel']
    ):
        raise ValueError('BGA: grayscale, прямой resize без сохранения пропорций и без edge-канала.')
    for key in ("keep_aspect", "use_edge_channel", "vae_use_mean"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} должен быть bool.")
    _integer(cfg["pad_value"], "pad_value", 0)
    if cfg["pad_value"] > 255:
        raise ValueError("pad_value должен быть 0..255.")
    _integer(cfg["base"], "base")
    latent = "latent_dim" if cfg["arch"] in ("conv", "conv_gn") else "latent_channels"
    _integer(cfg.get(latent), latent)
    _integer(cfg["model_in_channels"], "model_in_channels")
    _integer(cfg["out_channels"], "out_channels")
    edge_channels = cfg["model_in_channels"] - cfg["in_channels"]
    if edge_channels not in (0, 1) or bool(edge_channels) != cfg["use_edge_channel"]:
        raise ValueError("Число входных каналов не согласовано с use_edge_channel.")
    if (cfg["use_edge_channel"] and cfg["arch"] not in ("unet_v2", "residual", "convnext_v2")) or cfg[
        "out_channels"
    ] != cfg["in_channels"]:
        raise ValueError(
            "Edge поддерживают unet_v2/residual/convnext_v2; выход содержит только каналы снимка."
        )
    if cfg["norm_type"] not in ("gn", "bn") or cfg["edge_kernel"] not in (
        "scharr",
        "sobel",
    ):
        raise ValueError("Неизвестная нормализация или edge_kernel.")
    _integer(cfg["median_kernel"], "median_kernel")
    if cfg["median_kernel"] % 2 != 1 or cfg["median_kernel"] // 2 >= min(
        cfg["img_h"], cfg["img_w"]
    ):
        raise ValueError("median_kernel должен быть нечётным и меньше размера снимка.")
    _number(cfg["edge_lo"], "edge_lo")
    _number(cfg["edge_hi"], "edge_hi")
    if cfg["edge_lo"] >= cfg["edge_hi"]:
        raise ValueError("Нужно edge_lo < edge_hi.")
    for key in ("logvar_min", "logvar_max"):
        _number(cfg[key], key, -80, 80)
    if cfg["logvar_min"] >= cfg["logvar_max"]:
        raise ValueError("Нужно logvar_min < logvar_max.")
    if (
        not isinstance(cfg["bottleneck_dilations"], (list, tuple))
        or not cfg["bottleneck_dilations"]
    ):
        raise ValueError("Нужен непустой список bottleneck_dilations.")
    cfg["bottleneck_dilations"] = tuple(
        _integer(d, "dilation") for d in cfg["bottleneck_dilations"]
    )
    if cfg['arch']=='mae':cfg.pop('blocks_per_stage',None)
    return cfg


@dataclass
class TrainConfig:
    model: dict = field(default_factory=dict)
    epochs: int = 120
    batch_size: int = 16
    lr: float = 0.0003
    weight_decay: float = 0.00001
    min_lr: float = 0.00001
    val_split: float = 0.2
    seed: int = 42
    num_workers: int = 0
    patience: int = 25
    noise_std: float = 0.05
    augmentation: bool = True
    translate: float = 0.03
    degrees: float = 2.0
    brightness: float = 0.15
    contrast: float = 0.15
    hflip: bool = True
    vflip: bool = False
    loss_kind: str = "l1"
    l1_weight: float = 0.7
    use_ssim: bool = True
    ssim_weight: float = 0.35
    grad_loss_w: float = 2.0
    edge_weighted_l1: bool = True
    edge_l1_extra_w: float = 3.0
    beta_vae_target: float = 0.0
    beta_vae_warmup_epochs: int = 60
    kl_reduction: str = "mean"
    use_gan: bool = True
    gan_start_epoch: int = 60
    gan_weight: float = 0.05
    gan_lr: float = 0.0001
    discriminator_base: int = 32
    grad_clip: float = 5.0
    image_percentile: float = 99.0
    pixel_percentile: float = 99.5
    calibration_pixels: int = 1000000
    calibrate_thresholds: bool = True

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Конфигурация обучения должна быть объектом.")
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Неизвестные параметры обучения: {sorted(unknown)}")
        config = cls(**values)
        config.model = normalize_model_config(config.model)
        if config.model["preprocessing_version"] not in TRAIN_PREPROCESSING_VERSIONS:
            raise ValueError("Для нового обучения выберите общую предобработку Pillow или BGA 1–99%.")
        if config.model["model_type"] == "vae" and not config.model["vae_use_mean"]:
            raise ValueError(
                "Для воспроизводимой калибровки VAE нужен vae_use_mean=True."
            )
        for key in (
            "epochs",
            "batch_size",
            "patience",
            "discriminator_base",
            "calibration_pixels",
        ):
            _integer(getattr(config, key), key)
        for key in ("seed", "num_workers", "gan_start_epoch", "beta_vae_warmup_epochs"):
            _integer(getattr(config, key), key, 0)
        for key in (
            "lr",
            "weight_decay",
            "min_lr",
            "noise_std",
            "translate",
            "degrees",
            "brightness",
            "contrast",
            "l1_weight",
            "ssim_weight",
            "grad_loss_w",
            "edge_l1_extra_w",
            "beta_vae_target",
            "gan_weight",
            "gan_lr",
            "grad_clip",
        ):
            _number(getattr(config, key), key)
        if (
            config.lr <= 0
            or config.gan_lr <= 0
            or config.min_lr > config.lr
            or config.grad_clip <= 0
        ):
            raise ValueError("Недопустимая скорость обучения или grad_clip.")
        _number(config.val_split, "val_split", 0, 1)
        if not 0 < config.val_split < 1:
            raise ValueError("val_split должен быть между 0 и 1.")
        if config.translate > 1:
            raise ValueError("translate должен быть 0..1.")
        for key in ("image_percentile", "pixel_percentile"):
            _number(getattr(config, key), key, 0, 100)
        for key in (
            "augmentation",
            "hflip",
            "vflip",
            "use_ssim",
            "edge_weighted_l1",
            "use_gan",
            'calibrate_thresholds',
        ):
            if type(getattr(config, key)) is not bool:
                raise ValueError(f"{key} должен быть bool.")
        if config.loss_kind not in ("l1", "mse") or config.kl_reduction not in (
            "mean",
            "sum_per_sample",
        ):
            raise ValueError("Неизвестная функция потерь или нормировка KL.")
        if config.edge_weighted_l1 and config.loss_kind != "l1":
            raise ValueError("edge_weighted_l1 применяется только к L1.")
        if config.model['arch'] in ('mae','fcmae') and (config.loss_kind!='mse' or config.l1_weight!=1
                or config.use_ssim or config.grad_loss_w or config.edge_weighted_l1 or config.use_gan or config.beta_vae_target):
            raise ValueError('MAE/FCMAE: только masked MSE, вес=1, без SSIM/gradient/edge-loss/GAN/KL.')
        if config.use_gan and min(config.model["img_h"], config.model["img_w"]) < 32:
            raise ValueError("PatchGAN требует минимум 32×32.")
        if (
            config.l1_weight == 0
            and config.grad_loss_w == 0
            and (not config.use_ssim or config.ssim_weight == 0)
        ):
            raise ValueError("Нужна ненулевая функция реконструкции.")
        return config

    def to_dict(self):
        return asdict(self)


def training_request(values):
    """GUI/worker envelope; the same TrainConfig remains usable from the CLI."""
    from pathlib import Path

    allowed = {'config', 'source', 'project_path', 'name', 'device', 'resume', 'initial_weights', 'plots'}
    if not isinstance(values, dict) or set(values) - allowed:
        raise ValueError('Неизвестные параметры запуска AE/VAE.')
    config = TrainConfig.from_dict(values.get('config', {})).to_dict()
    source = Path(values.get('source') or '').expanduser().resolve()
    if not values.get('source') or not source.exists():
        raise ValueError('Выберите папку нормальных снимков или YAML.')
    if not source.is_dir() and source.suffix.lower() not in ('.yaml', '.yml'):
        raise ValueError('Для AE/VAE поддерживается папка или YOLO/MASKS YAML.')
    name = values.get('name') or 'ae'
    if name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError('Название запуска должно быть именем одной подпапки.')
    device = values.get('device', 'auto')
    if device not in ('auto', 'cpu', 'cuda:0'):
        raise ValueError('Выберите auto, cpu или cuda:0.')
    result = dict(config=config, source=str(source), name=name, device=device,
                  project_path=str(Path(values.get('project_path') or 'runs/autoencoder').expanduser().resolve()),
                  plots=values.get('plots', True))
    if type(result['plots']) is not bool:
        raise ValueError('plots должен быть bool.')
    for key in ('resume', 'initial_weights'):
        path = values.get(key) or ''
        if path and not Path(path).is_file():
            raise ValueError(f'{key}: файл не найден: {path}')
        result[key] = str(Path(path).resolve()) if path else ''
    if result['resume'] and result['initial_weights']:
        raise ValueError('Выберите либо продолжение last.pt, либо начальные веса нового запуска.')
    return result


def application_preset(parameters, name, *, description='', provenance=None):
    """Portable postprocessing settings. Provenance uses content IDs."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Укажите имя пресета.')
    result = dict(schema='ae-application-preset-v1', name=name.strip(),
                  description=str(description), parameters=application_config(parameters))
    if provenance is not None:
        result['provenance'] = dict(provenance)
    return result


def read_application_preset(path):
    from utils_new.import_export.json_objects import read_json_object
    data = read_json_object(path)
    if data.get('schema') != 'ae-application-preset-v1' or not isinstance(data.get('parameters'), dict):
        raise ValueError('Ожидается JSON пресета применения AE/VAE версии 1.')
    return application_preset(data['parameters'], data.get('name'), description=data.get('description', ''),
                              provenance=data.get('provenance'))
