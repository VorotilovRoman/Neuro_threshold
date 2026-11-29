"""Numerical search, bounded image memory and atomic streamed JSONL reports."""

import json
import os
import tempfile
from pathlib import Path

import cv2

from utils_new.images.morphology import apply_morphology
from utils_new.images.session import load_segmentation_image as load_one_image_item
from utils_new.segmentation.postprocessing import extract_objects
from utils_new.segmentation.threshold import apply_threshold_method, apply_threshold_preset
from utils_new.autoreseach_utils.search_space import combination_count, iter_presets, search_kind, method_params
from utils_new.segmentation.gradient_processing import gradient_binary, finalize_gradient_mask
from utils_new.import_export.ground_truth import digest_file


def evaluate(gray, image, preset, *, raw_mask=None):
    if raw_mask is None and preset["kind"] == "threshold":
        mask,objects,_=apply_threshold_preset(image,gray,preset)
        return mask,objects
    if raw_mask is not None:
        mask = raw_mask
    elif preset["kind"] == "threshold":
        mask, _ = apply_threshold_method(gray, preset["method"], preset["params"])
        mask = cv2.bitwise_not(mask)
    else:
        _, mask = gradient_binary(
            gray, preset["method"], method_params(preset), preset["threshold"]
        )
    morphology = preset["morphology"]
    mask = apply_morphology(mask, morphology["operations"], shape=morphology["shape"])
    if preset["kind"] == "gradient":
        mask = finalize_gradient_mask(
            mask, preset["min_area_percent"], preset["fill_contours"]
        )
    if preset["invert"]:
        mask = cv2.bitwise_not(mask)
    objects = extract_objects(
        image, mask, preset["annotation_mode"], preset["use_hull"]
    )[1]
    return mask, objects


class RawMaskCache:
    """One base array per current method/parameters, not a mask per combination."""

    def __init__(self, gray):
        self.gray = gray
        self.key = None
        self.base = None

    def get(self, preset):
        params = method_params(preset)
        key = (preset["kind"], preset["method"], tuple(sorted(params.items())))
        if key != self.key:
            if preset["kind"] == "threshold":
                binary, _ = apply_threshold_method(self.gray, preset["method"], params)
                base = cv2.bitwise_not(binary)
            else:
                base, _ = gradient_binary(
                    self.gray, preset["method"], params, preset["threshold"]
                )
            self.key, self.base = key, base
        if preset["kind"] == "gradient":
            return cv2.threshold(
                self.base, preset["threshold"], 255, cv2.THRESH_BINARY
            )[1]
        return self.base


def run_search(
    paths,
    settings,
    cancel,
    progress=lambda *args: None,
    *,
    resize_enabled=True,
    max_side=1024,
    image_preprocessing=None,
):
    from utils_new.images.processing import preprocess_image, validate_image_preprocessing
    image_preprocessing = validate_image_preprocessing(image_preprocessing)
    kind = search_kind(settings)
    suffix = "_full_report.txt" if kind == "threshold" else "_gradient_report.txt"
    count = combination_count(settings)
    if not count:
        raise ValueError("Нет включённых методов.")
    targets = [str(Path(p).with_name(Path(p).stem + suffix).resolve()) for p in paths]
    if len(set(map(os.path.normcase, targets))) != len(targets):
        raise ValueError(
            "У изображений совпадают пути отчётов. Используйте разные имена снимков."
        )
    completed = 0
    outputs = []
    errors = []
    failed = 0
    for path in paths:
        if cancel.is_set():
            break
        destination = Path(path).with_name(Path(path).stem + suffix)
        partial = destination.with_name(destination.stem + ".partial.txt")
        temporary = None
        try:
            record = load_one_image_item(
                path,
                resize_enabled=resize_enabled,
                max_side=max_side,
                load_annotations_flag=False,
            )
            if record is None:
                raise ValueError("Не удалось прочитать изображение.")
            image = preprocess_image(record["image"], image_preprocessing)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image_preprocessing else record["gray"]
            h, w = gray.shape
            raw_cache = RawMaskCache(gray)
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=destination.parent,
                delete=False,
                suffix=".tmp",
            ) as stream:
                temporary = Path(stream.name)

                def write(value):
                    stream.write(
                        json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
                    )

                write(
                    {
                        "record": "header",
                        "schema_version": 1,
                        "kind": kind + "_search",
                        "image_path": str(Path(path).resolve()),
                        "source_sha256": digest_file(path),
                        "processing": {
                            "resize_enabled": bool(resize_enabled),
                            "max_side": max_side,
                            "pipeline_version": 1,
                            **({"image_preprocessing": image_preprocessing} if image_preprocessing else {}),
                        },
                        "source_size": record["source_size"],
                        "working_size": [w, h],
                        "planned": count,
                    }
                )
                processed = 0
                for preset in iter_presets(settings):
                    if cancel.is_set():
                        break
                    try:
                        _, annotations = evaluate(
                            gray, image, preset, raw_mask=raw_cache.get(preset)
                        )
                        write(
                            {
                                "record": "result",
                                "preset": preset,
                                "annotations": annotations,
                                "status": "ok",
                            }
                        )
                    except Exception as exc:
                        failed += 1
                        write(
                            {
                                "record": "result",
                                "preset": preset,
                                "status": "error",
                                "error": str(exc),
                            }
                        )
                    processed += 1
                    completed += 1
                    progress(completed, count * len(paths), Path(path).name)
                canceled = cancel.is_set()
                write(
                    {
                        "record": "footer",
                        "complete": not canceled,
                        "processed": processed,
                    }
                )
            target = partial if canceled else destination
            os.replace(temporary, target)
            temporary = None
            outputs.append(str(target))
        except Exception as exc:
            errors.append(f"{path}: {exc}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {
        "reports": outputs,
        "errors": errors,
        "canceled": cancel.is_set(),
        "processed": completed,
        "failed": failed,
    }
