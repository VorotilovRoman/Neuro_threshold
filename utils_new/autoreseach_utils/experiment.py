"""Independent comparison of threshold/gradient recipes with frozen TEST selection."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from random import Random

import pandas as pd

from utils_new.autoreseach_utils.evaluation import evaluate_dataset, recipe_identity
from utils_new.import_export.dataset_sources import original_source
from utils_new.import_export.ground_truth import (
    digest_file, discover_split_reference, path_parts, read_reference_item, read_reference_split,
)
from utils_new.images.processing import fit_image_size
from utils_new.images.session import HARD_MAX_SIDE
from utils_new.import_export.json_objects import read_json_object, write_json_atomic
from utils_new.import_export.research_reports import describe_preset, preset_from_row


@dataclass
class SplitEvaluation:
    stages: dict
    selection: dict
    directory: str
    diagnostics: tuple
    prior_test_reports: tuple


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _check(cancel_check):
    if cancel_check():
        raise InterruptedError("Эксперимент остановлен. Уже записанные результаты доступны для продолжения.")


def _partition_reports(reports, splits, cancel_check):
    by_path, by_hash = {}, defaultdict(list)
    for split, items in splits.items():
        for sample in items:
            by_path[path_parts(os.path.normcase(sample["image_path"]))] = split, sample
            by_hash[sample["source_sha256"]].append((split, sample))
    records = {split: {} for split in ("train", "val")}
    recipes, diagnostics, prior_test = {}, defaultdict(int), {}
    for entry in reports.itertuples(index=False):
        _check(cancel_check)
        row = entry._asdict()
        fingerprint = row.get("source_sha256")
        fingerprint = fingerprint if isinstance(fingerprint, str) else ""
        exact = by_path.get(path_parts(os.path.normcase(row["image_path"])))
        if exact:
            if fingerprint and fingerprint != exact[1]["source_sha256"]:
                if exact[0] == "test":
                    diagnostics["test"] += 1
                    _remember_test_report(prior_test, row, "Содержимое снимка изменилось")
                    continue
                raise ValueError(f"Снимок изменился после создания отчёта: {row['image_path']}")
            match = exact
        else:
            matches = by_hash.get(fingerprint, ())
            match = matches[0] if len(matches) == 1 else None
        if match is None:
            diagnostics["unmatched"] += 1
            continue
        split, sample = match
        if split == "test":
            diagnostics["test"] += 1
            _remember_test_report(prior_test, row, "Импортированный отчёт")
            continue
        processing = json.loads(row.get("processing_json", "{}"))
        if (type(processing.get("resize_enabled")) is not bool
                or processing.get("max_side") != 1024 or processing.get("pipeline_version") != 1):
            diagnostics["unsupported"] += 1
            continue
        preset = preset_from_row(row)
        if preset.get("preprocessing", processing) != processing:
            raise ValueError("Пресет и условия обработки из отчёта расходятся.")
        preset = dict(preset, preprocessing=processing)
        key = recipe_identity(preset, processing)
        if split == "train":
            recipes[key] = preset
        if not fingerprint or row["status"] != "ok":
            diagnostics["recompute"] += 1
            continue
        identity = key, sample["key"]
        if json.loads(row["source_size"]) != sample["source_size"]:
            raise ValueError(f"Размер снимка отчёта отличается от эталона: {sample['image_path']}")
        capped = fit_image_size(*sample["source_size"], HARD_MAX_SIDE, rounding="floor")
        limit = processing["max_side"] if processing["resize_enabled"] else None
        expected_size = fit_image_size(*capped, limit, rounding="floor")
        if tuple(json.loads(row["working_size"])) != expected_size:
            raise ValueError(f"Рабочий размер отчёта не соответствует условиям resize: {sample['image_path']}")
        record = dict(annotations_json=row["annotations_json"], working_size=row["working_size"],
                      status="ok", error="", report_path=row.get("report_path", ""))
        old = records[split].setdefault(identity, record)
        if any(old[field] != record[field] for field in ("annotations_json", "working_size")):
            raise ValueError(f"Конфликт отчётов для одного рецепта и снимка: {sample['image_path']}")
    return recipes, records, diagnostics, tuple(prior_test.values())


def _remember_test_report(index, row, status):
    key = row.get("report_path", ""), row["image_path"], status
    entry = index.setdefault(key, dict(report_path=key[0], image_path=key[1], status=status, rows=0))
    entry["rows"] += 1


def inspect_split_experiment(reports, source, *, format_hint="auto", groups=(),
                             cancel_check=lambda: False, progress=lambda *_: None):
    """Technical audit of the manual reference, with no predictions or ranking."""
    splits, format_hint = discover_split_reference(source, format_hint=format_hint,
                                                   require_labels=False, cancel_check=cancel_check, progress=progress)
    _validate_groups(splits, groups)
    counts, issues = {}, []
    for name, items in splits.items():
        progress(0, 0, f"{name.upper()} · проверка ручных TXT")
        stats = counts[name] = dict(images=len(items), objects=0, backgrounds=0, missing=0, invalid=0)
        for item in items:
            _check(cancel_check)
            if not item["label_path"]:
                stats["missing"] += 1
                issues.append(f"{name.upper()} · нет TXT: {item['image_path']}")
                continue
            try:
                sample = read_reference_item(item, format_hint, cancel_check=cancel_check)
                stats["objects"] += len(sample.annotations)
                stats["backgrounds"] += int(not sample.annotations)
            except (OSError, ValueError) as error:
                stats["invalid"] += 1
                issues.append(f"{name.upper()} · {error}")
    coverage = {}
    if reports is not None and not reports.empty:
        recipes, saved, diagnostics, _ = _partition_reports(reports, splits, cancel_check)
        coverage = {name: dict(rows=len(entries), images=len({image for _, image in entries}),
                               recipes=len({key for key, _ in entries})) for name, entries in saved.items()}
        coverage["test"] = dict(rows=diagnostics["test"])
    return counts, coverage, issues


def _validate_groups(splits, groups):
    if not groups:
        return 0
    from utils_new.dataset.preparation import plan_source_splits
    from utils_new.dataset_audit.report import source_key

    pins = {source_key(sample["image_path"]): split
            for split, items in splits.items() for sample in items}
    families = [[source_key(path) for path in group] for group in groups]
    paths = set(pins) | {member for group in families for member in group}
    try:
        plan_source_splits([dict(source=path) for path in sorted(paths)], (.34, .33, .33),
                           groups=families, pinned=pins)
    except ValueError as error:
        raise ValueError(f"Группа связанных снимков пересекает выборки: {error}") from error
    return sum(any(path in pins for path in group) for group in families)


class ExperimentJournal:
    def __init__(self, directory, request):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        request_path = self.directory / "request.json"
        if request_path.exists():
            if read_json_object(request_path) != request:
                raise ValueError("Для продолжения выберите прежние отчёты, YAML и параметры. Для изменённого запроса нужна пустая папка.")
        elif any(path.name != ".experiment.lock" for path in self.directory.iterdir()):
            raise ValueError("Выберите пустую папку или папку незавершённого эксперимента.")
        else:
            write_json_atomic(request_path, request)
        self.path = self.directory / "computed.jsonl"
        self.computed = {}
        if self.path.exists():
            with self.path.open("r+b") as stream:
                offset = 0
                for line in stream:
                    if not line.endswith(b"\n"):
                        stream.truncate(offset)
                        break
                    split, key, image, row = json.loads(line)
                    self.computed[split, key, image] = row
                    offset += len(line)

    def remember(self, split, recipe, sample, row):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(_json([split, recipe, sample, row]) + "\n")
        self.computed[split, recipe, sample] = row

    def freeze(self, selection):
        path = self.directory / "selection.json"
        if path.exists() and read_json_object(path) != selection:
            raise ValueError("Выбор VAL изменился относительно зафиксированного. Начните новый эксперимент.")
        if not path.exists():
            write_json_atomic(path, selection)


@contextmanager
def _experiment_lock(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".experiment.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Папка эксперимента уже используется или недоступна для записи.") from error
        yield


def _evaluate_saved_recipe(state, frame, preparation=None):
    from utils_new.autoreseach_utils.search import RawMaskCache, evaluate, load_one_image_item
    from utils_new.images.processing import preprocess_image
    import cv2

    processing = state["preprocessing"]
    fingerprint = _json(processing)
    if preparation is None or preparation[0] != fingerprint:
        record = load_one_image_item(frame["image_path"], resize_enabled=processing["resize_enabled"],
                                     max_side=processing["max_side"], load_annotations_flag=False)
        if record is None:
            raise ValueError("Снимок не прочитан.")
        if list(record["source_size"]) != frame["source_size"]:
            raise ValueError("Размер снимка изменился после проверки.")
        image = preprocess_image(record["image"], processing.get("image_preprocessing"))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if processing.get("image_preprocessing") else record["gray"]
        preparation = fingerprint, image, gray, RawMaskCache(gray)
    _, image, gray, masks = preparation
    _, annotations = evaluate(gray, image, state, raw_mask=masks.get(state))
    return dict(status="ok", error="", annotations_json=_json(annotations),
                working_size=_json(list(reversed(gray.shape[:2]))), report_path=""), preparation


def _stage(split, items, recipes, supplied, journal, source, format_hint, threshold, class_aware, class_map,
           cancel_check, progress, evaluate_recipe):
    truth = read_reference_split(source, items, format_hint, cancel_check=cancel_check)
    if not any(sample.annotations for sample in truth.samples):
        raise ValueError(f"{split.upper()}: в эталоне нет размеченных объектов.")
    total = len(items) * len(recipes)
    rows = []
    order = {key: index for index, key in enumerate(recipes)}
    recipes = sorted(recipes.items(), key=lambda pair: (_json(pair[1]["preprocessing"]), pair[0]))
    descriptions = {key: describe_preset(state) for key, state in recipes}
    for sample in items:
        _check(cancel_check)
        if digest_file(sample["image_path"], cancel_check=cancel_check) != sample["source_sha256"]:
            raise ValueError(f"Снимок изменился после проверки: {sample['image_path']}")
        preparation = None
        for key, state in recipes:
            _check(cancel_check)
            case = supplied.get((key, sample["key"]))
            origin = "report"
            if case is None:
                origin = "computed"
                case = journal.computed.get((split, key, sample["key"]))
                if case is None:
                    try:
                        case, preparation = evaluate_recipe(state, sample, preparation)
                        _check(cancel_check)
                    except InterruptedError:
                        raise
                    except Exception as error:
                        case = dict(status="error", error=str(error), annotations_json=None,
                                    working_size=_json(sample["source_size"]), report_path="")
                    journal.remember(split, key, sample["key"], case)
            rows.append(dict(descriptions[key], **case, image_path=sample["image_path"],
                             source_size=_json(sample["source_size"]), source_sha256=sample["source_sha256"],
                             processing_json=_json(state["preprocessing"]), prediction_origin=origin))
            progress(len(rows), 2*total, f"{split.upper()} · {sample['key']}")
    result = evaluate_dataset(pd.DataFrame(rows), truth, threshold=threshold, class_aware=class_aware,
                              class_map=class_map, retain_geometry=split != "train", cancel_check=cancel_check,
                              progress=lambda done, _, name: progress(total+done, 2*total, f"{split.upper()} · {name}"))
    result.rankings.loc[result.rankings.tp + result.rankings.fp == 0, "precision"] = float("nan")
    result.rankings.loc[result.rankings.tp + result.rankings.fn == 0, "recall"] = float("nan")
    if split == "test":
        # Return the declared VAL order. TEST measures fixed recipes without ranking them.
        result.rankings = result.rankings.sort_values("recipe_key", key=lambda keys: keys.map(order))
        result.rankings["val_order"] = result.rankings.recipe_key.map(order) + 1
        result.rankings.loc[:, "rank"] = pd.NA
        result.rankings.loc[:, "method_rank"] = pd.NA
        result.rankings.loc[:, "recommendable"] = False
        result.methods = result.rankings.copy()
    else:
        result.methods = result.rankings[result.rankings.recommendable].drop_duplicates(["kind", "method"]).copy()
    return result


def run_split_experiment(reports, source, directory, *, format_hint="auto", threshold=.5,
                         class_aware=False, finalists=5, budget=0, seed=42, groups=(),
                         geometry="all", class_map=None,
                         cancel_check=lambda: False, progress=lambda *_: None,
                         evaluate_recipe=_evaluate_saved_recipe):
    if reports is None or reports.empty:
        raise ValueError("Добавьте отчёты автоподбора для TRAIN.")
    if not 0 < threshold <= 1 or not 1 <= finalists <= 100 or budget < 0:
        raise ValueError("Проверьте IoU, число финалистов и бюджет поиска.")
    class_map = class_map or {}
    if any(type(value) is not int or value < 0 for pair in class_map.items() for value in pair):
        raise ValueError("ID классов в таблице соответствия должны быть целыми числами от 0.")
    progress(0, 0, "Проверка YAML, источников и копий между выборками")
    splits, format_hint = discover_split_reference(source, format_hint=format_hint, cancel_check=cancel_check, progress=progress)
    matched_groups = _validate_groups(splits, groups)
    recipes, rows, diagnostics, prior_test = _partition_reports(reports, splits, cancel_check)
    recipes = {key: state for key, state in recipes.items()
               if geometry == "all" or state["annotation_mode"] == geometry}
    if not recipes:
        raise ValueError("На TRAIN нет воспроизводимых рецептов выбранной геометрии. Проверьте фильтр и загрузите новые отчёты автоподбора.")
    per_method = defaultdict(list)
    for key, state in recipes.items():
        per_method[state["kind"], state["method"]].append(key)
    rng = Random(seed)
    candidates = {}
    for method in sorted(per_method):
        keys = sorted(per_method[method])
        selected = rng.sample(keys, min(budget, len(keys))) if budget else keys
        candidates.update({key: recipes[key] for key in sorted(selected)})
    message = (
        f"Выбрано рецептов TRAIN: {len(candidates)} из {len(recipes)}.",
        f"Отдельно исключены записи TEST из импортированных отчётов: {diagnostics['test']}. TEST рассчитывается после фиксации.",
        f"Вне эталона или неоднозначная привязка: {diagnostics['unmatched']}. Старые условия обработки: {diagnostics['unsupported']}.",
        f"Записи TRAIN/VAL без проверенного успешного прогноза: {diagnostics['recompute']}. Они рассчитываются заново при необходимости.",
    )
    if groups:
        message += (f"Группы аудита, связанные по пути с YAML: {matched_groups} из {len(groups)}.",)
    cache_hash = hashlib.sha256()
    for split, data in rows.items():
        for identity, record in sorted(data.items()):
            if identity[0] in candidates:
                cache_hash.update(_json([split, identity, record]).encode())
    request = dict(schema="neuro-report-holdout-v1", algorithm_version=1, source=original_source(source),
                   splits=splits, format_hint=format_hint, threshold=threshold, class_aware=class_aware,
                   class_map={str(key): value for key, value in class_map.items()} if class_aware else {},
                   finalists=finalists, budget=budget, seed=seed, geometry=geometry, groups=[list(group) for group in groups],
                   candidate_keys=sorted(candidates), reports_sha256=cache_hash.hexdigest())
    _check(cancel_check)
    with _experiment_lock(directory):
        return _run_stages(splits, candidates, rows, directory, request, message,
                           prior_test, cancel_check, progress, evaluate_recipe)


def _run_stages(splits, candidates, rows, directory, request, message,
                prior_test, cancel_check, progress, evaluate_recipe):
    journal = ExperimentJournal(directory, request)
    stages = {}
    threshold = request["threshold"]
    class_aware = request["class_aware"]
    class_map = {int(key): value for key, value in request["class_map"].items()}
    selection = dict(schema="neuro-report-selection-v1", overall=None, winners=[],
                     iou=threshold, class_aware=class_aware, geometry=request["geometry"], metric="object_micro_f1",
                     class_map=request["class_map"],
                     tie_break=["macro_f1", "mean_f1", "avg_iou_tp", "recipe_key"],
                     split_sha256={name: hashlib.sha256(_json(items).encode()).hexdigest() for name, items in splits.items()})

    def measure(split, states):
        _check(cancel_check)
        stages[split] = _stage(split, splits[split], states, rows.get(split, {}), journal,
                               request["source"], request["format_hint"],
                               threshold, class_aware, class_map, cancel_check, progress, evaluate_recipe)
        return stages[split]

    train = measure("train", candidates)
    eligible = train.rankings[train.rankings.recommendable]
    finalists_keys = eligible.groupby(["kind", "method"], sort=False).head(request["finalists"]).recipe_key
    if len(finalists_keys):
        val = measure("val", {key: candidates[key] for key in finalists_keys})
        for _, row in val.methods.iterrows():
            key = row["recipe_key"]
            selection["winners"].append(dict(recipe_key=key, preset=candidates[key], val_f1=float(row["score"])))
        if selection["winners"]:
            selection["overall"] = selection["winners"][0]["recipe_key"]
            _check(cancel_check)
            journal.freeze(selection)
            measure("test", {row["recipe_key"]:row["preset"] for row in selection["winners"]})
    from utils_new.import_export.evaluation_export import write_split_evaluation

    _check(cancel_check)
    progress(0, 0, "Сохранение результатов эксперимента")
    result = SplitEvaluation(stages, selection, str(journal.directory), message, prior_test)
    write_split_evaluation(result, journal.directory / "results")
    return result
