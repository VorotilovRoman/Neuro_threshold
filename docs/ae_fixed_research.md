# AE: перекрёстные пресеты и OFAT после Deep

Скрипт scripts/ae_research.py использует тот же run_experiment, inference, preprocessing, ROI и object/pixel evaluation, что и Deep. Веса не переобучаются. Источник — опубликованный Deep request.json и summary.json (BGA_AE_128, коммит 6b03393). Пути берутся из request.json: выполнять на той же машине/с теми же абсолютными путями. SHA-256 и размер изображений, разметки и весов сравниваются с исходным запросом. Другие пути/байты приводят к отказу. Не требуется открывать GUI.

## Запуск PowerShell

Из корня Neuro_threshold в Windows, после git pull:

```powershell
$deep = "C:\Users\prodis\PycharmProjects\BGA_AE_128\Автоподбор L32 L128 Deep"
$out = Join-Path (Split-Path $deep -Parent) "Автоподбор L32 L128 Cross OFAT"
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest tests/test_ae_research.py tests/test_autoencoder_application.py -q
& $py scripts/ae_research.py --deep "$deep" --output "$out" --stage cross --plan
& $py scripts/ae_research.py --deep "$deep" --output "$out" --stage ablation --plan
& $py scripts/ae_research.py --deep "$deep" --output "$out" --stage cross
& $py scripts/ae_research.py --deep "$deep" --output "$out" --stage ablation
```

При необходимости запускайте отдельно `--split train` и `--split val` в той же выходной папке. Существующие каталоги split не перезаписываются. Для повторного запуска после сбоя используйте новую выходную папку или переместите незавершённый split после сохранения логов. `--plan` не читает датасет и не запускает CUDA. Если пути на другой машине отличаются, не редактируйте оригинальный frozen request; текущий скрипт не реализует relocation. По умолчанию используется устройство Deep; можно указать `--device cuda:0` или `--device cpu`. Проверьте фактическое устройство в логе.

## Cross

Оба checkpoint × оба зафиксированных победителя Deep × TRAIN/VAL (4 × 519 = 2076 оценок). Все четыре сочетания, включая три прежних контрольных, пересчитываются на одинаковых изображениях. TEST не читается/не оценивается. F1, F2, Precision, Recall, Dice, IoU, FP/снимок, ROI missed pixels и их доля от всех размеченных пикселей дефектов. FN при IoU 0.5 может означать как пропуск, так и недостаточное совпадение. F2 = 5TP/(5TP+FP+4FN).

## OFAT

Отдельно вокруг каждого пресета варьируется один фактор: ROI (Оцу/эллипс/окружность), sigma ROI, отступ, морфология ROI (0/1/2 Cross 7), sigma residual, median, min area, min mean/peak error, connectivity, семейство порога и его активное значение (absolute/percentile). Одинаковый набор рецептов для обеих моделей; каноническая дедупликация неактивных параметров. Это не полный факторный перебор; эффекты взаимодействия не установлены. Точный бюджет выдаёт --plan. Рецепты определены до оценки, валидируются и записываются в recipe_plan.json; TRAIN — исследование эффектов, VAL — выбор. Недопустимые геометрические ROI исключают весь профиль из ранжирования; неполные оценки не объявляются метрикой на полной выборке. Системные ошибки приводят к ненулевому коду завершения.

## Результаты

В каждом split: research_metrics.csv (все модель × рецепт), model_comparison.csv, summary.json, request.json, dataset_manifest.json, отчёт, SQLite и results.csv. Для Cross дополнительно cross_cases.csv (сопоставимые per-image TP/FP/FN и ROI). В корне этапа research_comparison.csv и recipe_plan.json. ROI missed fraction = sum(truth_outside_roi)/sum(defect_pixels), по валидной эталонной области (для пиксельной разметки знаменатель равен sum(pixel_tp+pixel_fn)). В OFAT дополнительно ablation_effects.csv: значения и дельты относительно соответствующего исходного пресета. Никаких карт/масок не сохраняется в исследовательском режиме; компактные числовые результаты, журнал и исходный контракт достаточны для сравнения. Полные журналы исключаются существующим .gitignore BGA_AE_128. Не публикуйте локальные исходники датасета. 

Валидность: текущий TEST уже использовался исследовательски, поэтому здесь не применяется. Для независимой финальной оценки нужен новый набор с группами плат и нормальными снимками. При отсутствии независимых масок шарика размерная стратификация в процентах и ошибка void area не определены. Cross и OFAT не изменяют модели и исходные отчёты Deep.


## Factorial — взаимодействие четырёх параметров после OFAT

Режим `--stage factorial` фиксирует исходный L128 Deep preset для обеих моделей и перебирает min_peak_error {0.03, 0.035, 0.04, 0.045}, percentile {87.5, 90, 92.5}, sigma {0.5, 1}, ROI morphology Cross 7×7 {1, 2} итерации. 48 комбинаций + исходный неизменённый L128 контроль = 49 рецептов, 98 групп на split, 39592 TRAIN + 11270 VAL = 50862 оценки. Остальные параметры, веса, разметка, IoU и SHA-256 контракт исходного Deep неизменны. TEST исключён. 

Из корня Neuro_threshold на исходной машине:

```powershell
$ErrorActionPreference = "Stop"
$bga = "C:\Users\prodis\PycharmProjects\BGA_AE_128"
$deep = (Get-ChildItem -LiteralPath $bga -Directory | Where-Object { $_.Name -like "*L32 L128 Deep" }).FullName
$out = $deep -replace "Deep$", "Cross OFAT"
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest tests/test_ae_research.py tests/test_autoencoder_application.py -q
if ($LASTEXITCODE -ne 0) { throw "Tests FAILED" }
& $py scripts/ae_research.py --deep "$deep" --output "$out" --stage factorial --plan
if ($LASTEXITCODE -ne 0) { throw "Plan FAILED" }
& $py scripts/ae_research.py --deep "$deep" --output "$out" --stage factorial --device cuda:0
if ($LASTEXITCODE -ne 0) { throw "Factorial FAILED" }
```

Новая папка factorial не затрагивает cross/ablation. Дополнительные CSV: factorial_effects.csv (48 конфигураций на модель относительно контроля), factorial_interactions.csv (37 парных контрастов на модель, усреднённых по уровням двух оставшихся факторов). Контраст = Y11 − Y10 − Y01 + Y00; при неполной допустимости страт результат пустой, число валидных страт сохранено. Это описательный анализ, не статистический тест значимости. После прогона сравнить контроль с Cross/OFAT и ранее проверенные совпадающие рецепты, отдельно TRAIN и VAL. Не выбирать по TEST. Локальная регрессия нового режима ещё не подтверждена.


## Заключительное воспроизведение для отчёта

Cross/OFAT/Factorial завершены; тесты 49/49. Дополнительный поиск прекращён. Новый скрипт `scripts/ae_report_evidence.py` читает `docs/Итог исследования/frozen_profiles.json` из BGA_AE_128. На исходной машине prodis, из корня Neuro_threshold:

```powershell
$bga = "C:\Users\prodis\PycharmProjects\BGA_AE_128"
$deep = (Get-ChildItem -LiteralPath $bga -Directory | Where-Object { $_.Name -like "*L32 L128 Deep" }).FullName
$profiles = (Get-ChildItem -LiteralPath (Join-Path $bga "docs") -Recurse -File -Filter frozen_profiles.json).FullName
$out = Join-Path $bga "experiments\report_evidence"
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest tests/test_ae_research.py tests/test_autoencoder_application.py -q
if ($LASTEXITCODE -ne 0) { throw "Tests FAILED" }
& $py scripts/ae_report_evidence.py --deep "$deep" --profiles "$profiles" --output "$out" --plan
if ($LASTEXITCODE -ne 0) { throw "Plan FAILED" }
& $py scripts/ae_report_evidence.py --deep "$deep" --profiles "$profiles" --output "$out" --device cuda:0
if ($LASTEXITCODE -ne 0) { throw "Evidence FAILED" }
```

460 фиксированных VAL оценок; сравнение агрегатов с Factorial. Новые CSV по объектам и изображениям, до 12 детерминированных панелей. Режим research_evidence разрешён исключительно VAL; обычный research остаётся компактным. TEST не читается. Новые тесты и реальный экспорт ещё требуют локального подтверждения. Публиковать только компактные файлы и выбранные панели при разрешении на публикацию исходных снимков; не добавлять внутреннюю папку experiments. Независимой оценкой этот replay не является.
