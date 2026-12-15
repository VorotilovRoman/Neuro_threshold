# Тестирование

[README проекта](../README.md)

Все автоматические проверки хранятся здесь, в `test_*.py`. Единый запускатель —
`run_tests.py`, состав наборов — `profiles.json`. Используется стандартный
`unittest`, отдельный pytest не нужен. Команды выполняйте из корня проекта
тем же Python, которым запускается приложение.

| Команда | Назначение |
| --- | --- |
| `python tests/run_tests.py quick` | Краткая повседневная проверка: архитектура импортов, зависимости, изображения, геометрия, базовый экспорт, кнопка предпросмотра SAHI и запускатель. Без обучения и длительных UI-сценариев. |
| `python tests/run_tests.py common` | Общие проверки утилит, разметки, импорта/экспорта, методов, отчётов и основного общего UI. Без длительного обучения и огромных снимков. |
| `python tests/run_tests.py full` | Все `test_*.py`, включая UI, короткое реальное обучение/инференс/экспорт и проверку больших снимков. |

Без аргумента запускается **quick**. Агент использует quick и при необходимости
добавляет быстрые проверки изменённого участка; common/full пользователь запускает
самостоятельно. Время зависит от компьютера: quick рассчитан на секунды,
common — заметно шире, full может занимать много минут и потреблять значительную
память (в том числе тест чтения снимка на 216 Мп). Тесты обучения используют маленькие
временные датасеты, а не ваши рабочие наборы.

Краткий набор также включает небольшие проверки UI фоновой загрузки: постепенное
обновление строк, навигацию во время проверки, сохранение выделения и отклонение
результатов старого источника. Они не включают длительный анализ и обучение.
`test_dataset_session.py` считает фактические чтения: повтор без изменений,
правка одного TXT/снимка, фильтры и тепловая карта из готовых измерений,
новые пороги качества и полная перепроверка через меню.
`test_display_settings.py` проверяет сохранение и отмену общих настроек,
применение к открытым просмотрам Pose/SAM, реальные примеры галереи и малую
отрисовку без изменения разметки и глобального конфига при редактировании черновика.
`test_task_preparation.py` проверяет распределение Pose/Classification, сохранение
схемы/меток и классов, группы точных копий, отмену и общий UI подготовки без обучения.
`test_filtered_export.py` проверяет фоновый экспорт анализа с применёнными фильтрами,
обновление таблицы классов во время работы, неизменность запроса, отмену/ошибки и закрытие.
`test_split_moves.py` проверяет перенос пары между выборками, повторную загрузку
YAML/TXT/масок, коллизии, отмену/откат и обновление групп/утечек без пересчёта снимков.
`test_bga_autoencoder.py` сравнивает слои/реконструкцию с исходным BGA-скриптом,
MSE, предобработку 16-битных снимков и сохранение настроек в форме/JSON/checkpoint.
Обучение в этих проверках не запускается.
`test_autoencoder_recommendations.py` проверяет 12 профилей × размеры train ×
политики аугментаций, передачу параметров CLI/GUI, запрет рекомендаций при resume,
отмену до чтения/forward, протокол батчей и метаданные фактического batch.
Эпохи симулируются; веса не скачиваются, настоящее обучение не запускается.
`test_semantic_progress.py` проверяет heartbeat/батчи U-Net, остановку до forward,
условия сохранения прерванных весов, сообщения о пустой папке и принудительную
остановку UI. Эпохи/обновления симулируются, реальное обучение не запускается.
`test_white_padding.py` проверяет белые поля, неизменность ID масок, совпадение
предобработки обучения/PyTorch/ONNX/NCNN-адаптеров, метаданные и общие формы.

`test_autoencoder_application.py` проверяет малые AE-эксперименты без обучения:
числовой single/batch, ROI/GT, val/test, отмену/resume/reprocess, OOM, экспорт/reload
и общие компоненты вкладки. Входит в quick и common.

Результаты аудита Linux/CPU и оставшаяся приёмка: [docs/PLAN](../docs/PLAN.md#план-полного-аудита-и-тестирования-приложения).

## Полная проверка на Windows

Закройте приложение и обучение, откройте терминал в корне проекта. В PowerShell
можно явно указать Python окружения, активация не обязательна:

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full
$LASTEXITCODE
```

В активированном окружении достаточно `python tests/run_tests.py full`.
Дополнительные переменные окружения для UI задавать не требуется:
запускатель сам включает нужные проверки и использует Qt offscreen.

UI-процессы используют общий `runtime_test_support.py`: системные шрифты Windows,
масштаб 100%, стиль Fusion и отдельные настройки INI вместо пользовательского
реестра. На Windows Torch предварительно загружается перед Qt, как в приложении;
проверки строго ленивых виджетов сохраняют запрет на импорт Torch.
Проверки исходников исключают виртуальные окружения и результаты запусков.
`test_windows_compatibility.py` входит в quick и проверяет эти правила на малых
фикстурах; такой прогон на Linux не заменяет полный запуск на Windows.

Используйте изолированное окружение с установленными зависимостями приложения.
Для полного покрытия нужны и дополнительные пакеты моделей/экспорта:
`python install.py --extra all` (установщик предпочитает CUDA; на компьютере без
NVIDIA явно задайте `--torch cpu`). Сам запускатель ничего не устанавливает и
не скачивает веса. Для обычного quick достаточно основных зависимостей.
Недостающие зависимости могут приводить к пропускам или ошибкам тестов.

Три проверки настоящего дообучения SAM требуют локальных весов и совместимых
backend. Без весов они явно пропускаются. Чтобы включить их:

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full --sam1-weights "C:\models\sam_vit_b_01ec64.pth" --sam2-weights "C:\models\sam2.1_hiera_tiny.pt"
```

Можно вместо аргументов задать `NEURO_SAM1_TEST_WEIGHTS` и
`NEURO_SAM_TEST_WEIGHTS`. Для quick/common эти переменные игнорируются.
Прогон full проверяет весь существующий автоматический набор, но сам по себе
не подтверждает качество моделей на ваших данных или работу всех путей CUDA:
многие проверки намеренно используют CPU. Проверка установки NVIDIA отдельно:

```powershell
.\.venv\Scripts\python.exe dependency_health.py --load --cuda-test --extra all
```

## Состав и точечный запуск

Просмотреть состав **без импорта приложения и выполнения тестов**:

```bash
python tests/run_tests.py quick --list
python tests/run_tests.py common --list
python tests/run_tests.py full --list
```

Выбрать модуль, класс или отдельный метод (`--target` можно повторять):

```bash
python tests/run_tests.py quick --target test_obb_export.OBBGeometryContracts
python tests/run_tests.py full --target test_sahi_preview
```

`--target` заменяет состав выбранного набора, а его режим сохраняет правила
включения UI/моделей. Поэтому GUI-тест в quick может быть пропущен.
Для остановки на первой ошибке добавьте `--failfast`; для ручной остановки — Ctrl+C.

Тематические группы файлов: `test_dataset_*`, `test_obb_*`, `test_sahi_*` — данные
и геометрия; `test_*training*`, `test_autoencoder*`, `test_model_*`, `test_sam_*` —
модели; `test_*autoresearch*`, `test_report_*` — автоподбор и отчёты;
`test_*controls*`, `test_*header*`, `test_histogram*`, `test_ui_*` — интерфейс;
`test_import_*`, `test_dependency_*`, `test_utils_*` — архитектура и утилиты.
Файлы остаются в одном каталоге: существующие тесты используют общие фикстуры
через взаимные импорты. Временные входные данные создаются тестами автоматически.

### Геометрические примитивы редактора

Целевые проверки (из корня проекта, PowerShell; каждая команда в одну строку):

```powershell
python tests/run_tests.py quick --target test_annotation_primitives --target test_primitive_settings --target test_label_save_merge --target test_obb_export
python tests/run_tests.py quick --target test_sahi_dataset --target test_sahi_segments
python tests/run_tests.py common --target test_primitive_drawing_ui --target test_sahi_workflow
```

`test_annotation_primitives` проверяет семь инструментов, исходные пиксели,
обрезку, аугментации, маски, адаптивную точность TXT и безопасную запись
при некорректной соседней аннотации. `test_primitive_settings` — значения по
умолчанию, валидацию и JSON. `test_primitive_drawing_ui` — жесты мыши, отмену,
отдельные кнопки, видимость параметров, групповое добавление и Qt scale 1/1.5/2.
`test_sahi_workflow` включает сквозной GUI-тест Segment: предпросмотр,
генерация, train/val, точные контуры, TXT/COCO и манифест.
Тесты работают с временными фикстурами, без рабочих датасетов.

Исправление компоновки кнопки в `64ac1fe` подтверждено на `4155e1f`:
заключительный common `20261215T132324Z_common_b13b86`, 15/15 PASS,
0 FAIL, 0 ERROR, 0 SKIP, 37.5 с. Для воспроизведения только проверки масштаба:

```powershell
python tests/run_tests.py common --target test_primitive_drawing_ui.PrimitiveDrawingUiTests.test_primitive_buttons_accessible_at_three_qt_scales
```

Эмуляция Qt scale не заменяет ручную проверку системного DPI на Windows.
Результаты приемки и оставшиеся проверки — в [PLAN](../docs/PLAN.md#расширение-инструментов-геометрической-разметки).
Успешные предыдущие прогоны не заменяют результат нового запуска.

## Результаты

Для каждого запуска создаётся отдельная папка `tests/results/<UTC-время>_<режим>_<id>/`:

- `summary.txt` — итог и причины пропусков/ошибок;
- `summary.json` — режим, Python, версия Git, длительность, счётчики и код выхода;
- `environment.json` — пути и версии основных библиотек, Python/venv и каталог шрифтов без импорта нативных backend;
- `test_results.json` — результаты методов, подслучаи и трассировки ошибок;
- `console.log` — полный вывод;
- `request.json` — состав запуска; остальные подпапки — изолированные кеши.

Если процесс упал до записи подробных результатов, `test_results.json` может
отсутствовать: сводка получит статус `CRASHED`, а вывод сохранится в логе.
Результаты не коммитятся; удалять старые папки можно после завершения запуска.
Другую папку задаёт `--reports-dir "D:/test-results"`.

| Статус | Код выхода | Значение |
| --- | --- | --- |
| `PASS` | 0 | Выбранные проверки пройдены |
| `PASS_WITH_SKIPS` | 0 | Выполненные проверки пройдены, часть пропущена; причины нужно просмотреть |
| `FAIL`, `CRASHED` | ненулевой | Ошибка проверки, импорта или самого процесса |
| `NO_TESTS_EXECUTED` | 2 | Нет выполненных проверок либо все пропущены |
| `INTERRUPTED` | 130 | Запуск остановлен |

`--strict-skips` делает любой пропуск неуспешным (`FAIL_ON_SKIPS`, код 1).
Ошибочный аргумент также возвращает код 2. Число провалов учитывает события
подтестов: один метод с несколькими неудачными `subTest` может дать несколько
провалов. В `test_results.json` сохранён итог каждого метода.

## Добавление тестов

Добавляйте проверки в подходящий `test_*.py`; новые файлы автоматически включаются
в full. Для quick/common внесите быстрый модуль/класс/метод в `profiles.json`.
Предпочитайте временные файлы, локальные маленькие модели, фиктивные сетевые
ответы; не обращайтесь к пользовательским датасетам и не скачивайте веса.
Для дочерних процессов используйте `runtime_test_support.run_process`, для
обхода кода — `project_sources`. Windows-пути сравнивайте через `Path` или
общий канонический ключ источника; не требуйте разделителя `/` и исходного регистра.
Проверки UI должны учитывать `NEURO_RUN_GUI_TESTS`, длительные проверки настоящих
моделей — `NEURO_RUN_MODEL_TESTS`, огромных снимков — `NEURO_RUN_LARGE_IMAGE_TESTS`.
У существующих модельных тестов не везде есть общий флаг, поэтому quick/common
задаются явным списком, а не простым исключением GUI.

## Инвентаризация и измерение покрытия

`audit_application.py` перечисляет функции, подключения сигналов, CLI и вкладки,
не импортируя приложение. Он связывает их с результатами запусков и необязательным
JSON покрытия. **Упоминание имени в тесте и выполнение строки не доказывают
правильность функции**; непроверенные ветви/входы требуют отдельной приёмки.
В JSON также сохраняются кандидаты циклов модульных импортов, обращения к
старому `utils` и группы одинаковых нетривиальных тел функций. Условные импорты
учитываются консервативно; динамические импорты не разрешаются. Кандидат на дубль
не является рекомендацией удалить функцию.

```powershell
.\.venv\Scripts\python.exe tests\audit_application.py --results "tests/results/ПАПКА_ПРОГОНА" --output tests/results/audit
```

Для покрытия нужен отдельный инструмент разработчика `coverage>=7.10,<8`;
он не требуется для запуска приложения и обычных тестов. Из корня проекта:

```powershell
.\.venv\Scripts\python.exe -m pip install "coverage>=7.10,<8"
$env:NEURO_AUDIT_ROOT = (Get-Location).Path
New-Item -ItemType Directory -Force tests/results/coverage | Out-Null
.\.venv\Scripts\python.exe -m coverage run --rcfile tests/coverage.ini tests/run_tests.py full --sam1-weights "C:/models/sam_vit_b_01ec64.pth" --sam2-weights "C:/models/sam2.1_hiera_tiny.pt"
.\.venv\Scripts\python.exe -m coverage combine --rcfile tests/coverage.ini
.\.venv\Scripts\python.exe -m coverage json --rcfile tests/coverage.ini
.\.venv\Scripts\python.exe tests/audit_application.py --coverage tests/results/coverage/coverage.json --results "tests/results/ПАПКА_FULL" --output tests/results/audit
```

Запуск с покрытием медленнее обычного. Каталог coverage должен быть новым либо
очищенным от старых данных, иначе combine объединит разные версии программы.
Результат: `audit_inventory.json` с функциями/сигналами/исходами тестов и
`audit_inventory.md` со сводкой и списком ненаблюдавшихся входов в функции.
Проверки `test_audit_inventory.py` входят в quick/common; малые проверки
кластеризации — `test_cluster_audit.py`; весь UI при 100/150/200% и безопасный
жизненный цикл фоновых задач — `test_application_audit.py` в common/full.
Это offscreen-эмуляция масштаба, она не заменяет Windows/GDI-проверку.

### Авторазметка объектов

`test_auto_label_batch.py` — нормализация prompts, соответствие confidence геометрии, строгие TXT, контроль изменений файла. `test_auto_label_integration.py` — синтетические YOLO/U-Net/SAM, эквивалентность Preview/Batch, 16-bit и resize, только неразмеченные, защита ручной правки, отмена с сохранением завершённых снимков и Save All. Входы временные; веса не скачиваются.

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full --target test_auto_label_batch --target test_auto_label_integration --target test_unet_labeler --target test_sam_labeler --target test_sahi_workflow --target test_label_save_merge --target test_close_safety
```

### Повторная проверка регрессий SAHI и панели прогресса

Windows: 124 теста, 122 PASS / 2 FAIL (4 декабря 2026; все 10 новых тестов авторазметки PASS). Исправлены обработка глобальной CUDA-маски при SAHI и расчёт размеров общего прогресса; добавлены два регрессионных теста. Повторная приёмка ещё не подтверждена. Запуск одной строкой, без PowerShell backtick:

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full --target test_sahi_workflow --target test_operation_progress
```

### Полный аудит Windows, 4 декабря 2026

Прогон до 6bb9790: 830 тестов — 819 PASS, 7 FAIL, 1 ERROR, 3 SKIP. На 6bb9790 повтор SAHI и прогресса: 21/22 PASS; SAHI полностью PASS, остаток — YoloTrainWindow (высота 59 → 89). Исправлены подсказки размера стека активного заголовка, выбор split.json через общую службу, тестовые фикстуры Unicode PNG и время жизни временного снимка. Добавлен тест стека. Проверка Windows ожидается.

Открытые задачи: воспроизведение трёх нативных сбоев модальных диалогов COCO/resize (0xC0000005), проверка исчезновения двух сбоев чтения снимков после исправления фикстур, диагностика отсутствующего XGBoost (find_spec возвращает None). Нативные падения не считаются закрытыми до успешного прогона. Не ослаблять assertions и не скрывать ERROR/FAIL пропусками.

### Повторный аудит на 28da08e (4 декабря 2026)

66 тестов: 61 PASS, 5 FAIL, 0 ERROR/SKIP. Подтверждены авторазметка (10/10), панель прогресса (12/12), XGBoost после установки xgboost-cpu 3.4.1, исправления Unicode/временных изображений и единый диалог AE. Две новые ошибки: атрибут layout затеняет QWidget.layout(); исправлено вызовом базового метода, добавлен тест. Три повторных падения QMessageBox (0xC0000005) под Windows offscreen требуют проверки реальных диалогов на обычном QPA windows; только эти тесты переведены на него, assertions не изменены. Запускать на интерактивном рабочем столе. Для воспроизведения прежнего режима NEURO_MODAL_QPA_PLATFORM=offscreen. Успех на windows не означает исправление offscreen-бэкенда.

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full --target test_operation_progress --target test_dataset_import --target test_resize_toolbar --target test_source_unification --target test_windows_compatibility
```

### Подтверждение исправлений на Windows — 4 декабря 2026

На коммите `55228436757ff0eb5cc6f49ec5fd8e755efc43a6` выполнен целевой прогон `20261204T162059Z_full_572c83`: **49 PASS, 0 FAIL, 0 ERROR, 0 SKIP**, 172.101 с (176.079 с с накладными расходами runner). Operation progress 13/13, dataset import 12/12, resize toolbar 5/5, source unification 11/11, Windows compatibility 8/8. Все пять провалов предыдущего прогона на 28da08e больше не воспроизводятся в предусмотренных режимах проверки. Три реальные проверки QMessageBox прошли на QPA windows; это не подтверждает исправление Qt offscreen. Ранее подтверждены авторазметка 10/10, SAHI, восстановление XGBoost, сегментация и исправления фикстур. Три теста обучения SAM с реальными локальными весами были пропущены в предыдущем полном прогоне; реальная приёмка CPU/CUDA отдельно не подтверждена. В окружении остаются четыре конфликта pip check с Gradio/Gradio-client/Magika. После данного тестового SHA в master появились изменения AE (9be6aae, cc245f2), поэтому итоговую полную регрессию актуального master ещё необходимо выполнить одним запуском:

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full
```

### Полный прогон с весами SAM — 4 декабря 2026

Прогон `20261204T163922Z_full_0fb894` на `93bb9ee` завершился за 1359.532 с.
Из 840 тестов прошли 838, провалились два, пропусков нет. Все три теста с
локальными весами SAM прошли. В двух провалах Auto выбрал `cuda:0`, хотя
устройство оказалось недоступно. У SegFormer за ошибкой загрузки последовал
сбой модального диалога Qt offscreen. Auto теперь проверяет число видимых
CUDA-устройств, SAHI выбирает устройство после своих импортов, а ошибка
фоновой загрузки модели остаётся в статусе результата и логе вкладки.
В Windows достаточно повторить два провалившихся сценария.

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py full --target test_sahi_workflow.SahiWorkflowGUI.test_deep_backend_demo_worker_and_annotation_inference_use_native_merged_boxes --target test_segformer.SegFormerGUI.test_native_process_from_form_then_load_and_segment_in_application
```

## Уточнение полигонов БГА в редакторе

```powershell
python tests/run_tests.py common --target test_refine_bga_polygons --target test_primitive_drawing_ui --target test_auto_label_integration
```

Модуль test_refine_bga_polygons включен в quick/common/full. Проверки CLI,
синтетических контуров, общей защиты от совместного перекрытия, неизменности
смешанных аннотаций и отмены работают без моделей. Две opt-in GUI-проверки
покрывают окно предпросмотра, отметку предложений, отмену, применение в память
редактора, dirty state и защиту от устаревших результатов.
Новый пакет ожидает запуска Windows; прошлые 42/42 относятся к master до
интеграции инструмента в редактор.

### Опциональное сглаживание BGA (BGA-SMOOTH)

Шесть новых методов SmoothContourTests в test_refine_bga_polygons:
локальные радиальные выбросы и сохранение овальности, исключение
неизмеряемых лучей рамки, четыре формы и завышенный контур, шесть вариантов
обрезки с точным отрезком на каждой стороне, отсутствие ложного замыкания
и неподтвержденных результатов, отказ от фрагментированного контакта.
Существующий GUI-тест также проверяет состояние галочки, оба режима и сброс
предпросмотра при переключении.

```powershell
python tests/run_tests.py common --target test_refine_bga_polygons --target test_annotation_primitives --target test_primitive_drawing_ui
```

Ожидается 18 методов test_refine_bga_polygons, включая 2 GUI.
Окончательный результат на Windows должен быть зафиксирован отдельно.

## UI-INFER — компактный интерфейс инференса и Max det

```powershell
python tests/run_tests.py common --target test_auto_label_batch --target test_auto_label_integration --target test_sahi_workflow --target test_ui_usability --target test_primitive_drawing_ui --target test_sam_labeler --target test_unet_labeler --target test_autoencoder_application
```

Проверки плотной детекции (625 синтетических объектов), лимита 300/1000/3000,
передачи в SAHI, прямого вызова, сброса preview при изменении conf/Max det,
сохранения настроек и выделения при сворачивании. Проверки не являются
оценкой качества обученной модели. GUI-прогоны и реальный плотный набор
ожидают проверки на Windows.

### BGA-BATCH: уточнение всего датасета

```powershell
python tests/run_tests.py common --target test_refine_bga_polygons --target test_auto_label_integration --target test_auto_label_batch
```

Три новые проверки: уточнение синтетического контура с сохранением
других типов, запуск из диалога с пустого кадра и обработка 16-битного
оригинала 1200×1100, неизменность TXT/необработанных кадров, остановка и
защита от внешнего изменения TXT. Автоматический прогон нового пакета
ещё не выполнен.
