
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

# ==================== НАСТРОЙКИ ====================

# Исходная папка
SOURCE_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\small_images")

# Папка снимков с низким контрастом
LOW_CONTRAST_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\small_images\low_contrast")

# Папка снимков с высоким контрастом
HIGH_CONTRAST_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\small_images\high_contrast")

# Пороги контраста (стандартное отклонение)
MIN_CONTRAST = 35.0
MAX_CONTRAST = 70.0

# Максимальная интенсивность 16-битных снимков
UINT16_MAX = 65535

# Проверять вложенные папки
RECURSIVE = True

# Сохранять структуру вложенных папок
KEEP_STRUCTURE = True

# True — только проверка, без перемещения
DRY_RUN = False

# Выводить контраст каждого снимка
PRINT_ALL = False

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".gif", ".jfif"
}

# ===================================================


def unique_path(path: Path) -> Path:
    """Предотвращает перезапись файлов."""
    candidate = path
    index = 1

    while candidate.exists():
        candidate = path.with_name(
            f"{path.stem}_{index}{path.suffix}"
        )
        index += 1

    return candidate


def calculate_contrast(path: Path) -> float:
    """
    RMS-контраст — стандартное отклонение
    интенсивности пикселей, приведённых
    к диапазону 0-255.
    """

    with Image.open(path) as img:

        # Монохромные 16-битные изображения
        if img.mode.startswith("I;16"):
            pixels = np.asarray(img)

            contrast = np.std(
                pixels,
                dtype=np.float64
            )

            return float(
                contrast * 255.0 / UINT16_MAX
            )

        # Форматы с неопределённым диапазоном
        if img.mode in {"I", "F"}:
            raise ValueError(
                f"Не задан диапазон интенсивности "
                f"для режима {img.mode}"
            )

        # 8-битные и цветные изображения
        gray = img.convert("L")
        pixels = np.asarray(gray)

        return float(
            np.std(pixels, dtype=np.float64)
        )


def main():
    source = SOURCE_DIR.resolve()
    low_dir = LOW_CONTRAST_DIR.resolve()
    high_dir = HIGH_CONTRAST_DIR.resolve()

    if not source.is_dir():
        print(f"Папка не найдена: {source}")
        return

    if not 0 <= MIN_CONTRAST <= MAX_CONTRAST <= 127.5:
        print("Некорректные пороги контраста.")
        return

    if not 1 <= UINT16_MAX <= 65535:
        print("Некорректное значение UINT16_MAX.")
        return

    if (
        source == low_dir
        or source == high_dir
        or low_dir == high_dir
        or low_dir in source.parents
        or high_dir in source.parents
        or low_dir in high_dir.parents
        or high_dir in low_dir.parents
    ):
        print("Некорректные папки назначения.")
        return

    iterator = (
        source.rglob("*")
        if RECURSIVE
        else source.glob("*")
    )

    files = [
        path for path in iterator
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in EXTENSIONS
        and not path.resolve().is_relative_to(low_dir)
        and not path.resolve().is_relative_to(high_dir)
    ]

    low = 0
    high = 0
    normal = 0
    moved = 0
    errors = 0

    contrast_values = []

    print(f"Найдено изображений: {len(files)}")
    print(
        f"Допустимый контраст: "
        f"{MIN_CONTRAST} - {MAX_CONTRAST}"
    )
    print("-" * 60)

    for index, path in enumerate(files, 1):
        try:
            contrast = calculate_contrast(path)
            contrast_values.append(contrast)

            if contrast < MIN_CONTRAST:
                destination = low_dir
                category = "НИЗКИЙ КОНТРАСТ"
                low += 1

            elif contrast > MAX_CONTRAST:
                destination = high_dir
                category = "ВЫСОКИЙ КОНТРАСТ"
                high += 1

            else:
                normal += 1

                if PRINT_ALL:
                    print(
                        f"[{index}/{len(files)}] "
                        f"[НОРМА] {path.name}: "
                        f"{contrast:.2f}"
                    )

                continue

            if KEEP_STRUCTURE:
                target = destination / path.relative_to(source)
            else:
                target = destination / path.name

            target = unique_path(target)

            if not DRY_RUN:
                target.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.move(str(path), str(target))
                moved += 1

            action = "НАЙДЕН" if DRY_RUN else "ПЕРЕМЕЩЕН"

            print(
                f"[{index}/{len(files)}] "
                f"[{action}] [{category}] "
                f"{path.name}: {contrast:.2f}"
            )

        except Exception as error:
            errors += 1
            print(f"[ОШИБКА] {path}: {error}")

    print("\n" + "=" * 60)
    print(f"Всего найдено:    {len(files)}")
    print(f"Низкий контраст:  {low}")
    print(f"Высокий контраст: {high}")
    print(f"Нормальный:       {normal}")
    print(f"Перемещено:       {moved}")
    print(f"Ошибок:           {errors}")

    if contrast_values:
        print("\nСтатистика контраста:")
        print(f"Минимум:  {np.min(contrast_values):.2f}")
        print(f"Максимум: {np.max(contrast_values):.2f}")
        print(f"Среднее:  {np.mean(contrast_values):.2f}")
        print(f"Медиана:  {np.median(contrast_values):.2f}")

        print("\nПерцентили:")
        for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
            value = np.percentile(contrast_values, p)
            print(f"P{p:02d}: {value:.2f}")

    print("=" * 60)


if __name__ == "__main__":
    main()
