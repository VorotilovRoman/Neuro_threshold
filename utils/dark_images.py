
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

# ==================== НАСТРОЙКИ ====================

# Исходная папка со снимками
SOURCE_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\small_images")

# Папка для слишком тёмных снимков
DARK_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\dark_images")

# Папка для слишком светлых снимков
BRIGHT_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\bright_images")

# Пороги средней интенсивности (0-255)
MIN_INTENSITY = 50.0
MAX_INTENSITY = 100.0

# Максимальное значение для 16-битных снимков
UINT16_MAX = 65535

# Проверять вложенные папки
RECURSIVE = True

# Сохранять структуру вложенных папок
KEEP_STRUCTURE = True

# True — только проверка, без перемещения
DRY_RUN = False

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


def mean_intensity(path: Path) -> float:
    """Средняя интенсивность в диапазоне 0-255."""

    with Image.open(path) as img:

        # Монохромные 16-битные изображения
        if img.mode.startswith("I;16"):
            pixels = np.asarray(img)

            return float(
                np.mean(pixels, dtype=np.float64)
                * 255.0 / UINT16_MAX
            )

        # 32-битные целочисленные и вещественные
        # форматы требуют отдельной калибровки
        if img.mode in {"I", "F"}:
            raise ValueError(
                f"Не задан диапазон интенсивности "
                f"для режима {img.mode}"
            )

        # Обычные 8-битные и цветные изображения
        # Цветные снимки переводятся в градации серого
        gray = img.convert("L")
        pixels = np.asarray(gray)

        return float(np.mean(pixels, dtype=np.float64))


def main():
    source = SOURCE_DIR.resolve()
    dark_dir = DARK_DIR.resolve()
    bright_dir = BRIGHT_DIR.resolve()

    if not source.is_dir():
        print(f"Папка не найдена: {source}")
        return

    if not 0 <= MIN_INTENSITY <= MAX_INTENSITY <= 255:
        print("Некорректные пороги интенсивности.")
        return

    if not 1 <= UINT16_MAX <= 65535:
        print("Некорректное значение UINT16_MAX.")
        return

    if (
        source == dark_dir
        or source == bright_dir
        or dark_dir == bright_dir
        or dark_dir in source.parents
        or bright_dir in source.parents
        or dark_dir in bright_dir.parents
        or bright_dir in dark_dir.parents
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
        and not path.resolve().is_relative_to(dark_dir)
        and not path.resolve().is_relative_to(bright_dir)
    ]

    dark = 0
    bright = 0
    normal = 0
    moved = 0
    errors = 0

    print(f"Найдено изображений: {len(files)}")
    print(
        f"Допустимый диапазон: "
        f"{MIN_INTENSITY} - {MAX_INTENSITY}"
    )
    print("-" * 60)

    for index, path in enumerate(files, 1):
        try:
            intensity = mean_intensity(path)

            if intensity < MIN_INTENSITY:
                destination = dark_dir
                category = "ТЁМНЫЙ"
                dark += 1

            elif intensity > MAX_INTENSITY:
                destination = bright_dir
                category = "СВЕТЛЫЙ"
                bright += 1

            else:
                normal += 1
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

            print(
                f"[{index}/{len(files)}] "
                f"[{category}] "
                f"{path.name}: {intensity:.2f}"
            )

        except Exception as error:
            errors += 1
            print(f"[ОШИБКА] {path}: {error}")

    print("\n" + "=" * 60)
    print(f"Всего найдено:    {len(files)}")
    print(f"Тёмных:           {dark}")
    print(f"Светлых:          {bright}")
    print(f"Нормальных:       {normal}")
    print(f"Перемещено:       {moved}")
    print(f"Ошибок:           {errors}")
    print("=" * 60)


if __name__ == "__main__":
    main()
