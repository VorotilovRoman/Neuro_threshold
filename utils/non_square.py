
from pathlib import Path
from PIL import Image
import shutil

# ==================== НАСТРОЙКИ ====================

# Исходная папка
SOURCE_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\шары на весь экран")

# Папка для неквадратных снимков
DESTINATION_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\non_square")

# Максимальное отношение большей стороны к меньшей
MAX_RATIO = 1.15

# Проверять вложенные папки
RECURSIVE = True

# Сохранять структуру вложенных папок
KEEP_STRUCTURE = True

# True — только проверка, без перемещения
DRY_RUN = False

# Поддерживаемые форматы
EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".gif"
}

# ===================================================


def unique_path(path: Path) -> Path:
    """Предотвращает перезапись существующих файлов."""
    candidate = path
    index = 1

    while candidate.exists():
        candidate = path.with_name(
            f"{path.stem}_{index}{path.suffix}"
        )
        index += 1

    return candidate


def main():
    source = SOURCE_DIR.resolve()
    destination = DESTINATION_DIR.resolve()

    if not source.is_dir():
        print(f"Исходная папка не найдена: {source}")
        return

    if source == destination or destination in source.parents:
        print("Укажите другую папку назначения.")
        return

    if MAX_RATIO < 1.0:
        print("MAX_RATIO должен быть не меньше 1.0")
        return

    iterator = source.rglob("*") if RECURSIVE else source.glob("*")

    files = [
        path for path in iterator
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
        and not path.resolve().is_relative_to(destination)
    ]

    checked = 0
    non_square = 0
    moved = 0
    errors = 0

    print(f"Найдено изображений: {len(files)}")
    print(f"Допустимое соотношение сторон: {MAX_RATIO}")
    print("-" * 60)

    for path in files:
        try:
            with Image.open(path) as img:
                width, height = img.size

            ratio = max(width, height) / min(width, height)

            checked += 1

            if ratio > MAX_RATIO:
                non_square += 1

                if KEEP_STRUCTURE:
                    target = destination / path.relative_to(source)
                else:
                    target = destination / path.name

                target = unique_path(target)

                info = (
                    f"{path.name}: {width} x {height}, "
                    f"ratio={ratio:.3f}"
                )

                if DRY_RUN:
                    print(f"[НАЙДЕН] {info}")
                else:
                    target.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    shutil.move(str(path), str(target))
                    moved += 1

                    print(f"[ПЕРЕМЕЩЕН] {info}")

        except Exception as error:
            errors += 1
            print(f"[ОШИБКА] {path}: {error}")

    print("\n" + "=" * 60)
    print(f"Всего найдено:     {len(files)}")
    print(f"Проверено:         {checked}")
    print(f"Близкие к квадрату:{checked - non_square}")
    print(f"Неквадратных:      {non_square}")
    print(f"Перемещено:        {moved}")
    print(f"Ошибок:            {errors}")
    print("=" * 60)


if __name__ == "__main__":
    main()
