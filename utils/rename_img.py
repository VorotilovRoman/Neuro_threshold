
from pathlib import Path
from uuid import uuid4
import re

# ==================== НАСТРОЙКИ ====================

# Папка со снимками
SOURCE_DIR = Path(r"D:\ДАТАСЕТЫ НА ВКРМ\шары на весь экран")

# Начальный номер
START_NUMBER = 1

# Количество цифр в имени
DIGITS = 5

# True — предварительная проверка без переименования
DRY_RUN = False

# Поддерживаемые форматы
EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".gif", ".jfif"
}

# ===================================================


def natural_sort(path):
    """Естественная сортировка имён файлов."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def main():
    source = SOURCE_DIR.resolve()

    if not source.is_dir():
        print(f"Папка не найдена: {source}")
        return

    files = sorted(
        (
            path for path in source.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.lower() in EXTENSIONS
        ),
        key=natural_sort
    )

    total = len(files)
    max_number = 10 ** DIGITS - 1

    if not files:
        print("Изображения не найдены.")
        return

    if START_NUMBER < 1:
        print("Начальный номер должен быть больше нуля.")
        return

    if START_NUMBER + total - 1 > max_number:
        print("Ошибка: превышен диапазон нумерации.")
        return

    # Формирование новых имён
    plan = []

    for number, old_path in enumerate(files, START_NUMBER):
        new_name = f"{number:0{DIGITS}d}{old_path.suffix}"
        new_path = source / new_name

        plan.append((old_path, new_path))

    # Проверка конфликтов с посторонними файлами
    original_paths = set(files)

    for old_path, new_path in plan:
        if new_path.exists() and new_path not in original_paths:
            print(f"Конфликт имени: {new_path.name}")
            return

    print(f"Найдено изображений: {total}")
    print("-" * 60)

    if DRY_RUN:
        for old_path, new_path in plan:
            print(f"{old_path.name} -> {new_path.name}")

        print("\nПроверка завершена. Файлы не изменены.")
        return

    # Этап 1. Переименование во временные имена
    records = []

    try:
        for old_path, new_path in plan:
            temp_path = source / f"__temp_{uuid4().hex}.tmp"

            old_path.rename(temp_path)
            records.append({
                "original": old_path,
                "current": temp_path,
                "target": new_path
            })

        # Этап 2. Назначение окончательных имён
        for record in records:
            target = record["target"]

            if target.exists():
                raise FileExistsError(target)

            record["current"].rename(target)
            record["current"] = target

            print(
                f"{record['original'].name} "
                f"-> {target.name}"
            )

    except Exception as error:
        print(f"\n[ОШИБКА] {error}")
        print("Восстановление исходных имён...")

        try:
            # Освобождаем исходные имена
            for record in records:
                temp_path = source / f"__rollback_{uuid4().hex}.tmp"
                record["current"].rename(temp_path)
                record["current"] = temp_path

            # Восстанавливаем исходные имена
            for record in records:
                record["current"].rename(record["original"])
                record["current"] = record["original"]

            print("Исходные имена восстановлены.")

        except Exception as rollback_error:
            print(f"Ошибка восстановления: {rollback_error}")

            for record in records:
                print(
                    f"{record['current'].name} "
                    f"-> {record['original'].name}"
                )

        return

    print("\n" + "=" * 60)
    print(f"Переименовано: {total}")
    print(f"Первый номер: {START_NUMBER:0{DIGITS}d}")
    print(f"Последний номер: {START_NUMBER + total - 1:0{DIGITS}d}")
    print("=" * 60)


if __name__ == "__main__":
    main()
