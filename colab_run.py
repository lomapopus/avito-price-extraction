"""Запуск подготовленного job.zip в Google Colab GPU."""
import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def unpack_job(archive: Path, folder: Path) -> None:
    """Разрешаем продолжать обучение только с тем же архивом."""
    if not archive.is_file():
        raise FileNotFoundError(f"Загрузите результат pipeline.py prepare в {archive}")
    with archive.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    marker = folder / ".job_sha256"
    if folder.exists() and any(folder.iterdir()):
        if not marker.exists() or marker.read_text().strip() != digest:
            raise RuntimeError(f"В {folder} другой запуск. Выберите новую сессию Colab.")
    with zipfile.ZipFile(archive) as job:
        if "pipeline.py" not in job.namelist():
            raise ValueError("Устаревший job.zip. Соберите его заново через pipeline.py prepare.")
        job.extractall(folder)
    marker.write_text(digest)


def main():
    os.environ["USE_TF"] = "0"
    folder = Path("/content/avito_simple")
    unpack_job(Path("/content/job.zip"), folder)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "transformers==4.57.6", "scikit-learn==1.6.1", "safetensors==0.8.0"],
        check=True,
    )
    for stage in os.environ.get("PIPELINE_STAGES", "all").split(","):
        stage = stage.strip()
        if not stage:
            continue
        print(f"=== Running stage: {stage} ===", flush=True)
        with (
            subprocess.Popen(
                [sys.executable, "-u", "pipeline.py", "train", "--stage", stage],
                cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) as proc,
            (folder / "log.txt").open("a") as log,
        ):
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if proc.wait():
                raise RuntimeError(f"Ошибка на этапе {stage}")


if __name__ == "__main__":
    main()
