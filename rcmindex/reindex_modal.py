"""Re-index every catalog movie with a new model on Modal L4 GPUs.

reindex_remote.py's job with Modal in place of a machine on the network. In
batches of --batch movies: pack each movie's frames into one tar (the 640 px
WebPs where they exist, else the originals; millions of small files upload
far slower than a few hundred tars) and upload them to the curtain-reindex
volume; then a GPU container unpacks them, runs rcmindex (CUDA + TensorRT,
built in the image; L4 is Ada like the RTX 4060) and writes the arrays to
the volume, while the next batch uploads. Finished batches are downloaded
into --out/modal-NNN/ (NNN: the first movie's position in the catalog).

Resumable: movies whose report is already in --out are skipped, and tars
already on the volume are not uploaded again. The local frames are never
touched. Afterwards delete the volume (modal volume delete curtain-reindex)
and build an index from --out with build_faiss.py --runs.

    nohup .venv/bin/python -m rcmindex.reindex_modal --model curtain_models/tight-v1-onnx \\
        --out .local/rcmindex-runs-tight-v1 > .local/reindex-modal.log 2>&1 &
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "curtain-reindex"  # indexed_movies_640p/<collection>/<movie>.tar, trained_models_onnx/, index_outputs/<model>/<batch>/
UPLOADS = 4  # movies uploading at once

app = modal.App("curtain-reindex")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = (
    modal.Image.from_registry("nvcr.io/nvidia/tensorrt:25.01-py3")
    .apt_install("libturbojpeg0-dev", "libwebp-dev")
    .run_commands("python3 -m pip install -U 'cmake>=3.28,<4'")  # the image's is 3.24
    .add_local_dir(ROOT / "rcmindex/src", "/rcmindex/src", copy=True)
    .add_local_file(ROOT / "rcmindex/CMakeLists.txt", "/rcmindex/CMakeLists.txt", copy=True)
    .run_commands("cmake -S /rcmindex -B /rcmindex/build -DRCM_BACKEND=cuda -DCMAKE_BUILD_TYPE=Release"
                  " && cmake --build /rcmindex/build -j")
)


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=2 * 60 * 60,
              volumes={"/vol": volume}, retries=1)
def index_batch(name: str, movies: list[str], model: str, batch_size: int = 32, gpu_tag: str = "L4") -> int:
    """Index movies ("<collection>/<movie>") into /vol/index_outputs/<model>/<name>; returns frames indexed."""
    import queue
    import shutil

    volume.reload()
    work = Path("/tmp/work")
    shutil.rmtree(work, ignore_errors=True)
    # rcmindex caches its TensorRT engine beside the model, so a local copy.
    # Copy base model files (excluding plans for other GPU types), then pull
    # any cached .plan engines for this specific GPU tag.
    model_src = Path(f"/vol/trained_models_onnx/{model}")
    (work / "model").mkdir(parents=True, exist_ok=True)
    for item in model_src.iterdir():
        if item.is_file() and (not item.name.endswith(".plan") or gpu_tag == "L4"):
            shutil.copy(item, work / "model" / item.name)
    plan_cache = model_src / "plans" / gpu_tag
    if plan_cache.is_dir():
        for plan in plan_cache.glob("*.plan"):
            shutil.copy(plan, work / "model" / plan.name)
    out = work / "out"

    def extract_one(movie: str) -> Path:
        target = work / "frames" / movie
        target.mkdir(parents=True, exist_ok=True)
        tar_path = Path(f"/vol/indexed_movies_640p/{movie}.tar")
        if not tar_path.exists():  # a validation film compare_models_modal.py uploaded
            tar_path = Path(f"/vol/indexed_movies_fullres/{movie}.tar")
        if not tar_path.exists():  # a film not in the index yet (index_unindexed_modal.py)
            tar_path = Path(f"/vol/unindexed_movies_640p/{movie.split('/')[1]}.tar")
        with tarfile.open(tar_path) as tar:
            tar.extractall(target, filter="data")
        return target

    # Overlap tar extraction on CPU with GPU indexing by streaming each movie's
    # directory into rcmindex --movies-from - as soon as it finishes extracting,
    # and deleting extracted frames as soon as rcmindex prints DONE.
    ready: queue.Queue[Path | None] = queue.Queue(maxsize=4)
    extract_err: list[BaseException] = []

    def producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for target in pool.map(extract_one, movies):
                    ready.put(target)
        except BaseException as exc:
            extract_err.append(exc)
        finally:
            ready.put(None)

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    proc = subprocess.Popen(
        ["/rcmindex/build/rcmindex", "--model", str(work / "model"), "--movies-from", "-",
         "--global", "--batch", str(batch_size), "--output", str(out)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    )

    def feeder() -> None:
        assert proc.stdin is not None
        try:
            while (target := ready.get()) is not None:
                proc.stdin.write(f"{target}\n")
                proc.stdin.flush()
        finally:
            proc.stdin.close()

    feed_thread = threading.Thread(target=feeder, daemon=True)
    feed_thread.start()

    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("DONE "):
            done_dir = line.split()[1]
            shutil.rmtree(done_dir, ignore_errors=True)
    feed_thread.join()
    prod_thread.join()
    rc = proc.wait()
    if extract_err:
        raise extract_err[0]
    if rc != 0:
        raise subprocess.CalledProcessError(rc, proc.args)

    shutil.copytree(out, f"/vol/index_outputs/{model}/{name}", dirs_exist_ok=True)
    # Keep the TensorRT engines rcmindex built (trunk_b*_s*.plan, minutes each)
    # under plans/<gpu_tag>/ so different GPU types (L4, L40S, A100) never clash.
    plan_cache.mkdir(parents=True, exist_ok=True)
    for plan in (work / "model").glob("*.plan"):
        dest = plan_cache / plan.name
        if not dest.exists():
            shutil.copy(plan, dest)
        if gpu_tag == "L4":  # keep legacy path populated for existing L4 callers
            legacy = model_src / plan.name
            if not legacy.exists():
                shutil.copy(plan, legacy)
    volume.commit()
    return sum(json.loads(p.read_text())["frames"] for p in out.glob("*/*.json")
               if not p.name.endswith(".records.json"))


started = time.monotonic()


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} {time.monotonic() - started:6.0f}s] {message}", flush=True)


def main() -> None:
    from rcmindex.reindex_remote import source
    from rcmindex.search import FAISS_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="exported model dir (trunk.onnx, head.*)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--gpu", default="L40S", help="Modal GPU for rcmindex (e.g. L40S, A100-80GB, L4)")
    parser.add_argument("--batch-size", type=int, default=32, help="rcmindex GPU frame batch size")
    parser.add_argument("--parallel", type=int, default=4, help="max Modal GPU containers at once")
    parser.add_argument("--limit", type=int, help="only this many batches (a test run)")
    args = parser.parse_args()
    catalog = [m["movie"] for m in json.loads((FAISS_DIR / "catalog.json").read_text())["movies"]]
    done = {f"{p.parent.name}/{p.stem}" for p in args.out.glob("*/*/*.json") if not p.name.endswith(".records.json")}
    movies = [m for m in catalog if m not in done]
    batches = [movies[i:i + args.batch] for i in range(0, len(movies), args.batch)][:args.limit]
    say(f"{len(movies)} movies to index ({len(done)} done) in {len(batches)} batches")

    def listing(path: str) -> list:
        try:
            return volume.listdir(path, recursive=True)
        except (modal.exception.NotFoundError, FileNotFoundError):
            return []
    uploaded = {e.path.removeprefix("indexed_movies_640p/") for e in listing("indexed_movies_640p") if e.path.endswith(".tar")}
    uploaded |= {e.path.removeprefix("indexed_movies_fullres/") for e in listing("indexed_movies_fullres") if e.path.endswith(".tar")}
    unindexed_tars = {e.path.removeprefix("unindexed_movies_640p/") for e in listing("unindexed_movies_640p") if e.path.endswith(".tar")}
    model = args.model.name
    if not listing(f"trained_models_onnx/{model}"):
        with volume.batch_upload(force=True) as batch:
            batch.put_directory(str(args.model), f"/trained_models_onnx/{model}")
        say(f"uploaded model {model}")

    def upload(movie: str) -> int:
        if f"{movie}.tar" in uploaded or f"{movie.split('/')[1]}.tar" in unindexed_tars:
            return 0
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:  # WebP/JPEG: no point compressing
            for path in sorted(source(movie).iterdir()):
                if path.suffix in (".webp", ".jpg"):
                    tar.add(path, arcname=path.name)
        size = buffer.tell()
        buffer.seek(0)
        with volume.batch_upload(force=True) as batch:
            batch.put_file(buffer, f"/indexed_movies_640p/{movie}.tar")
        return size

    sem = threading.Semaphore(args.parallel)

    def download(name: str, call: modal.FunctionCall) -> None:
        try:
            frames = call.get()
            local = args.out / name
            for entry in volume.listdir(f"index_outputs/{model}/{name}", recursive=True):
                if entry.type != modal.volume.FileEntryType.FILE:
                    continue
                path = local / entry.path.removeprefix(f"index_outputs/{model}/{name}/")
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path.with_suffix(path.suffix + ".part"), "wb") as f:
                    for chunk in volume.read_file(entry.path):
                        f.write(chunk)
                path.with_suffix(path.suffix + ".part").rename(path)
            say(f"{name}: downloaded, {frames:,} frames")
        finally:
            sem.release()

    downloads: list[threading.Thread] = []
    pool = ThreadPoolExecutor(UPLOADS)
    has_plan = any(e.path.endswith(".plan") for e in listing(f"trained_models_onnx/{model}/plans/{args.gpu}"))
    with modal.enable_output(), app.run(detach=True):
        for idx, batch in enumerate(batches):
            sem.acquire()
            name = f"modal-{catalog.index(batch[0]):03d}"
            t = time.monotonic()
            sizes = list(pool.map(upload, batch))
            mb = sum(sizes) / 1e6
            if mb > 0:
                say(f"{name}: uploaded {len(batch)} movies, {mb:,.0f} MB in {time.monotonic() - t:.0f}s"
                    f" ({mb / max(time.monotonic() - t, 1):.1f} MB/s)")
            call = index_batch.with_options(gpu=args.gpu).spawn(
                name, batch, model, batch_size=args.batch_size, gpu_tag=args.gpu
            )
            thread = threading.Thread(target=download, args=(name, call))
            thread.start()
            downloads.append(thread)
            # If no cached TensorRT .plan exists for this GPU yet, wait for the
            # first batch to build and cache it before fanning out in parallel.
            if idx == 0 and not has_plan:
                thread.join()
                has_plan = True
        for thread in downloads:
            thread.join()
    say("all movies indexed")


if __name__ == "__main__":
    main()
