import argparse
import hashlib
import heapq
import json
import os
import re
import signal
import stat
import tempfile
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import chain
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
TAXONOMY_PATH = Path(__file__).with_name("product_taxonomy.json")
DESCRIPTIONS_PATH = TAXONOMY_PATH.with_name("product_taxonomy_descriptions.json")
EVENTS_PATH = ROOT / "data/processed/events_dataset.parquet"
WORK_PATH = ROOT / "data/prep/student_predictions"
TEACHER_PATH = ROOT / "data/prep/jev_teacher"
STUDENT_PATH = ROOT / "data/models/product_student.bin"
SCORE_FORMAT = b"student-conditional-score-v1;missing=255"
PRICE_PER_MILLION = 0.042
JEV_MODEL = "jev-1.14.0"
INSTRUCTIONS = "Classify the product into the best eligible category using its title. Choose None of these if none fits."
PREDICTION_TYPE = pa.binary(6)
MAPPING_KEY = b"top3.category_mapping"
BRIDGE = {
    "All_Beauty": ["Beauty and personal care"],
    "Beauty_and_Personal_Care": ["Beauty and personal care"],
    "Amazon_Fashion": ["Clothing and accessories"],
    "Clothing_Shoes_and_Jewelry": ["Clothing and accessories"],
    "Appliances": ["Kitchen and appliances", "Home"],
    "Arts_Crafts_and_Sewing": ["Arts and crafts"],
    "Automotive": ["Automotive"],
    "Baby_Products": ["Baby"],
    "Cell_Phones_and_Accessories": ["Electronics"],
    "Electronics": ["Electronics"],
    "Gift_Cards": ["Celebrations and subscriptions"],
    "Subscription_Boxes": ["Celebrations and subscriptions"],
    "Grocery_and_Gourmet_Food": ["Food and drink"],
    "Handmade_Products": [
        "Arts and crafts",
        "Clothing and accessories",
        "Home",
        "Celebrations and subscriptions",
    ],
    "Health_and_Household": ["Health and wellness", "Home", "Beauty and personal care"],
    "Health_and_Personal_Care": ["Health and wellness", "Beauty and personal care"],
    "Home_and_Kitchen": [
        "Home",
        "Kitchen and appliances",
        "Tools and hardware",
        "Celebrations and subscriptions",
    ],
    "Industrial_and_Scientific": ["Industrial and scientific", "Tools and hardware"],
    "Musical_Instruments": ["Music equipment"],
    "Office_Products": ["Office and stationery", "Electronics"],
    "Patio_Lawn_and_Garden": ["Garden and outdoor living", "Tools and hardware"],
    "Pet_Supplies": ["Pets"],
    "Sports_and_Outdoors": [
        "Sports and outdoors",
        "Clothing and accessories",
        "Electronics",
    ],
    "Tools_and_Home_Improvement": [
        "Tools and hardware",
        "Home",
        "Kitchen and appliances",
    ],
    "Toys_and_Games": ["Toys and hobbies", "Celebrations and subscriptions"],
    "Video_Games": ["Media and digital products", "Electronics"],
}
for _category in (
    "Books",
    "Kindle_Store",
    "CDs_and_Vinyl",
    "Digital_Music",
    "Magazine_Subscriptions",
    "Movies_and_TV",
    "Software",
):
    BRIDGE[_category] = ["Media and digital products"]
_classifier = None


def normalize(value):
    if isinstance(value, str):
        return " ".join(value.lower().split())
    return ""


def load_taxonomy(path=TAXONOMY_PATH):
    """load category names and keep their existing IDs"""
    taxonomy = json.loads(Path(path).read_text())
    if not isinstance(taxonomy, dict) or len(taxonomy) != 148:
        raise ValueError("Expected 148 category names and IDs")
    if any(type(category_id) is not int for category_id in taxonomy.values()) or list(
        taxonomy.values()
    ) != list(range(148)):
        raise ValueError("Preserve the existing category order and IDs 0 through 147")
    for name in taxonomy:
        parts = name.split(" / ")
        if len(parts) != 2 or not all(parts):
            raise ValueError("Expected parent / fine category names")
    return taxonomy


def eligible_categories(taxonomy):
    # group fine categories under their parent
    parents = {}
    for name, category_id in taxonomy.items():
        parents.setdefault(name.split(" / ")[0], []).append(category_id)
    eligible = {normalize(parent): tuple(ids) for parent, ids in parents.items()}
    for category, groups in BRIDGE.items():
        category_ids = set()
        for parent in groups:
            category_ids.update(parents[parent])
        category_name = normalize(category.replace("_", " "))
        eligible[category_name] = tuple(sorted(category_ids))

    # unknown category, match using title only
    eligible["unknown"] = tuple(taxonomy.values())
    return eligible


def build_classifier(taxonomy, model_path=STUDENT_PATH, cache_size=0):
    """load the local student once per worker"""
    model_path = Path(model_path)
    metadata = json.loads(model_path.with_suffix(".json").read_text())
    if metadata["taxonomy"] != taxonomy or metadata["sha256"] != digest(model_path):
        raise ValueError("Student mapping or model checksum changed")
    if metadata.get("format") != SCORE_FORMAT.decode():
        raise ValueError("Unsupported student score format")
    if not 0 <= cache_size <= 4096:
        raise ValueError("Cache size must be within [0, 4096]")
    if metadata.get("backend") == "linear":
        import joblib

        model = joblib.load(model_path)
        category_ids = {int(value): int(value) for value in model.classes_}
    else:
        import fasttext

        model = fasttext.load_model(str(model_path))
        category_ids = {
            name: int(name.removeprefix("__label__")) for name in model.labels
        }
    ids = list(category_ids.values())
    if len(set(ids)) != len(ids) or any(not 0 <= value < 148 for value in ids):
        raise ValueError("Invalid student labels")
    return {
        "model": model,
        "backend": metadata.get("backend", "fasttext"),
        "category_ids": category_ids,
        "eligible": eligible_categories(taxonomy),
        "cache": OrderedDict(),
        "cache_size": cache_size,
    }


def init_classifier(taxonomy, model_path, cache_size, child=True):
    global _classifier, _native_threads
    if child:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    _native_threads = threadpool_limits(limits=1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _classifier = build_classifier(taxonomy, model_path, cache_size)


def student_scores(titles, classifier):
    # request every learned label before restricting by broad category
    model = classifier["model"]
    if classifier.get("backend") == "linear":
        scores = np.zeros((len(titles), 148), dtype=np.float32)
        if titles:
            scores[:, model.classes_.astype(int)] = model.predict_proba(list(titles))
        if not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Invalid student scores")
        return scores
    labels, values = model.predict(list(titles), k=len(classifier["category_ids"]))
    values = np.asarray(values, dtype=np.float32).reshape(
        len(titles), len(classifier["category_ids"])
    )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid student scores")
    ids = np.fromiter(
        (classifier["category_ids"][name] for names in labels for name in names),
        dtype=np.intp,
    ).reshape(values.shape)
    scores = np.zeros((len(titles), 148), dtype=np.float32)
    scores[np.arange(len(titles))[:, None], ids] = values
    return scores


def pack_scores(scores, category_ids):
    """keep top three matches as category and weight bytes"""
    scores, category_ids = np.asarray(scores), np.asarray(category_ids)
    if scores.ndim != 2 or category_ids.shape != (scores.shape[1],):
        raise ValueError("Expected a score matrix and one ID per score column")
    if (
        category_ids.dtype.kind not in "iu"
        or (category_ids < 0).any()
        or (category_ids > 147).any()
        or len(set(category_ids)) != len(category_ids)
    ):
        raise ValueError("Score columns must have distinct category IDs in [0, 147]")
    if (
        scores.dtype.kind not in "fiu"
        or not np.isfinite(scores).all()
        or (scores < 0).any()
    ):
        raise ValueError("Matching scores must be finite and nonnegative")
    scores = scores.astype(np.float64, copy=False)

    # lower category ID wins when scores are tied
    order = np.argsort(category_ids)
    scores, category_ids = scores[:, order], category_ids[order]
    total = scores.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all():
        raise ValueError("Matching score sum overflow")
    best = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    top_scores = np.take_along_axis(scores, best, axis=1)

    # keep weights relative to all matches
    selected = np.divide(
        top_scores, total, out=np.zeros_like(top_scores), where=total > 0
    )
    ids = category_ids[best]

    # three category and weight pairs, six bytes per row
    packed = np.zeros((len(scores), 6), dtype=np.uint8)
    packed[:, 0::2] = 255
    count = best.shape[1]
    packed[:, : count * 2 : 2] = np.where(top_scores > 0, ids, 255)
    packed[:, 1 : count * 2 : 2] = np.rint(np.clip(selected, 0, 1) * 255).astype(
        np.uint8
    )
    return packed


def predictions_to_arrow(packed):
    packed = np.ascontiguousarray(packed)
    if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != 6:
        raise ValueError("Expected uint8 (rows, 6)")
    return pa.Array.from_buffers(
        PREDICTION_TYPE, len(packed), [None, pa.py_buffer(packed)]
    )


def decode_top3(packed):
    """read category IDs and weights from packed predictions"""
    if isinstance(packed, pa.ChunkedArray):
        packed = packed.combine_chunks()
    if isinstance(packed, pa.Array):
        if packed.type != PREDICTION_TYPE or packed.null_count:
            raise ValueError("Expected non-null fixed_size_binary[6]")
        packed.validate(full=True)
        # read bytes directly from the Arrow buffer
        if len(packed):
            packed = np.frombuffer(
                packed.buffers()[1],
                dtype=np.uint8,
                count=len(packed) * 6,
                offset=packed.offset * 6,
            ).reshape(-1, 6)
        else:
            packed = np.empty((0, 6), dtype=np.uint8)
    packed = np.asarray(packed)
    if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != 6:
        raise ValueError("Expected uint8 (rows, 6)")
    ids = packed[:, 0::2].copy()
    missing = ids == 255
    if (
        ((ids > 147) & ~missing).any()
        or (packed[:, 1::2][missing] != 0).any()
        or (missing[:, :-1] & ~missing[:, 1:]).any()
        or (packed[:, 1:5:2] < packed[:, 3:6:2]).any()
    ):
        raise ValueError("Malformed packed predictions")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if ((ids[:, i] == ids[:, j]) & ~missing[:, i]).any():
            raise ValueError("Duplicate prediction category")
    return ids, packed[:, 1::2].astype(np.float32) / 255


def classify_titles(titles, categories, classifier):
    """match titles within their broad category"""
    if len(titles) != len(categories):
        raise ValueError("Title and category batch lengths differ")
    packed = np.zeros((len(titles), 6), dtype=np.uint8)
    packed[:, 0::2] = 255
    groups = {}
    counts = {"missing_title": 0, "zero_match": 0, "cache_hits": 0}
    for index, (title, category) in enumerate(zip(titles, categories)):
        title = normalize(title)
        if isinstance(category, str):
            category = category.replace("_", " ")
        category = normalize(category)
        eligible = classifier["eligible"].get(category)
        if not eligible:
            continue
        if not title:
            counts["missing_title"] += 1
            continue
        groups.setdefault(category, {}).setdefault(title, []).append(index)
    for category, titles_to_rows in groups.items():
        eligible = classifier["eligible"][category]
        cache = classifier["cache"]
        uncached = list(titles_to_rows)
        if classifier["cache_size"]:
            uncached = []
            for title, rows in titles_to_rows.items():
                key = (category, title)
                if key in cache:
                    packed[rows] = cache[key]
                    cache.move_to_end(key)
                    counts["cache_hits"] += len(rows)
                    if cache[key][0] == 255:
                        counts["zero_match"] += len(rows)
                else:
                    uncached.append(title)
        if uncached:
            # compare titles against eligible categories
            scores = student_scores(uncached, classifier)[:, eligible]
            result = pack_scores(scores, np.asarray(eligible))
            row_groups = [titles_to_rows[title] for title in uncached]
            lengths = np.fromiter(map(len, row_groups), dtype=np.intp)
            rows = np.fromiter(chain.from_iterable(row_groups), dtype=np.intp)
            # reuse matches for repeated titles, keep every event
            packed[rows] = np.repeat(result, lengths, axis=0)
            counts["zero_match"] += int(lengths[result[:, 0] == 255].sum())
            if classifier["cache_size"]:
                for title, prediction in zip(uncached, result):
                    if len(title) <= 1024:
                        cache[(category, title)] = prediction.copy()
                        while len(cache) > classifier["cache_size"]:
                            cache.popitem(last=False)
    return packed, counts


def classify_batch(item):
    index, titles, categories = item
    packed, counts = classify_titles(titles, categories, _classifier)
    return index, packed, counts


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def make_visible(path):
    # clear hidden flag on macOS if needed
    if hasattr(os, "chflags"):
        flags = path.stat().st_flags
        if flags & stat.UF_HIDDEN:
            os.chflags(path, flags & ~stat.UF_HIDDEN)


def atomic_json(path, value):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def ordered_results(tasks, workers, initargs, pool=None):
    if workers == 1:
        init_classifier(*initargs, child=False)
        for task in tasks:
            yield classify_batch(task)
        return
    if pool is None:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=init_classifier,
            initargs=initargs,
        ) as pool:
            yield from ordered_results(tasks, workers, initargs, pool)
        return
    pending = OrderedDict()
    try:
        for task in tasks:
            pending[task[0]] = pool.submit(classify_batch, task)
            if len(pending) >= workers * 2:
                yield pending.popitem(last=False)[1].result()
        while pending:
            yield pending.popitem(last=False)[1].result()
    finally:
        for future in pending.values():
            future.cancel()


def read_descriptions(path, taxonomy):
    descriptions = {}
    if Path(path).exists():
        descriptions = json.loads(Path(path).read_text())
    if any(not isinstance(value, str) for value in descriptions.values()):
        raise ValueError("Descriptions must be strings")
    missing = set(taxonomy) - descriptions.keys()
    if missing:
        warnings.warn(
            f"{len(missing)} categories have no description; using category names"
        )
    return {name: descriptions.get(name, "") for name in taxonomy}


def classify_file(
    events=EVENTS_PATH,
    output=None,
    work_dir=WORK_PATH,
    batch_size=10000,
    workers="auto",
    model_path=STUDENT_PATH,
    cache_size=0,
    limit=None,
    keep_checkpoints=False,
):
    """classify batches, then add predictions to the dataset"""
    events = Path(events).resolve()
    if output is None:
        output = events
    else:
        output = Path(output).absolute()
    if output.is_symlink() or (output.exists() and output.resolve() != events):
        raise FileExistsError("Output already exists or aliases another file")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Batch size and pilot limit must be positive")
    taxonomy = load_taxonomy()
    model_path = Path(model_path).resolve()
    initargs = (taxonomy, model_path, cache_size)

    # check parameters before opening checkpoints
    build_classifier(*initargs)
    with pq.ParquetFile(events) as source:
        schema = source.schema_arrow
        rows = source.metadata.num_rows
    if not {"title", "category"} <= set(schema.names):
        raise ValueError("Expected title and category columns")
    # replace old predictions, keep the broad category for classification
    if "top3_predictions" in schema.names:
        schema = schema.remove(schema.get_field_index("top3_predictions"))
    original_columns = schema.names
    total = rows if limit is None else min(limit, rows)
    if total < rows and output.resolve() == events:
        raise ValueError("Limited pilots must use a separate output")
    directory = Path(work_dir)
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "version": SCORE_FORMAT.decode(),
        "source": str(events),
        "sha256": digest(events),
        "rows": total,
        "batch_size": batch_size,
        "taxonomy": taxonomy,
        "student_sha256": digest(model_path),
        "bridge": BRIDGE,
        "student_metadata": json.loads(model_path.with_suffix(".json").read_text()),
        "numpy": np.__version__,
        "pyarrow": pa.__version__,
    }
    manifest = directory / "source.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        # a new source or student needs fresh prediction batches
        for path in directory.glob("[0-9]" * 8 + ".parquet"):
            path.unlink()
        print("Classification settings changed; restarting prediction batches")
    atomic_json(manifest, config)
    batches = (total + batch_size - 1) // batch_size

    def checkpoint(index):
        return directory / f"{index:08}.parquet"

    def valid(index):
        path = checkpoint(index)
        if not path.exists():
            return False
        try:
            table = pq.read_table(path)
            decode_top3(table["top3_predictions"])
            return (
                table.num_rows == min(batch_size, total - index * batch_size)
                and (table.schema.metadata or {}).get(b"batch") == str(index).encode()
            )
        except (ValueError, pa.ArrowException, KeyError):
            return False

    # reuse completed batches from an interrupted run
    completed = {index for index in range(batches) if valid(index)}

    def tasks():
        with pq.ParquetFile(events) as source:
            for index, batch in enumerate(
                source.iter_batches(
                    batch_size=batch_size,
                    columns=["title", "category"],
                    use_threads=False,
                )
            ):
                if index >= batches:
                    break
                if index in completed:
                    continue
                batch = batch.slice(0, min(batch_size, total - index * batch_size))
                yield index, batch["title"].to_pylist(), batch["category"].to_pylist()

    if str(workers) == "auto":
        sample_tasks = []
        with pq.ParquetFile(events) as source:
            groups = np.linspace(0, max(0, source.num_row_groups - 1), 8, dtype=int)
            for index, group in enumerate(sorted(set(groups)) if rows else []):
                sample = next(
                    source.iter_batches(
                        batch_size=min(batch_size, 5000),
                        row_groups=[int(group)],
                        columns=["title", "category"],
                        use_threads=False,
                    ),
                    None,
                )
                if sample is not None:
                    sample_tasks.append(
                        (
                            index,
                            sample["title"].to_pylist(),
                            sample["category"].to_pylist(),
                        )
                    )
        # turn off cache so both worker counts get the same work
        benchmark_args = (*initargs[:-1], 0)
        timings = {}
        for count in (1, 4):
            if count > 1:
                context = ProcessPoolExecutor(
                    max_workers=count,
                    mp_context=get_context("spawn"),
                    initializer=init_classifier,
                    initargs=benchmark_args,
                )
            else:
                context = nullcontext(None)
            with context as pool:
                if count == 1:
                    init_classifier(*benchmark_args, child=False)
                # warm workers once, then measure the same batches again
                for repeat in range(2):
                    start = time.perf_counter()
                    results = (
                        map(classify_batch, sample_tasks)
                        if count == 1
                        else ordered_results(
                            iter(sample_tasks), count, benchmark_args, pool
                        )
                    )
                    for _ in results:
                        pass
                timings[count] = time.perf_counter() - start
        workers = 4 if sample_tasks and timings[4] < timings[1] * 0.9 else 1
        print(f"Auto workers: {workers}; steady-throughput seconds {timings}")
        del sample_tasks
    workers = int(workers)
    if not 1 <= workers <= 4:
        raise ValueError("Use 1 through 4 workers")
    with tqdm(
        total=batches, initial=len(completed), desc="Classifying", unit=" batches"
    ) as progress:
        for index, packed, counts in ordered_results(tasks(), workers, initargs):
            field_schema = pa.schema(
                [pa.field("top3_predictions", PREDICTION_TYPE, nullable=False)],
                metadata={
                    b"batch": str(index).encode(),
                    b"counts": json.dumps(counts).encode(),
                },
            )
            path = checkpoint(index)
            temporary = path.with_suffix(".parquet.partial")
            pq.write_table(
                pa.Table.from_arrays(
                    [predictions_to_arrow(packed)], schema=field_schema
                ),
                temporary,
                compression="zstd",
            )
            temporary.replace(path)
            progress.update(1)

    # write predictions alongside the original columns
    metadata = {
        key: value
        for key, value in (schema.metadata or {}).items()
        if not key.startswith(b"top3.")
    }
    metadata.update(
        {
            MAPPING_KEY: json.dumps(taxonomy).encode(),
            b"top3.format": SCORE_FORMAT,
            b"top3.classifier": config["student_sha256"].encode(),
            b"top3.config": json.dumps(config).encode(),
        }
    )
    schema = schema.append(
        pa.field("top3_predictions", PREDICTION_TYPE, nullable=False)
    ).with_metadata(metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f"{output.name}.", suffix=".partial", dir=output.parent
    )
    os.close(fd)
    temporary = Path(name)
    counts = {"missing_title": 0, "zero_match": 0, "cache_hits": 0}
    try:
        with (
            pq.ParquetFile(events) as source,
            pq.ParquetWriter(temporary, schema, compression="zstd") as writer,
            tqdm(total=total, desc="Writing", unit=" events") as progress,
        ):
            for index, batch in enumerate(
                source.iter_batches(
                    batch_size=batch_size, columns=original_columns, use_threads=False
                )
            ):
                if index >= batches:
                    break
                batch = batch.slice(0, min(batch_size, total - index * batch_size))
                table = pq.read_table(checkpoint(index))
                predictions = table["top3_predictions"].combine_chunks()
                decode_top3(predictions)
                if len(predictions) != len(batch):
                    raise ValueError("Checkpoint row alignment changed")
                batch_counts = json.loads(table.schema.metadata[b"counts"])
                for key in counts:
                    counts[key] += batch_counts.get(key, 0)
                writer.write_table(
                    pa.Table.from_arrays(
                        [*(batch[name] for name in original_columns), predictions],
                        schema=schema,
                    )
                )
                progress.update(len(batch))
        # replace dataset only after checking the completed file
        print("Verifying output and source...")
        if (
            pq.ParquetFile(temporary).metadata.num_rows != total
            or digest(events) != config["sha256"]
        ):
            raise ValueError("Source or output row count changed; refusing replacement")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        if output.resolve() == events:
            temporary.replace(output)
        else:
            os.link(temporary, output)
            temporary.unlink()
        make_visible(output)
    finally:
        temporary.unlink(missing_ok=True)
    if not keep_checkpoints:
        for index in range(batches):
            checkpoint(index).unlink()
        manifest.unlink()
    print(f"Completed {total:,} events. Diagnostics: {counts}")
    return output


def iter_training_batches(path, batch_size=100000, columns=None):
    with pq.ParquetFile(path) as source:
        classification_identity(source.schema_arrow)
        stored = json.loads(
            (source.schema_arrow.metadata or {}).get(MAPPING_KEY, b"{}")
        )
        if list(stored.items()) != list(load_taxonomy().items()):
            raise ValueError(
                "Prediction category mapping differs from training taxonomy"
            )
        if columns is not None:
            columns = list(dict.fromkeys([*columns, "top3_predictions"]))
        for batch in source.iter_batches(
            batch_size=batch_size, columns=columns, use_threads=False
        ):
            ids, weights = decode_top3(batch["top3_predictions"])
            yield batch, ids, weights


def classification_identity(schema):
    metadata = schema.metadata or {}
    if not metadata.get(b"top3.classifier"):
        raise ValueError("Missing student classifier identity")
    return metadata[b"top3.classifier"].decode()


def sample_products(events, directory, limit=None):
    """keep a bounded diverse pool, then group product aliases before splitting"""
    directory = Path(directory)
    destination = directory / "candidates.parquet"
    stat = Path(events).stat()
    config = {
        "source": [str(Path(events).resolve()), stat.st_size, stat.st_mtime_ns],
        "taxonomy": load_taxonomy(),
        "bridge": BRIDGE,
        "limit": limit,
    }
    manifest = directory / "sample.json"
    if manifest.exists():
        stored = json.loads(manifest.read_text())
        if any(stored[key] != config[key] for key in ("taxonomy", "bridge", "limit")):
            raise ValueError("Sampling settings changed")
        if destination.exists():
            return destination
    directory.mkdir(parents=True, exist_ok=True)
    eligible = eligible_categories(config["taxonomy"])
    pools, heaps = {}, {}
    capacity = 60000 // (len(BRIDGE) + 1)
    rows = 0
    with pq.ParquetFile(events) as source:
        for batch in source.iter_batches(
            batch_size=10000,
            columns=["title", "category", "parent_asin"],
            use_threads=False,
        ):
            if limit is not None:
                batch = batch.slice(0, min(len(batch), max(0, limit - rows)))
            for title, category, asin in zip(
                *(
                    batch[name].to_pylist()
                    for name in ("title", "category", "parent_asin")
                )
            ):
                title = normalize(title)[:512]
                category = (
                    normalize(category.replace("_", " "))
                    if isinstance(category, str)
                    else ""
                )
                if not title or category not in eligible:
                    continue
                cluster = hashlib.sha256(
                    re.sub(r"\d+", "#", title).encode()
                ).hexdigest()
                key = hashlib.sha256((category + cluster).encode()).hexdigest()
                rank = int(key, 16)
                pool = pools.setdefault(category, {})
                heap = heaps.setdefault(category, [])
                if key in pool:
                    continue
                if len(pool) == capacity:
                    if rank >= -heap[0][0]:
                        continue
                    _, removed = heapq.heappop(heap)
                    del pool[removed]
                pool[key] = {
                    "key": key,
                    "title": title,
                    "category": category,
                    "source_id": asin or key,
                    "cluster": cluster,
                }
                heapq.heappush(heap, (-rank, key))
            rows += len(batch)
            if limit is not None and rows >= limit:
                break
    records = sorted(
        (record for pool in pools.values() for record in pool.values()),
        key=lambda row: row["key"],
    )
    if not records:
        raise ValueError("No usable product titles")

    # same product or near-duplicate title must stay in the same split
    parents = list(range(len(records)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    aliases = {}
    for index, row in enumerate(records):
        for alias in ("product:" + row["source_id"], "title:" + row["cluster"]):
            if alias in aliases:
                left, right = root(index), root(aliases[alias])
                parents[max(left, right)] = min(left, right)
            aliases[alias] = index
    for index, row in enumerate(records):
        row["group"] = records[root(index)]["key"]
        row["split"] = "holdout" if int(row["group"], 16) % 5 == 0 else "train"
    temporary = destination.with_suffix(".parquet.partial")
    pq.write_table(pa.Table.from_pylist(records), temporary, compression="zstd")
    temporary.replace(destination)
    atomic_json(manifest, config)
    return destination


def teacher_request(row, taxonomy):
    ids = eligible_categories(taxonomy).get(row["category"], ())
    names = {value: name for name, value in taxonomy.items()}
    criteria = {names[index]: None for index in ids}
    if not criteria:
        raise ValueError("No eligible teacher choices")
    criteria["None of these"] = None
    return {
        "model": JEV_MODEL,
        "state": {"title": row["title"], "broad_category": row["category"]},
        "questions": {
            "category": {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": criteria,
            }
        },
    }


def parse_teacher(response, request, taxonomy):
    answer = response["answers"]["category"]
    probabilities = answer["probabilities"]
    values = np.asarray(list(probabilities.values()), dtype=np.float64)
    tokens = response["usage"]["input_tokens"]
    confidence = answer.get("confidence")
    if (
        response["model"] != JEV_MODEL
        or answer.get("type") != "choice"
        or set(probabilities) != set(request["questions"]["category"]["criteria"])
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.isclose(values.sum(), 1, atol=1e-4)
        or answer["choice"] not in probabilities
        or type(tokens) is not int
        or tokens < 0
        or (
            confidence is not None
            and (
                not isinstance(confidence, (int, float))
                or not np.isfinite(confidence)
                or not 0 <= confidence <= 1
            )
        )
    ):
        raise ValueError("Incomplete or invalid Jev response")
    return {
        "label": taxonomy.get(answer["choice"], 255),
        "probabilities": probabilities,
        "confidence": answer.get("confidence"),
        "model": response["model"],
    }, tokens


def read_journal(directory):
    events = []
    path = Path(directory) / "labels.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                raise ValueError(
                    "Incomplete journal; preserve and repair its final line before resuming"
                )
    starts = {
        event["attempt"]: event for event in events if event["status"] == "started"
    }
    finishes = {
        event["attempt"]: event for event in events if event["status"] == "finished"
    }
    spent = sum(finishes.get(key, value)["cost"] for key, value in starts.items())
    blocked = {value["key"] for key, value in starts.items() if key not in finishes}
    blocked.update(event["key"] for event in finishes.values())
    labels = [event for event in finishes.values() if event.get("label", 255) != 255]
    return spent, blocked, labels, events


def label_products(
    directory, stage, allow_paid=False, max_cost=4.0, model_path=STUDENT_PATH
):
    if not allow_paid:
        raise ValueError(
            "Paid API execution requires explicit approval through --max-cost"
        )
    # prevent two labeling jobs from spending against the same journal
    lock = Path(directory) / "labeling.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.close(descriptor)
        return run_teacher(directory, stage, allow_paid, max_cost, model_path)
    finally:
        lock.unlink()


def run_teacher(
    directory, stage, allow_paid=False, max_cost=4.0, model_path=STUDENT_PATH
):
    """one connected client, resumable results, reserve every attempt before sending"""
    if not allow_paid:
        raise ValueError(
            "Paid API execution requires explicit approval through --max-cost"
        )
    import requests
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise ValueError("TYPESAFE_API_KEY is not configured")
    directory = Path(directory)
    taxonomy = load_taxonomy()
    config = {
        "model": JEV_MODEL,
        "taxonomy": taxonomy,
        "instructions": INSTRUCTIONS,
        "candidates_sha256": digest(directory / "candidates.parquet"),
        "price": PRICE_PER_MILLION,
    }
    manifest = directory / "teacher.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Teacher configuration changed")
    atomic_json(manifest, config)
    spent, blocked, labels, events = read_journal(directory)
    ceiling = min(max_cost, 0.10) if stage == "pilot" else max_cost
    if not np.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Invalid budget")
    reserve = 65536 * PRICE_PER_MILLION / 1_000_000
    attempts = len(events)
    pilot_count = sum(
        event.get("stage") == "pilot" and event["status"] == "started"
        for event in events
    )
    completed = (
        sum(label["stage"] == "expand" for label in labels)
        if stage == "expand"
        else sum(label["stage"] != "expand" for label in labels)
    )
    target = 6000 if stage == "expand" else 24000
    if (
        spent + reserve > ceiling
        or completed >= target
        or (stage == "pilot" and pilot_count >= 200)
    ):
        return quote_labels(directory)
    candidates = pq.read_table(directory / "candidates.parquet").to_pylist()
    candidates.sort(key=lambda row: row["key"])
    known_rows = {row["key"]: row for row in candidates}
    # round-robin broad categories so small pilots cover every available stratum
    groups = {}
    for row in candidates:
        groups.setdefault(row["category"], []).append(row)
    candidates = [
        rows[index]
        for index in range(max(map(len, groups.values())))
        for rows in groups.values()
        if index < len(rows)
    ]
    if stage == "expand":
        eligible = [
            row
            for row in candidates
            if row["key"] not in blocked and row["split"] == "train"
        ]
        student = build_classifier(taxonomy, model_path)
        ranked = []
        for start in range(0, len(eligible), 1000):
            batch = eligible[start : start + 1000]
            scores = student_scores([row["title"] for row in batch], student)
            for row, score in zip(batch, scores):
                subset = np.sort(score[list(student["eligible"][row["category"]])])
                margin = subset[-1] - (subset[-2] if len(subset) > 1 else 0)
                ranked.append((float(margin), row["key"], row))
        groups = {}
        for _, _, row in sorted(ranked):
            groups.setdefault(row["category"], []).append(row)
        candidates = [
            rows[index]
            for index in range(max(map(len, groups.values()), default=0))
            for rows in groups.values()
            if index < len(rows)
        ]
    blocked_groups = {known_rows[key]["group"] for key in blocked if key in known_rows}
    with (
        requests.Session() as client,
        (directory / "labels.jsonl").open("a") as journal,
    ):
        client.headers.update({"Authorization": "Bearer " + api_key})

        def save(event):
            journal.write(json.dumps(event, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        for row in tqdm(candidates, desc="Teacher", unit=" products"):
            if (
                (stage == "pilot" and pilot_count >= 200)
                or (stage == "label" and completed >= 24000)
                or (stage == "expand" and completed >= 6000)
            ):
                break
            if row["key"] in blocked or row["group"] in blocked_groups:
                continue
            request = teacher_request(row, taxonomy)
            for retry in range(3):
                if spent + reserve > ceiling:
                    print("Budget reservation reached; no further requests sent")
                    return quote_labels(directory)
                attempts += 1
                attempt = str(attempts)
                save(
                    {
                        "status": "started",
                        "attempt": attempt,
                        "key": row["key"],
                        "cost": reserve,
                        "stage": stage,
                    }
                )
                spent += reserve
                pilot_count += 1
                try:
                    response = client.post(
                        "https://api.typesafe.ai/v1/systemone", json=request, timeout=30
                    )
                except requests.RequestException:
                    # outcome may already be billed, never automatically repeat it
                    blocked.add(row["key"])
                    blocked_groups.add(row["group"])
                    break
                cost = reserve
                try:
                    usage = response.json() if response.ok else {}
                except ValueError:
                    usage = {}
                if not isinstance(usage, dict):
                    usage = {}
                tokens = usage.get("usage", {}).get("input_tokens")
                if type(tokens) is int and tokens >= 0:
                    cost = tokens * PRICE_PER_MILLION / 1_000_000
                record = {
                    "status": "finished",
                    "attempt": attempt,
                    "key": row["key"],
                    "cost": cost,
                    "stage": "initial" if stage != "expand" else "expand",
                }
                if type(tokens) is int and tokens >= 0:
                    record["input_tokens"] = tokens
                if response.ok:
                    try:
                        parsed, tokens = parse_teacher(usage, request, taxonomy)
                        record.update(parsed, input_tokens=tokens)
                    except (ValueError, KeyError, TypeError):
                        record["error"] = "Invalid teacher response"
                else:
                    record["error"] = f"HTTP {response.status_code}"
                save(record)
                spent += cost - reserve
                if record.get("label", 255) != 255:
                    labels.append(record)
                    completed += 1
                transient = response.status_code in (429, 529, 500, 502, 503, 504)
                if (
                    not transient
                    or retry == 2
                    or (stage == "pilot" and pilot_count >= 200)
                ):
                    blocked.add(row["key"])
                    blocked_groups.add(row["group"])
                    break
                try:
                    delay = max(2**retry, float(response.headers.get("Retry-After", 0)))
                except ValueError:
                    delay = 2**retry
                time.sleep(min(delay, 60))
    return quote_labels(directory)


def quote_labels(directory):
    spent, _, labels, events = read_journal(directory)
    usage = [event["input_tokens"] for event in events if "input_tokens" in event]
    means = {}
    rows = {
        row["key"]: row
        for row in pq.read_table(Path(directory) / "candidates.parquet").to_pylist()
    }
    for label in labels:
        means.setdefault(rows[label["key"]]["category"], []).append(
            label["input_tokens"]
        )
    average = float(np.mean(usage)) if usage else None
    # include failed requests and unresolved reservations in the projection
    projection = spent / len(labels) * 30000 if labels else None
    report = {
        "spent_or_reserved": spent,
        "successful_labels": len(labels),
        "mean_input_tokens": average,
        "p95_input_tokens": float(np.percentile(usage, 95)) if usage else None,
        "category_mean_tokens": {
            key: float(np.mean(values)) for key, values in means.items()
        },
        "projected_30000": projection,
        "with_contingency": projection * 1.3 if projection else None,
    }
    atomic_json(Path(directory) / "quote.json", report)
    print(json.dumps(report, indent=2))
    return report


def tfidf_baseline(rows, taxonomy):
    """offline comparison only, never used for dataset classification"""
    from sklearn.feature_extraction.text import TfidfVectorizer

    descriptions = read_descriptions(DESCRIPTIONS_PATH, taxonomy)
    documents = [
        name.split(" / ")[1] + ". " + descriptions.get(name, "") for name in taxonomy
    ]
    titles = [row["title"] for row in rows]
    scores = np.zeros((len(rows), 148), dtype=np.float32)
    for weight, analyzer, ngrams in ((0.7, "word", (1, 2)), (0.3, "char_wb", (3, 5))):
        vectorizer = TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngrams, dtype=np.float32
        )
        references = vectorizer.fit_transform(documents)
        scores += weight * (vectorizer.transform(titles) @ references.T).toarray()
    eligible = eligible_categories(taxonomy)
    report = {}
    for category in sorted({row["category"] for row in rows}):
        selected = [
            index for index, row in enumerate(rows) if row["category"] == category
        ]
        ids, _ = decode_top3(
            pack_scores(
                scores[selected][:, eligible[category]], np.array(eligible[category])
            )
        )
        targets = np.array([rows[index]["label"] for index in selected])
        report[category] = {
            "examples": len(selected),
            "top1_agreement": float((ids[:, 0] == targets).mean()),
            "top3_agreement": float((ids == targets[:, None]).any(axis=1).mean()),
        }
    return report


def training_settings():
    from importlib.metadata import version

    return {
        "profile": "student-search-v2",
        "features": 100000,
        "C": [1, 4],
        "solver": "saga",
        "iterations": 500,
        "tolerance": 0.001,
        "promotion_gain": 0.05,
        # "fasttext_epochs": 50,
        "versions": {name: version(name) for name in ("numpy", "scikit-learn")},
    }


def student_is_current(metadata, signature):
    # old fastText-only settings do not change the linear student's recipe
    stored = dict(metadata.get("training", {}))
    stored.pop("fasttext_epochs", None)
    stored["versions"] = {
        name: value
        for name, value in stored.get("versions", {}).items()
        if name != "fasttext"
    }
    return (
        metadata.get("training_labels_sha256") == signature
        and stored == training_settings()
    )


# def fasttext_check(directory):
#     # epoch zero exposes initialization without learning from any labels
#     import fasttext
#
#     path = Path(directory) / "initialization.txt"
#     path.write_text("__label__0 alpha beta\n__label__1 gamma delta\n" * 10)
#     try:
#         model = fasttext.train_supervised(
#             input=str(path),
#             epoch=0,
#             dim=32,
#             bucket=1000,
#             wordNgrams=2,
#             minn=3,
#             maxn=5,
#             thread=4,
#             verbose=0,
#         )
#     except (RuntimeError, ValueError) as error:
#         return {"usable": False, "error": str(error)}
#     matrix = model.get_input_matrix()
#     zero_fraction = float((matrix == 0).mean())
#     return {
#         "zero_fraction": zero_fraction,
#         "usable": bool(np.isfinite(matrix).all() and zero_fraction < 0.01),
#     }


def student_report(rows, classifier):
    totals = {}
    start = time.perf_counter()
    for offset in range(0, len(rows), 2048):
        batch = rows[offset : offset + 2048]
        packed, _ = classify_titles(
            [row["title"] for row in batch],
            [row["category"] for row in batch],
            classifier,
        )
        ids, _ = decode_top3(packed)
        targets = np.array([row["label"] for row in batch])
        categories = np.array([row["category"] for row in batch])
        for category in set(categories):
            selected = categories == category
            values = totals.setdefault(str(category), np.zeros(3, dtype=np.int64))
            values += [
                selected.sum(),
                (ids[selected, 0] == targets[selected]).sum(),
                (ids[selected] == targets[selected, None]).any(axis=1).sum(),
            ]
    totals["overall"] = sum(totals.values(), np.zeros(3, dtype=np.int64))
    return {
        category: {
            "examples": int(count),
            "top1_agreement": float(top1 / count),
            "top3_agreement": float(top3 / count),
        }
        for category, (count, top1, top3) in totals.items()
    }, len(rows) / max(time.perf_counter() - start, 1e-9)


def fit_student(task):
    """one candidate per process, native numerical work stays on one core"""
    import joblib
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    config, training, validation, path, taxonomy = task
    start = time.perf_counter()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=100000,
                dtype=np.float32,
            ),
            LogisticRegression(
                C=config["C"],
                solver="saga",
                max_iter=500,
                tol=0.001,
                random_state=0,
            ),
        )
        model.fit(
            [row["title"] for row in training], [row["label"] for row in training]
        )
        joblib.dump(model, path)
        classifier = {"model": model, "backend": "linear"}
        # import fasttext
        #
        # text = Path(str(path) + ".txt")
        # text.write_text(
        #     "".join(f"__label__{row['label']} {row['title']}\n" for row in training)
        # )
        # model = fasttext.train_supervised(
        #     input=str(text),
        #     loss="softmax",
        #     dim=32,
        #     wordNgrams=2,
        #     minn=0,
        #     maxn=0,
        #     bucket=100000,
        #     lr=0.1,
        #     epoch=50,
        #     thread=4,
        #     verbose=0,
        # )
        # model.save_model(str(path))
        # classifier = {
        #     "model": model,
        #     "category_ids": {
        #         name: int(name.removeprefix("__label__")) for name in model.labels
        #     },
        # }
        classifier.update(
            eligible=eligible_categories(taxonomy), cache=OrderedDict(), cache_size=0
        )
        report, throughput = student_report(validation, classifier)
    import resource

    return {
        "config": config,
        "validation": report["overall"],
        "rows_per_second": throughput,
        "seconds": time.perf_counter() - start,
        "bytes": Path(path).stat().st_size,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def train_student(directory=TEACHER_PATH, model_path=STUDENT_PATH):
    """select on training groups, check holdout before publishing"""
    directory, model_path = Path(directory), Path(model_path)
    taxonomy = load_taxonomy()
    eligible = eligible_categories(taxonomy)
    rows = {
        row["key"]: row
        for row in pq.read_table(directory / "candidates.parquet").to_pylist()
    }
    labels = read_journal(directory)[2]
    training, holdout = [], []
    for label in labels:
        row = dict(rows[label["key"]], label=label["label"])
        if row["label"] not in eligible[row["category"]]:
            raise ValueError("Teacher label outside eligible categories")
        if label["stage"] == "expand" and row["split"] == "holdout":
            raise ValueError("Expansion cannot contain holdout groups")
        (holdout if row["split"] == "holdout" else training).append(row)
    if not training or not holdout:
        raise ValueError("Need labeled training and holdout groups")
    split_groups = {row["group"] for row in training}
    if split_groups & {row["group"] for row in holdout}:
        raise ValueError("Product group crosses training and holdout")
    inner, validation = [], []
    for row in training:
        number = int(hashlib.sha256(row["group"].encode()).hexdigest(), 16)
        (validation if number % 5 == 0 else inner).append(row)
    if not inner or not validation:
        raise ValueError("Need training groups for inner validation")
    settings = training_settings()
    signature = hashlib.sha256(
        json.dumps(sorted((label["key"], label["label"]) for label in labels)).encode()
    ).hexdigest()
    metadata_path = model_path.with_suffix(".json")
    if model_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if student_is_current(metadata, signature):
            build_classifier(taxonomy, model_path)
            print("Student labels and training configuration unchanged")
            return json.loads(model_path.with_suffix(".metrics.json").read_text())
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=model_path.parent) as temporary:
        temporary = Path(temporary)
        # diagnostic = fasttext_check(temporary)
        # print(f"FastText initialization: {diagnostic}", flush=True)
        tasks = [
            (
                {"backend": "linear", "C": value},
                inner,
                validation,
                temporary / f"trial{value}.bin",
                taxonomy,
            )
            for value in (1, 4)
        ]
        trials, failures = [], []
        with ProcessPoolExecutor(
            max_workers=2, mp_context=get_context("spawn")
        ) as pool:
            futures = [pool.submit(fit_student, task) for task in tasks]
            for task, future in zip(tasks, futures):
                try:
                    result = future.result()
                    trials.append(result)
                    print(f"Candidate: {result}", flush=True)
                except (ValueError, RuntimeError, Warning) as error:
                    failures.append({"config": task[0], "error": str(error)})
        # if diagnostic["usable"]:
        #     task = (
        #         {"backend": "fasttext"},
        #         inner,
        #         validation,
        #         temporary / "fasttext.bin",
        #         taxonomy,
        #     )
        #     try:
        #         trials.append(fit_student(task))
        #     except (ValueError, RuntimeError, Warning) as error:
        #         failures.append({"config": task[0], "error": str(error)})
        if not trials:
            raise ValueError(f"No valid converged candidates: {failures}")
        selected = max(
            trials,
            key=lambda row: (
                row["validation"]["top3_agreement"],
                row["validation"]["top1_agreement"],
                row["rows_per_second"],
            ),
        )
        candidate = temporary / "selected.bin"
        # refit the selected configuration without looking at holdout labels
        final_fit = fit_student(
            (selected["config"], training, validation, candidate, taxonomy)
        )
        metadata = {
            "format": SCORE_FORMAT.decode(),
            "taxonomy": taxonomy,
            "sha256": digest(candidate),
            "backend": selected["config"]["backend"],
            "training": settings,
            "selected": selected["config"],
            "labels_sha256": digest(directory / "labels.jsonl"),
            "training_labels_sha256": signature,
            "teacher_model": JEV_MODEL,
            "unseen_categories": sorted(
                set(range(148)) - {row["label"] for row in training}
            ),
        }
        atomic_json(candidate.with_suffix(".json"), metadata)
        classifier = build_classifier(taxonomy, candidate)
        results, throughput = student_report(holdout, classifier)
        baseline = tfidf_baseline(holdout, taxonomy)
        count = sum(row["examples"] for row in baseline.values())
        baseline["overall"] = {
            "examples": count,
            **{
                name: sum(row["examples"] * row[name] for row in baseline.values())
                / count
                for name in ("top1_agreement", "top3_agreement")
            },
        }
        previous = (
            student_report(holdout, build_classifier(taxonomy, model_path))[0]
            if model_path.exists()
            else None
        )
        required = previous["overall"]["top3_agreement"] + 0.05 if previous else 0.0
        report = {
            "student": results,
            "training": student_report(training, classifier)[0],
            "tfidf_baseline": baseline,
            "previous_student": previous,
            "trials": trials,
            "failures": failures,
            # "initialization": diagnostic,
            "selected": selected["config"],
            "final_fit": final_fit,
            "rows_per_second": throughput,
            "required_top3": required,
            "promoted": results["overall"]["top3_agreement"] >= required,
            "rss_units": "bytes on macOS, KiB on Linux; per-process peak, not aggregate",
        }
        # rejected candidates never replace production artifacts
        if not report["promoted"]:
            atomic_json(directory / "student_evaluation.json", report)
            raise ValueError(
                "Student did not improve holdout top-3 by five percentage points; current files preserved"
            )
        candidate.replace(model_path)
        candidate.with_suffix(".json").replace(metadata_path)
        atomic_json(model_path.with_suffix(".metrics.json"), report)
        return report


def run_pipeline(max_cost=None, workers="auto"):
    """prepare the student when allowed, then classify all events"""
    if max_cost is not None:
        if not np.isfinite(max_cost) or max_cost <= 0:
            raise ValueError("Max cost must be finite and positive")
        print(f"Teacher budget: ${max_cost:.2f} total, including previous spending")
        sample_products(EVENTS_PATH, TEACHER_PATH)
        for stage in ("pilot", "label", "expand"):
            print(f"Starting: {stage}")
            label_products(TEACHER_PATH, stage, True, max_cost, STUDENT_PATH)
            if stage == "pilot":
                continue
            _, _, labels, _ = read_journal(TEACHER_PATH)
            signature = hashlib.sha256(
                json.dumps(
                    sorted((label["key"], label["label"]) for label in labels)
                ).encode()
            ).hexdigest()
            metadata = STUDENT_PATH.with_suffix(".json")
            if STUDENT_PATH.exists() and metadata.exists():
                if student_is_current(json.loads(metadata.read_text()), signature):
                    print("Student already matches saved labels")
                    continue
            rows = {
                row["key"]: row
                for row in pq.read_table(
                    TEACHER_PATH / "candidates.parquet"
                ).to_pylist()
            }
            splits = {rows[label["key"]]["split"] for label in labels}
            if splits == {"train", "holdout"}:
                print("Training student...")
                train_student(TEACHER_PATH, STUDENT_PATH)
            elif not STUDENT_PATH.exists():
                raise ValueError(
                    "Budget or candidates exhausted before obtaining training and holdout labels"
                )
    if not STUDENT_PATH.exists():
        raise ValueError(
            "No trained student; run with --max-cost AMOUNT to prepare one"
        )
    print("Classifying the entire dataset...")
    return classify_file(
        events=EVENTS_PATH,
        model_path=STUDENT_PATH,
        work_dir=WORK_PATH,
        batch_size=10000,
        workers=workers,
        cache_size=0,
        keep_checkpoints=False,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a local student and classify all products"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--train-only",
        action="store_true",
        help="train from saved labels locally, without API calls or classification",
    )
    mode.add_argument(
        "--max-cost",
        type=float,
        help="authorize the full workflow with this cumulative Jev budget in dollars",
    )
    parser.add_argument(
        "--workers", choices=["auto", "1", "2", "3", "4"], default="auto"
    )
    args = parser.parse_args()
    try:
        if args.train_only:
            report = train_student()
            print(json.dumps(report["student"]["overall"], indent=2))
        else:
            run_pipeline(args.max_cost, args.workers)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
