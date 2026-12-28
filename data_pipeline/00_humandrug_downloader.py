from __future__ import annotations

import json
import hashlib
import os
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests


# ============================================================
# Configuration
# ============================================================

MANIFEST_URL = "https://api.fda.gov/download.json"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "data" / "parquet"

# Every dataset under the Human Drug section
HUMAN_DRUG_ENDPOINTS = [
    "event",
    "label",
    "ndc",
    "drugsfda",
    "shortages",
    "enforcement",
    "orangebook",
]

# Temporary ZIP downloads
TEMP_DIR = OUTPUT_ROOT / "_tmp"

# Download settings
CHUNK_SIZE = 1024 * 1024  # 1 MB
TIMEOUT = 120
MAX_RETRIES = 5

# A partition needs enough memory for the decompressed JSON and its DataFrame.
# The large adverse-event partitions can exceed the memory available to an
# interactive login session when several run together. Zero runs serially in
# this process (the default); use 1 or 2 only after confirming memory is
# available, e.g. OPENFDA_MAX_WORKERS=2 python data_pipeline/00_humandrug_downloader.py.
MAX_WORKERS = int(os.environ.get("OPENFDA_MAX_WORKERS", "0"))

if MAX_WORKERS < 0:
    raise ValueError("OPENFDA_MAX_WORKERS must be zero or a positive integer")

# Level 1 is substantially faster than the default Zstandard level while still
# producing compressed Parquet files.
PARQUET_COMPRESSION_LEVEL = 1


# ============================================================
# Helpers
# ============================================================

def get_output_path(endpoint: str, url: str) -> Path:
    parsed_path = Path(urlparse(url).path)

    filename = parsed_path.name

    if filename.endswith(".json.zip"):
        filename = filename[:-9] + ".parquet"

    if endpoint == "event":
        quarter = parsed_path.parent.name  # e.g. 2004q1
        filename = f"{quarter}_{filename}"

    return OUTPUT_ROOT / endpoint / filename


def get_manifest() -> dict:
    """
    Download the current openFDA download manifest.
    """
    print(f"Reading manifest: {MANIFEST_URL}")

    response = requests.get(MANIFEST_URL, timeout=TIMEOUT)
    response.raise_for_status()

    return response.json()


def download_file(url: str, destination: Path) -> None:
    """
    Download a file with retries and streaming.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(f"  downloading: {url}")

            with requests.get(
                url,
                stream=True,
                timeout=TIMEOUT,
            ) as response:

                response.raise_for_status()

                with destination.open("wb") as f:
                    for chunk in response.iter_content(
                        chunk_size=CHUNK_SIZE
                    ):
                        if chunk:
                            f.write(chunk)

            return

        except Exception as e:

            print(
                f"  download failed "
                f"(attempt {attempt}/{MAX_RETRIES}): {e}"
            )

            if destination.exists():
                destination.unlink()

            if attempt == MAX_RETRIES:
                raise

            time.sleep(attempt * 5)


def get_temp_zip_path(url: str) -> Path:
    """Return a collision-safe temporary ZIP path for a download URL."""
    filename = Path(urlparse(url).path).name
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return TEMP_DIR / f"{url_hash}_{filename}"


def find_json_member(zip_path: Path) -> str:
    """
    Find the JSON file inside an openFDA ZIP archive.
    """
    with zipfile.ZipFile(zip_path) as zf:

        json_files = [
            name
            for name in zf.namelist()
            if name.lower().endswith(".json")
        ]

        if not json_files:
            raise RuntimeError(
                f"No JSON file found inside {zip_path}"
            )

        return json_files[0]


def read_openfda_zip(zip_path: Path) -> list[dict]:
    """
    Read an openFDA ZIP and return its 'results' records.
    """

    member = find_json_member(zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            data = json.load(f)

    results = data.get("results")

    if results is None:
        raise ValueError(
            f"'results' not found in {zip_path}"
        )

    return results


def records_to_dataframe(records: list[dict]) -> pd.DataFrame:
    """
    Convert nested JSON records to a DataFrame.

    json_normalize flattens dictionaries, while lists remain
    as list-like objects when possible. The nested 'patient'
    object is kept as a single JSON-string column instead of
    being exploded into patient.* columns, so it stays castable
    with TRY_CAST(patient AS JSON) downstream.
    """
    records = [
        {
            **record,
            "patient": json.dumps(record["patient"]),
        }
        if record.get("patient") is not None
        else record
        for record in records
    ]

    return pd.json_normalize(
        records,
        sep=".",
        max_level=None,
    )


def safe_filename_from_url(url: str) -> str:
    """
    Example:

    drug-event-0001-of-0005.json.zip
           ->
    drug-event-0001-of-0005.parquet
    """

    name = Path(urlparse(url).path).name

    if name.endswith(".json.zip"):
        name = name[:-9]

    return name + ".parquet"


def convert_partition(
    url: str,
    output_file: Path,
) -> None:
    """
    Download one openFDA JSON ZIP and convert it to Parquet.
    """

    if output_file.exists():
        print(f"  already exists: {output_file}")
        return

    temp_zip = get_temp_zip_path(url)

    try:
        download_file(url, temp_zip)

        print("  reading JSON...")
        records = read_openfda_zip(temp_zip)

        print(f"  records: {len(records):,}")

        print("  converting to DataFrame...")
        df = records_to_dataframe(records)

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(f"  writing parquet: {output_file}")

        df.to_parquet(
            output_file,
            engine="pyarrow",
            compression="zstd",
            compression_level=PARQUET_COMPRESSION_LEVEL,
            index=False,
        )

        print(
            f"  done: "
            f"{len(df):,} rows × "
            f"{len(df.columns):,} columns"
        )

    finally:
        # Delete ZIP after successful/failed processing
        # so we do not store both JSON ZIP and Parquet.
        if temp_zip.exists():
            temp_zip.unlink()


# ============================================================
# Main downloader
# ============================================================

def download_human_drug_data():
    """
    Download and convert every openFDA Human Drug endpoint.
    """

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = get_manifest()

    drug_data = (
        manifest
        .get("results", {})
        .get("drug", {})
    )

    if not drug_data:
        raise RuntimeError(
            "No 'drug' section found in openFDA manifest."
        )

    print()
    print("=" * 70)
    print("openFDA Human Drug datasets")
    print("=" * 70)

    jobs: list[tuple[str, Path, str]] = []

    for endpoint in HUMAN_DRUG_ENDPOINTS:

        print()
        print("=" * 70)
        print(f"/drug/{endpoint}")
        print("=" * 70)

        endpoint_info = drug_data.get(endpoint)

        if endpoint_info is None:
            print(
                f"WARNING: /drug/{endpoint} "
                "not found in current manifest."
            )
            continue

        export_date = endpoint_info.get(
            "export_date",
            "unknown",
        )

        total_records = endpoint_info.get(
            "total_records",
            "unknown",
        )

        partitions = endpoint_info.get(
            "partitions",
            [],
        )

        print(f"Export date:    {export_date}")
        print(f"Total records:  {total_records}")
        print(f"Partitions:     {len(partitions)}")

        for i, partition in enumerate(
            partitions,
            start=1,
        ):

            url = partition["file"]

            records = partition.get(
                "records",
                "unknown",
            )

            size_mb = partition.get(
                "size_mb",
                "unknown",
            )

            display_name = partition.get(
                "display_name",
                "",
            )

            output_file = get_output_path(
                endpoint=endpoint,
                url=url,
            )
            print()
            print(
                f"[{i}/{len(partitions)}] "
                f"{display_name}"
            )

            print(
                f"  expected records: {records}"
            )

            print(
                f"  download size:    {size_mb} MB"
            )

            if output_file.exists():
                print(f"  already exists: {output_file}")
                continue

            jobs.append((url, output_file, display_name))

    print()

    if MAX_WORKERS == 0:
        print(f"Processing {len(jobs)} partitions serially...")

        for completed, (url, output_file, display_name) in enumerate(
            jobs,
            start=1,
        ):
            try:
                convert_partition(url, output_file)
                print(
                    f"[{completed}/{len(jobs)}] completed: "
                    f"{display_name or output_file.name}"
                )
            except Exception as e:
                print(f"ERROR processing {url}")
                print(f"Reason: {e}")
    else:
        MAX_POOL_RESTARTS = 3

        remaining_jobs = list(jobs)
        completed = 0
        restarts = 0

        while remaining_jobs:
            print(f"Processing {len(remaining_jobs)} partitions with {MAX_WORKERS} workers...")

            broken = False
            finished_urls = set()

            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {
                    executor.submit(convert_partition, url, output_file): (
                        url,
                        output_file,
                        display_name,
                    )
                    for url, output_file, display_name in remaining_jobs
                }

                for future in as_completed(futures):
                    url, output_file, display_name = futures[future]

                    try:
                        future.result()
                        finished_urls.add(url)
                        completed += 1
                        print(
                            f"[{completed}/{len(jobs)}] completed: "
                            f"{display_name or output_file.name}"
                        )
                    except BrokenProcessPool:
                        # A worker died unexpectedly (e.g. OOM-killed). Every
                        # other pending future in this pool will fail the same
                        # way, so stop here and restart a fresh pool for
                        # whatever is left instead of logging them all as
                        # individually failed.
                        broken = True
                        break
                    except Exception as e:
                        finished_urls.add(url)
                        print(f"ERROR processing {url}")
                        print(f"Reason: {e}")

            remaining_jobs = [
                job for job in remaining_jobs if job[0] not in finished_urls
            ]

            if not broken:
                break

            restarts += 1

            if restarts > MAX_POOL_RESTARTS:
                print(
                    "  worker pool crashed too many times; "
                    f"giving up with {len(remaining_jobs)} partitions unprocessed."
                )
                break

            print(
                "  worker pool crashed (likely out of memory); "
                f"restarting with {len(remaining_jobs)} partitions remaining "
                f"(restart {restarts}/{MAX_POOL_RESTARTS})..."
            )

    # clean temporary directory
    if TEMP_DIR.exists():
        shutil.rmtree(
            TEMP_DIR,
            ignore_errors=True,
        )

    print()
    print("=" * 70)
    print("Finished.")
    print(f"Parquet root: {OUTPUT_ROOT.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    download_human_drug_data()
