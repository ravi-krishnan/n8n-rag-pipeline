"""
Run this manually (or schedule it) BEFORE your n8n ingestion workflow —
it's a pre-processing step outside n8n, not a Code node inside it.

What it does:
  1. Scans data/docs for PDFs.
  2. Skips anything already flagged (__processed / __small / __error).
  3. For new files: counts pages.
       > threshold pages -> split into docs_processed/<name>__processed_partNNNN.pdf
                             then rename original -> <name>__processed.pdf
       <= threshold pages -> rename original -> <name>__small.pdf (no split needed)
  4. Detects content changes on already-flagged files via a content hash,
     so editing a file doesn't silently get skipped forever.
  5. Never leaves a half-done split behind: parts are written to a temp
     name and only promoted (and the original only renamed) once every
     part has been written successfully.
  6. Corrupted/unreadable files are flagged __error instead of crashing
     the whole run, so one bad file doesn't block everything else.

Usage:
    python process_docs.py --folder "data\\docs" --max-pages 200 --threshold 300
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from pypdf import PdfReader, PdfWriter

FLAG_TOKENS = ["__processed", "__small", "__error"]
STATE_FILE_NAME = ".process_docs_state.json"


def reserved_token_in_name(stem: str) -> bool:
    return any(tok in stem for tok in FLAG_TOKENS)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_state(folder: Path) -> dict:
    state_path = folder / STATE_FILE_NAME
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(folder: Path, state: dict):
    (folder / STATE_FILE_NAME).write_text(json.dumps(state, indent=2), encoding="utf-8")


def base_name(stem: str) -> str:
    """Strip a trailing flag token to recover the original doc's identity."""
    for tok in FLAG_TOKENS:
        if stem.endswith(tok):
            return stem[: -len(tok)]
    return stem


def split_pdf(path: Path, max_pages: int, out_dir: Path) -> list[Path]:
    """Write split parts to a temp-suffixed location first; return final part paths
    only after every part has been written, so a crash mid-split leaves nothing
    the scanner would mistake for a finished file."""
    reader = PdfReader(str(path))
    total = len(reader.pages)
    num_parts = (total + max_pages - 1) // max_pages

    tmp_dir = out_dir / f"._tmp_{path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_paths = []

    try:
        for part_idx in range(num_parts):
            start = part_idx * max_pages
            end = min(start + max_pages, total)
            writer = PdfWriter()
            for p in range(start, end):
                writer.add_page(reader.pages[p])
            tmp_path = tmp_dir / f"{path.stem}__processed_part{part_idx + 1:04d}.pdf"
            with open(tmp_path, "wb") as f:
                writer.write(f)
            tmp_paths.append((tmp_path, start + 1, end))

        # All parts succeeded — promote them to the real output folder.
        out_dir.mkdir(exist_ok=True)
        final_paths = []
        for tmp_path, start, end in tmp_paths:
            final_path = out_dir / tmp_path.name
            shutil.move(str(tmp_path), str(final_path))
            final_paths.append(final_path)
            print(f"    -> {final_path.name} (pages {start}-{end})")
        return final_paths
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def process_new_file(path: Path, max_pages: int, threshold: int, out_dir: Path, state: dict):
    stem = path.stem
    try:
        reader = PdfReader(str(path))
        n_pages = len(reader.pages)
    except Exception as e:
        error_path = path.parent / f"{stem}__error.pdf"
        shutil.move(str(path), str(error_path))
        print(f"  ERROR reading {path.name}: {e} -> flagged {error_path.name}")
        return

    doc_id = base_name(stem)

    if n_pages > threshold:
        print(f"  {path.name}: {n_pages} pages -> splitting into {out_dir.name}/")
        split_pdf(path, max_pages, out_dir)
        processed_path = path.parent / f"{stem}__processed.pdf"
        shutil.move(str(path), str(processed_path))
        state[doc_id] = {"hash": file_hash(processed_path), "status": "processed", "pages": n_pages}
        print(f"  Original flagged -> {processed_path.name}")
    else:
        small_path = path.parent / f"{stem}__small.pdf"
        shutil.move(str(path), str(small_path))
        state[doc_id] = {"hash": file_hash(small_path), "status": "small", "pages": n_pages}
        print(f"  {path.name}: {n_pages} pages -> flagged {small_path.name} (no split needed)")


def recheck_flagged_file(path: Path, state: dict, max_pages: int, threshold: int, out_dir: Path):
    """If a flagged file's content changed since last run, reprocess it."""
    stem = path.stem
    doc_id = base_name(stem)
    current_hash = file_hash(path)
    prior = state.get(doc_id)

    if prior is None:
        # Flagged on disk but not in our state (e.g. state file lost) — trust the flag, record it.
        state[doc_id] = {"hash": current_hash, "status": "processed" if "__processed" in stem else "small"}
        return

    if prior.get("hash") == current_hash:
        return  # unchanged, genuinely already handled

    print(f"  {path.name}: content changed since last run -> reprocessing")
    if "__processed" in stem and not stem.endswith("__error"):
        # Remove stale split parts for this doc before regenerating.
        for old_part in out_dir.glob(f"{doc_id}__processed_part*.pdf"):
            old_part.unlink()
            print(f"    removed stale part {old_part.name}")
    # Strip the flag and re-run as if it were new.
    clean_path = path.parent / f"{doc_id}.pdf"
    shutil.move(str(path), str(clean_path))
    process_new_file(clean_path, max_pages, threshold, out_dir, state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--max-pages", type=int, default=80)
    ap.add_argument("--threshold", type=int, default=300)
    args = ap.parse_args()

    folder = Path(args.folder)
    out_dir = folder / "docs_processed"
    state = load_state(folder)

    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {folder}")
        return

    for path in pdfs:
        stem = path.stem

        if stem.endswith("__error"):
            print(f"Skipping {path.name} (previously flagged __error — fix manually and rename to retry)")
            continue

        if stem.endswith("__processed") or stem.endswith("__small"):
            recheck_flagged_file(path, state, args.max_pages, args.threshold, out_dir)
            continue

        if reserved_token_in_name(stem):
            print(f"WARNING: {path.name} contains a reserved flag token but isn't a recognised flag state — skipping to avoid corrupting it. Rename it.")
            continue

        print(f"New file: {path.name}")
        process_new_file(path, args.max_pages, args.threshold, out_dir, state)

    save_state(folder, state)
    print("\nDone. n8n's ingestion workflow should now point its file selector at:")
    print(f"  - {folder}/*__small.pdf")
    print(f"  - {out_dir}/*__processed_part*.pdf")


if __name__ == "__main__":
    main()