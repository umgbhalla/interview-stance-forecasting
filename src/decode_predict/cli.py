import csv
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.parquet as pq
import typer
import yaml

from .fixtures import fixtures
from .ingest import frozen_ingest, ingest
from .split import freeze

main = typer.Typer()
main.command()(fixtures)


@main.callback()
def cli():
    pass


@main.command()
def run(subject: Annotated[Path, typer.Option()], publish: bool = False):
    cfg = yaml.safe_load(subject.read_text())
    slug = cfg["subject"]
    root = Path("data/raw") / slug
    out = Path("data/derived") / slug
    out.mkdir(exist_ok=True, parents=True)
    if cfg.get("split_sha256"):
        manifest, rows, split, digest = frozen_ingest(root, out, cfg)
    else:
        manifest, rows = ingest(root, cfg)
        split, digest = freeze(manifest, out / "splits.json")
    print(digest, len(split["train"]), len(split["held_out"]), len(rows))
    pq.write_table(pa.Table.from_pylist(rows), root / "episodes.parquet")
    with (out / "manifest.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=manifest[0])
        w.writeheader()
        w.writerows(manifest)
    allowed = ["manifest.csv", "splits.json"]
    if cfg.get("split_receipt") and cfg.get("split_sha256") == digest:
        from .report import train_report
        from .transform.pipeline import transform

        failures = transform(cfg, root, out, split, manifest, rows)
        train_report(
            cfg, root, out, split, manifest, failures, Path("runs") / slug / "report"
        )
        # Explicit allowlist excludes legacy prediction artifacts in reused directories.
        allowed.extend(
            f"{prefix}{name}.parquet"
            for prefix in ("", "publisher/")
            for name in ("t1", "t2", "t3", "t4", "topic_axes")
        )
    if publish:
        from huggingface_hub import HfApi

        api = HfApi()
        if not api.dataset_info(cfg["dataset"]).private:
            raise ValueError("Private dataset required")
        print(
            api.upload_folder(
                folder_path=out,
                path_in_repo=slug,
                repo_id=cfg["dataset"],
                repo_type="dataset",
                allow_patterns=allowed,
            )
        )


@main.command("report")
def report_command(output: Path = Path("report")):
    """Build the synthetic M6 report from dp fixtures."""
    from .report import demo

    demo(output)


@main.command("host-features")
def host_features(subject: Annotated[Path, typer.Option()]):
    """Tag screened masked host questions and embed them with BGE."""
    from .host_features import build
    from .host_report import check_host_file

    check_host_file(subject)
    build(subject)


@main.command("host-report")
def host_report(
    subject: Annotated[Path, typer.Option()],
    output: Path = Path("runs/host-report"),
    checkpoint: Path = Path("runs/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"),
):
    """Run offline nested evaluation on the prepared training questions."""
    from .host_report import build_report

    build_report(subject, output, checkpoint=checkpoint)
