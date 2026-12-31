"""Freeze verifiable ADS identities for new searches and independent evaluation."""

import argparse
import csv
import gzip
import io
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from ads.comparison import closed_loop_discovery as discovery
from ads.comparison import closed_loop_supply, curved_intake, lane_panels
from ads.comparison.highD import safety_stream
from ads.comparison.protocol import ADS, DOMAINS, sha256

COMPARISON = ADS / "dataset_comparison"
QUOTA = COMPARISON / "risk_quota"
OUTPUT = COMPARISON / "closed_loop/frozen_exclusions"
POOLS = ("quota_pool.csv", "natural_pool.csv")
POOL_SIZE = 7500
POOL_FIELDS = ("root_id", "root_sha256", "exogenous_sha256", "instance_id")
FIELDS = (
    *POOL_FIELDS,
    "physical_key",
    "reference_identity",
    "policy_stream",
    "instance",
    "root",
    "exogenous",
    "physical",
    "policy_stream_id",
)
RING_ALIASES = {
    "root": ("root_id", "root"),
    "physical": ("physical_key", "root_sha256", "physical"),
    "external": ("reference_identity", "exogenous_sha256", "exogenous"),
}
SEARCH = ADS / "rounD/flow_planner/search"
LEGACY = (
    *(SEARCH / "fresh" / str(i) / "identities.csv" for i in range(3)),
    SEARCH / "observed_routes/shared_roots_admission.csv",
    *(discovery.matching_search.root(d) / "reserved.csv.gz" for d in DOMAINS),
)


@dataclass
class Exclusions:
    by_field: dict[str, set[str]]
    all_ids: set[str]
    manifest: dict


IDENTITY_FILES = {
    "roots.json",
    "historical_exclusions.json",
    "keep_inventory.json",
    "materials.json",
    "sources.json",
    "selection.json",
    "roster.json",
    "anchors.json",
    "initialization_audit.json",
    "keep_candidates.json",
    "diagnostic_inputs.json",
    "student_replay_protocol.json",
    "contexts.json",
    "world_compatibility.json",
    "report.json",
    "recovery.json",
    "gifs.json",
}
IDENTITY_SUFFIXES = (
    "panel.json",
    "panels.json",
    "_identities.json",
    "_cohort.json",
    "_generated.json",
    "_anchors.json",
    "_actions.json",
)


def _paths():
    for base in [COMPARISON, *(ADS / d for d in DOMAINS)]:
        for path in sorted(base.rglob("*")):
            if OUTPUT in path.parents or not path.is_file():
                continue
            name = path.name
            if name.endswith((".csv", ".csv.gz")):
                if not name.startswith(("features", "feature_matrix", "embeddings")):
                    yield path
            elif base != COMPARISON and (
                name == "progress.pkl"
                or name in IDENTITY_FILES
                or name.endswith(IDENTITY_SUFFIXES)
                or path.match("supply/protocol.json")
                or path.match("draw_*.json")
                or path.match("inD_recorded_*.json")
            ):
                yield path


def _json_rows(value, domain):
    if isinstance(value, list):
        for item in value:
            yield from _json_rows(item, domain)
    elif isinstance(value, dict):
        # In highD training records "domain" can denote a cohort (keep, correction,
        # tail_generated, ...). Only a dataset label overrides the parent scope.
        if value.get("domain") in DOMAINS:
            domain = value["domain"]
        row = {
            k: v for k, v in value.items() if k in FIELDS and isinstance(v, (str, int))
        }
        if row:
            yield dict(row, domain=domain)
        for item in value.values():
            if isinstance(item, (list, dict)):
                yield from _json_rows(item, domain)


def _read(path):
    if path.name == "progress.pkl":
        rows = discovery.read_progress(path)["rows"]
        return pd.DataFrame(rows, columns=(*FIELDS, "domain")).dropna(axis=1, how="all")
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if path.name == "excluded_identities.json":
            return pd.DataFrame(
                {
                    field: pd.Series(data[key], dtype=str)
                    for key, field in curved_intake.ring.fresh_search.FIELDS.items()
                }
            )
        return pd.DataFrame(_json_rows(data, path.relative_to(ADS).parts[0]))
    # Probe only the header before letting pandas parse any data rows.
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf-8-sig"
    ) as f:
        columns = next(csv.reader(f), [])
    if not set(FIELDS).intersection(columns):
        return pd.DataFrame()
    usecols = set(FIELDS) | {"domain", "dataset"}
    if path.name == "guidance_coverage.csv":
        usecols.add("group")
    return pd.read_csv(
        path,
        dtype=str,
        usecols=usecols.intersection(columns),
        keep_default_na=False,
        low_memory=False,
    )


def _parts(path, table):
    if table.empty:
        return
    directory = path.relative_to(ADS).parts[0]
    domain = directory if directory in DOMAINS else None
    if domain is None:
        for d in DOMAINS:
            if path.parent.name == f"{d}_conditional_knots" or path.name.startswith(
                d + "_"
            ):
                domain = d
        # This pilot used the 448 exiD challenge identities.
        if path.name == "handback_pilot_outcomes.csv":
            domain = "exiD"
    if "domain" in table:
        labels = table.domain
    elif domain:
        yield domain, table
        return
    elif "dataset" in table:
        labels = table.dataset
    elif "group" in table:
        labels = table.group.replace({"carl": "highD", "diffusion_planner": "highD"})
    else:
        raise ValueError(f"Cannot attribute identities to a domain: {path}")
    for key, group in table.groupby(labels):
        if key in DOMAINS and domain in (None, key):
            yield key, group


def _values(series):
    return set(series.dropna().astype(str).str.strip()) - {"", "nan", "None", "<NA>"}


def _file_info(path):
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def _aggregate(paths):
    collected = {d: {k: set() for k in FIELDS} for d in DOMAINS}
    sources = {}
    for path in paths:
        contributions = {}
        for domain, part in _parts(path, _read(path)):
            counts = {}
            for key in set(part.columns).intersection(FIELDS):
                values = _values(part[key])
                if values:
                    collected[domain][key].update(values)
                    counts[key] = len(values)
            if counts:
                contributions[domain] = counts
        if contributions:
            sources[str(path)] = {**_file_info(path), "contributions": contributions}
    return collected, sources


def _coverage(collected):
    checks = {d: {} for d in DOMAINS}
    for name in POOLS:
        table = _read(QUOTA / name)
        if len(table) != len(DOMAINS) * POOL_SIZE:
            raise ValueError(f"{name}: unexpected pool size")
        for domain in DOMAINS:
            part = table[table.domain == domain]
            for key in POOL_FIELDS:
                values = _values(part[key])
                if (
                    len(part) != POOL_SIZE
                    or len(values) != POOL_SIZE
                    or not values <= collected[domain][key]
                ):
                    raise ValueError(f"{domain}/{name}: invalid or uncovered {key}")
            checks[domain][name] = {
                "rows": len(part),
                "covered": len(part),
                "missing": 0,
            }
    return checks


def _stats(fields, sources, domain):
    return {
        "source_count": sum(domain in src["contributions"] for src in sources.values()),
        "field_counts": {k: len(v) for k, v in fields.items()},
        "flat_count": len(set.union(*fields.values())),
    }


def _write(raw, fields):
    with gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5
    ) as gz, io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("field", "identity"))
        for key in sorted(fields):
            writer.writerows((key, v) for v in sorted(fields[key]))


def build(*, force=False):
    collected, sources = _aggregate(_paths())
    checks = _coverage(collected)
    manifest = {
        "sources": sources,
        "missing_legacy_sources": [str(p) for p in LEGACY if not p.is_file()],
        "domains": {},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        files = []
        for domain, fields in collected.items():
            path = Path(tmp) / f"{domain}_exclusions.csv.gz"
            with path.open("wb") as stream:
                _write(stream, fields)
            files.append(path)
            manifest["domains"][domain] = {
                **_stats(fields, sources, domain),
                **_file_info(path),
                "pools": checks[domain],
            }
        record = Path(tmp) / "manifest.json"
        record.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        files.append(record)
        # Check the entire set before publishing any file. Commit the manifest last.
        pending = []
        for path in files:
            dest = OUTPUT / path.name
            if dest.exists():
                if sha256(dest) == sha256(path):
                    continue
                if not force:
                    raise FileExistsError(f"{dest} differs; use --force to regenerate")
            pending.append((path, dest))
        for path, dest in pending:
            if force:
                path.replace(dest)
            else:
                dest.hardlink_to(path)
    return manifest


def _manifest():
    return json.loads((OUTPUT / "manifest.json").read_text(encoding="utf-8"))


def load_exclusions(domain):
    if domain not in DOMAINS:
        raise ValueError(domain)
    manifest = _manifest()
    info = manifest["domains"][domain]
    path = OUTPUT / f"{domain}_exclusions.csv.gz"
    if any(info[k] != v for k, v in _file_info(path).items()):
        raise ValueError(f"Frozen file mismatch: {path}")
    fields = {key: set() for key in FIELDS}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["field", "identity"]:
            raise ValueError(path)
        previous = ("", "")
        for key, value in reader:
            if key not in fields or not value or (key, value) <= previous:
                raise ValueError(f"Invalid or unsorted identity: {path}")
            fields[key].add(value)
            previous = (key, value)
    stats = _stats(fields, manifest["sources"], domain)
    if any(info[k] != v for k, v in stats.items()):
        raise ValueError(f"Frozen counts mismatch: {domain}")
    return Exclusions(fields, set.union(*fields.values()), manifest)


def verify():
    manifest = _manifest()
    paths = {str(p): p for p in _paths()}
    for name, info in manifest["sources"].items():
        if name not in paths or any(
            info[k] != v for k, v in _file_info(paths[name]).items()
        ):
            raise ValueError(f"Source mismatch: {name}")
    # Replay only the frozen roster. Later experiment outputs cannot change this freeze.
    collected, sources = _aggregate(paths[name] for name in manifest["sources"])
    if sources != manifest["sources"]:
        raise ValueError("Source contributions differ")
    for domain, checks in _coverage(collected).items():
        if (
            load_exclusions(domain).by_field != collected[domain]
            or manifest["domains"][domain]["pools"] != checks
        ):
            raise ValueError(f"Frozen exclusions differ: {domain}")
    return manifest


def overlaps(meta_or_row, exclusions):
    if hasattr(meta_or_row, "_asdict"):
        meta_or_row = meta_or_row._asdict()
    row = meta_or_row if hasattr(meta_or_row, "get") else vars(meta_or_row)
    return any(str(row.get(k)).strip() in exclusions.all_ids for k in FIELDS)


@contextmanager
def use_frozen_exclusions(domain):
    """Scope historical lookups to one domain in the current worker process."""
    frozen = load_exclusions(domain)
    fields = frozen.by_field
    ring = curved_intake.ring

    def exclusions(folder):
        return {
            k: set().union(*(fields[f] for f in RING_ALIASES[k]))
            for k in ring.fresh_search.FIELDS
        }

    def collect(domain, final):
        files = {
            p: s["sha256"]
            for p, s in frozen.manifest["sources"].items()
            if domain in s["contributions"]
        }
        return frozen.all_ids.copy(), files

    selected = domain

    def scoped(module, name, replacement):
        original = getattr(module, name)

        def lookup(domain, *args, **kwargs):
            if domain == selected:
                return replacement(domain, *args, **kwargs)
            return original(domain, *args, **kwargs)

        stack.enter_context(patch.object(module, name, lookup))

    with ExitStack() as stack:
        for module in (discovery, closed_loop_supply):
            scoped(
                module,
                "reservations",
                lambda domain: {"history": frozen.all_ids.copy()},
            )
        if domain == "rounD":
            stack.enter_context(patch.object(ring, "exclusions", exclusions))
        elif domain == "highD":
            stack.enter_context(
                patch.object(safety_stream, "history", frozen.all_ids.copy)
            )
        else:
            if domain == "exiD":
                stack.enter_context(
                    patch.object(curved_intake.lane, "history", frozen.all_ids.copy)
                )
            for module in (curved_intake, lane_panels):
                scoped(module, "collect", collect)
        yield frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify", "summary"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.force and args.action != "build":
        parser.error("--force is only valid for build")
    manifest = (
        build(force=args.force)
        if args.action == "build"
        else (verify() if args.action == "verify" else _manifest())
    )
    print(
        json.dumps(
            {k: manifest[k] for k in ("domains", "missing_legacy_sources")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
