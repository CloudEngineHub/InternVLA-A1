"""Build meta/episodes_language.jsonl: per-episode instruction pool + cleaned subtask segments.

One line per episode::

    {"episode_index": 0, "instructions": ["Retrieve a cookie from the shelf ...", "Pickup items in the supermarket"],
     "action_config": [{"start_frame": 35, "end_frame": 266, "action_text": "Retrieve from the shelf",
                        "scene_caption": "..."}]}

Instruction candidates, in order (deduplicated, empty / ``__UNKNOWN__`` dropped):
  1. jsonl ``detailed_task_instruction``
  2. jsonl ``tasks`` (text after `` | `` dropped; ``;``-joined subtask plans dropped)
  3. episode ``tasks`` from meta/episodes/*.parquet, unless the source disables it (SOURCE_RULES)
  4. ``--overrides`` yaml {dataset_rel_path: instruction}, only for episodes still empty
``instructions: []`` means render no Task; ``null`` means keep the per-frame parquet task (hy_umi multi-task episodes).
Segments keep only action_text (+ scene_caption when annotated); ABC / A1 third-person verbs become imperative.
Memory is not stored: the loader derives it as the previous segment's action_text.

Dry run (default) prints a report and writes nothing; ``--write`` writes the sidecar next to each meta dir.

    python util_scripts/build_episode_language.py --datasets @list.txt --report_json report.json
    python util_scripts/build_episode_language.py --datasets @list.txt --write
"""

import argparse
import collections
import glob
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SIDECAR_FILENAME = "episodes_language.jsonl"
ANNOTATION_FILENAMES = ("episodes_detailed_task.jsonl", "episodes_detailed_task_v1.jsonl")
UNKNOWN_TASKS = {"", "__UNKNOWN__"}

# Keyed by a path prefix under the data root; the longest matching prefix applies.
SOURCE_RULES = {
    "InternVLA-real/arx_acone": {"parquet_tasks": False},  # collection names such as `Bag`, `task2`, `sanzhedie`
    "galaxea": {"parquet_tasks": False},  # per-frame `中文@English` subtasks + `qualified`
    "ABC-130k": {"parquet_task_split": ": ", "third_person": True},  # `pack the student bag: <subtask>`
    "InternData-A1": {"third_person": True},
    # task_index is per frame: ~40% of episodes carry several segment-level Chinese instructions in order.
    "hy_umi": {"frame_level_tasks": True},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", required=True, help="dataset dirs, or @file with one dir per line")
    p.add_argument("--data_root", default="data")
    p.add_argument("--overrides", default="", help="yaml {dataset_rel_path: instruction}")
    p.add_argument("--write", action="store_true")
    p.add_argument("--report_json", default="")
    p.add_argument("--overrides_template", default="", help="write a yaml stub for datasets with uninstructed episodes")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-2B")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def expand_datasets(items: list[str]) -> list[str]:
    out = []
    for item in items:
        if item.startswith("@"):
            out += [line.strip() for line in open(item[1:]) if line.strip()]
        else:
            out.append(item)
    return sorted(set(d.rstrip("/").removesuffix("/meta") for d in out))


def norm_key(text: str) -> str:
    return text.strip().rstrip(".").strip().lower()


def is_joined_plan(text: str, action_keys: set[str]) -> bool:
    """Half or more of the ``;`` pieces are this episode's subtasks; a single piece must be one exactly."""
    pieces = [norm_key(p) for p in text.split(";") if p.strip()]
    if not pieces:
        return False
    return sum(p in action_keys for p in pieces) * 2 >= len(pieces) and (len(pieces) > 1 or pieces[0] in action_keys)


def to_imperative(word: str) -> str:
    """`Picks`→`Pick`, `Pushes`→`Push`, `Carries`→`Carry`; anything else unchanged."""
    if not word.endswith("s") or word.endswith("ss") or len(word) < 4:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if re.search(r"(ch|sh|ss|x|z|o)es$", word):
        return word[:-2]
    return word[:-1]


def read_episode_tasks(meta: Path) -> tuple[dict[int, list[str]], dict[int, int]]:
    tasks, lengths = {}, {}
    for f in sorted(glob.glob(str(meta / "episodes" / "*" / "*.parquet"))):
        df = pd.read_parquet(f, columns=["episode_index", "tasks", "dataset_from_index", "dataset_to_index"])
        for ep, ts, a, b in zip(df["episode_index"], df["tasks"], df["dataset_from_index"], df["dataset_to_index"]):
            tasks[int(ep)] = [str(t) for t in ts]
            lengths[int(ep)] = int(b) - int(a)
    return tasks, lengths


def read_annotations(meta: Path) -> tuple[str, dict[int, dict]]:
    for name in ANNOTATION_FILENAMES:
        path = meta / name
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                return name, {int(o["episode_index"]): o for o in map(json.loads, filter(str.strip, f))}
    return "", {}


def build_dataset(dataset: str, data_root: Path, overrides: dict[str, str]) -> dict:
    meta = Path(dataset) / "meta"
    rel = os.path.relpath(dataset, data_root)
    source = Path(rel).parts[0]
    prefixes = [key for key in SOURCE_RULES if rel == key or rel.startswith(key + "/")]
    rules = SOURCE_RULES[max(prefixes, key=len)] if prefixes else {}
    stats = collections.Counter()
    log = collections.defaultdict(list)
    episode_tasks, episode_lengths = read_episode_tasks(meta)
    annotation_file, annotations = read_annotations(meta)

    episodes = []
    for ep in sorted(set(episode_tasks) | set(annotations)):
        ann = annotations.get(ep, {})
        segments = []
        for s in sorted(ann.get("action_config") or [], key=lambda s: int(s["start_frame"])):
            text = (s.get("action_text") or "").strip()
            if not text:
                stats["seg_empty_text"] += 1
                continue
            if int(s["end_frame"]) <= int(s["start_frame"]):
                stats["seg_nonpositive"] += 1
                continue
            seg = {"start_frame": int(s["start_frame"]), "end_frame": int(s["end_frame"]), "action_text": text}
            if (s.get("scene_caption") or "").strip():
                seg["scene_caption"] = s["scene_caption"].strip()
            segments.append(seg)
        stats["seg_overlap"] += sum(a["end_frame"] > b["start_frame"] for a, b in zip(segments, segments[1:]))
        action_keys = {norm_key(s["action_text"]) for s in segments}

        candidates = list(ann.get("detailed_task_instruction") or [])
        for t in ann.get("tasks") or []:
            t = str(t).split(" | ")[0]
            if is_joined_plan(t, action_keys):
                stats["drop_joined_plan"] += 1
                log["joined_plan"].append(t)
            else:
                candidates.append(t)
        if rules.get("frame_level_tasks") and len(set(episode_tasks.get(ep, []))) > 1:
            stats["keep_frame_task"] += 1
            candidates = None
        elif rules.get("parquet_tasks", True):
            parquet = [t.split(" | ")[0] for t in episode_tasks.get(ep, [])]
            if split := rules.get("parquet_task_split"):
                parquet = [t.split(split)[0] for t in parquet]
                if len({norm_key(t) for t in parquet}) > 1:
                    stats["parquet_prefix_mismatch"] += 1
                    log["parquet_prefix_mismatch"].append(" || ".join(sorted(set(parquet))))
            candidates += parquet
        if candidates is not None and all(str(c).strip() in UNKNOWN_TASKS for c in candidates) and rel in overrides:
            candidates.append(overrides[rel])
            stats["override_used"] += 1

        instructions, seen = ([], set()) if candidates is not None else (None, set())
        for c in candidates or []:
            c = " ".join(str(c).split())
            if c in UNKNOWN_TASKS or norm_key(c) in seen:
                continue
            seen.add(norm_key(c))
            instructions.append(c)
            if norm_key(c) in action_keys:
                stats["leak_exact"] += 1
                log["leak_exact"].append(c)
            if ";" in c:
                log["kept_semicolon"].append(c)
        episodes.append({"episode_index": ep, "instructions": instructions, "action_config": segments,
                         "_length": episode_lengths.get(ep) or ann.get("length"), "_annotated": ep in annotations})
    log["parquet_raw"] = sorted({t for ts in episode_tasks.values() for t in ts})
    return {"dataset": dataset, "rel": rel, "source": source, "annotation_file": annotation_file,
            "third_person": rules.get("third_person", False), "episodes": episodes, "stats": stats, "log": log}


def canonicalize_third_person(results: list[dict]) -> dict[str, collections.Counter]:
    """Rewrite the first word of ABC / A1 action_text to its base form and drop the trailing period."""
    imperative_vocab = collections.Counter()
    for r in results:
        if not r["third_person"]:
            for ep in r["episodes"]:
                imperative_vocab.update(s["action_text"].split()[0].lower() for s in ep["action_config"])
    mapping = collections.defaultdict(collections.Counter)
    for r in results:
        if not r["third_person"]:
            continue
        for ep in r["episodes"]:
            for s in ep["action_config"]:
                first, *rest = s["action_text"].split()
                base = to_imperative(first)
                mapping[first][base] += 1
                s["action_text"] = " ".join([base, *rest]).rstrip(".").strip()
    return {"mapping": mapping, "imperative_vocab": imperative_vocab}


def percentiles(values: list[int]) -> str:
    if not values:
        return "-"
    a = np.asarray(values)
    return f"n={len(a)} mean={a.mean():.1f} p50={np.percentile(a, 50):.0f} p95={np.percentile(a, 95):.0f} " \
           f"p99={np.percentile(a, 99):.0f} max={a.max()}"


def report(results: list[dict], verbs: dict, tokenizer_name: str, seed: int) -> dict:
    rng = random.Random(seed)
    by_source = collections.defaultdict(list)
    for r in results:
        by_source[r["source"]].append(r)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_name)
    except Exception as e:  # noqa: BLE001 - report still useful without token counts
        print(f"[WARN] tokenizer unavailable ({e}); token lengths skipped")
        tok = None

    def n_tokens(texts: list[str]) -> list[int]:
        if tok is None or not texts:
            return []
        return [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]

    summary = {}
    for source, rs in sorted(by_source.items()):
        eps = [ep for r in rs for ep in r["episodes"]]
        segs = [s for ep in eps for s in ep["action_config"]]
        stats = sum((r["stats"] for r in rs), collections.Counter())
        cover = [sum(s["end_frame"] - s["start_frame"] for s in ep["action_config"]) / ep["_length"]
                 for ep in eps if ep["_length"] and ep["action_config"]]

        def sample(xs: list, k: int = 20000) -> list:
            return rng.sample(xs, min(k, len(xs)))

        instr = [i for ep in eps for i in ep["instructions"] or []]
        scenes = [s["scene_caption"] for s in segs if "scene_caption" in s]
        s = {
            "datasets": len(rs),
            "annotation_files": dict(collections.Counter(r["annotation_file"] or "<none>" for r in rs)),
            "episodes": len(eps),
            "episodes_annotated": sum(ep["_annotated"] for ep in eps),
            "episodes_with_segments": sum(bool(ep["action_config"]) for ep in eps),
            "episodes_no_instruction": sum(ep["instructions"] == [] for ep in eps),
            "episodes_keep_frame_task": sum(ep["instructions"] is None for ep in eps),
            "instructions_per_episode": round(len(instr) / max(len(eps), 1), 2),
            "segments": len(segs),
            "segments_with_scene": len(scenes),
            "segment_coverage_mean": round(float(np.mean(cover)), 3) if cover else None,
            "stats": dict(stats),
            "tokens_instruction": percentiles(n_tokens(sample(instr))),
            "tokens_subtask": percentiles(n_tokens(sample([s["action_text"] for s in segs]))),
            "tokens_scene": percentiles(n_tokens(sample(scenes))),
            "no_instruction_datasets": sorted(
                {r["rel"] for r in rs for ep in r["episodes"] if ep["instructions"] == []}
            ),
            "examples": [],
        }
        for r in rng.sample(rs, min(3, len(rs))):
            if r["episodes"]:
                ep = rng.choice(r["episodes"])
                s["examples"].append({"dataset": r["rel"], "episode_index": ep["episode_index"],
                                      "instructions": ep["instructions"], "action_config": ep["action_config"][:3]})
        for key in ("joined_plan", "kept_semicolon", "parquet_prefix_mismatch", "leak_exact"):
            items = sorted({x for r in rs for x in r["log"][key]})
            s[f"log_{key}"] = {"count": len(items), "examples": rng.sample(items, min(5, len(items)))}
        summary[source] = s

    vocab = verbs["imperative_vocab"]
    verb_table = {first: {"base": bases.most_common(1)[0][0], "count": sum(bases.values()),
                          "base_seen_elsewhere": bases.most_common(1)[0][0].lower() in vocab}
                  for first, bases in sorted(verbs["mapping"].items(), key=lambda kv: -sum(kv[1].values()))}
    return {"sources": summary, "third_person_verbs": verb_table}


def print_report(rep: dict) -> None:
    for source, s in rep["sources"].items():
        print(f"\n######## {source}")
        for k, v in s.items():
            if k in ("examples", "no_instruction_datasets") or k.startswith("log_"):
                continue
            print(f"  {k}: {v}")
        nd = s["no_instruction_datasets"]
        print(f"  no_instruction_datasets ({len(nd)}):")
        for d in nd:
            print(f"      {d}")
        for k in (k for k in s if k.startswith("log_")):
            print(f"  {k}: {s[k]['count']}")
            for x in s[k]["examples"]:
                print(f"      - {x[:220]}")
        for ex in s["examples"]:
            print(f"  EX {ex['dataset']} ep{ex['episode_index']}")
            print(f"      instructions: {json.dumps(ex['instructions'], ensure_ascii=False)[:600]}")
            for seg in ex["action_config"]:
                print(f"      seg: {json.dumps(seg, ensure_ascii=False)[:400]}")
    print("\n######## third-person verbs (ABC / A1 first words)")
    for first, v in list(rep["third_person_verbs"].items())[:80]:
        flag = "" if v["base_seen_elsewhere"] or v["base"] == first else "   <-- base not seen in other sources"
        print(f"  {first:>14} -> {v['base']:<14} x{v['count']}{flag}")


def write_overrides_template(results: list[dict], path: str) -> None:
    """One entry per dataset with uninstructed episodes; the value is a guess from the directory name."""
    lines = ["# dataset_rel_path: instruction  (used only for episodes left without any instruction)"]
    for r in sorted(results, key=lambda r: r["rel"]):
        missing = sum(ep["instructions"] == [] for ep in r["episodes"])
        if not missing:
            continue
        parquet = r["log"]["parquet_raw"][:4]
        lines.append(f"\n# {missing}/{len(r['episodes'])} episodes uninstructed; parquet tasks: {parquet}")
        for plan in r["log"]["joined_plan"][:1]:
            lines.append(f"# e.g. plan: {plan[:300]}")
        guess = Path(r["rel"]).parts[2].replace("_", " ").replace("-", " ")
        lines.append(f"{json.dumps(r['rel'])}: {json.dumps(guess[:1].upper() + guess[1:])}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_sidecar(r: dict) -> None:
    path = Path(r["dataset"]) / "meta" / SIDECAR_FILENAME
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for ep in r["episodes"]:
            row = {k: v for k, v in ep.items() if not k.startswith("_")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    args = parse_args()
    datasets = expand_datasets(args.datasets)
    overrides = (yaml.safe_load(open(args.overrides)) or {}) if args.overrides else {}
    data_root = Path(args.data_root)
    print(f"{len(datasets)} datasets", flush=True)

    def run(d):
        try:
            return build_dataset(d, data_root, overrides)
        except Exception as e:  # noqa: BLE001 - surfaced in the summary, never silently skipped
            return {"dataset": d, "error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, datasets))
    errors = [r for r in results if "error" in r]
    results = [r for r in results if "error" not in r]
    verbs = canonicalize_third_person(results)
    rep = report(results, verbs, args.tokenizer, args.seed)
    print_report(rep)
    if errors:
        print(f"\n######## ERRORS ({len(errors)})")
        for r in errors:
            print(f"  {r['dataset']}: {r['error']}")
    if args.report_json:
        rep["errors"] = errors
        Path(args.report_json).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    if args.overrides_template:
        write_overrides_template(results, args.overrides_template)
    if args.write:
        if errors:
            raise SystemExit("refusing to write with load errors")
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(write_sidecar, results))
        print(f"wrote {SIDECAR_FILENAME} for {len(results)} datasets")


if __name__ == "__main__":
    main()
