"""One immutable directory per invocation, separate from reusable inference caches."""

from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
from uuid import uuid4

from ..config import save


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args],
            text=True,
            stderr=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[3],
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    versions = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "Pillow", "numpy", "pylatexenc", "tqdm"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def report(folder, item):
    lines = [
        f"# {item['id']}",
        "",
        f"阶段 {item['stage']} · 状态 {item['status']}",
        f"开始 {item['started']} · 耗时 {item.get('seconds', 0):.2f} 秒",
        f"Git `{item['commit']}` · 工作区改动 {item['dirty']}",
        "",
        "```bash",
        item["command"],
        "```",
        "",
    ]
    if item["tag"]:
        lines.extend([f"标签 `{item['tag']}`", ""])
    if "config_sha256" in item:
        lines.extend(
            [f"配置 [resolved.yaml](resolved.yaml) · SHA-256 `{item['config_sha256']}`", ""]
        )
    for key, dataset in item["datasets"].items():
        lines.extend(
            [
                f"## {key}",
                "",
                f"清单 `{dataset['manifest']}`",
                f"种子 {dataset['seed']} · 组抽样比例 {dataset['ratio']}",
                f"抽样前 {dataset['before']['groups']} 组 / {dataset['before']['rows']} 条，"
                f"实际 {dataset['selected']['groups']} 组 / {dataset['selected']['rows']} 条",
                "",
                f"各来源条数 `{json.dumps(dataset['selected']['sources'], ensure_ascii=False)}`",
                "",
            ]
        )
    for model, run in item.get("training_runs", {}).items():
        lines.extend(
            [
                f"模型 `{model}` 来自训练 `{run['experiment_id']}`，配置 SHA-256 `{run['config_sha256']}`",
                "",
            ]
        )
    if "last_metrics" in item:
        lines.extend(
            [
                "## 训练",
                "",
                f"有效样本累计 {item['used_examples']} 次，优化 {item['optimizer_steps']} 步",
                f"最后一次计算的指标 `{json.dumps(item['last_metrics'])}`",
                "",
            ]
        )
    if "error" in item:
        lines.extend(["## 运行错误", "", item["error"]])
    if (folder / "summary.md").exists():
        lines.extend(["## 指标", "", (folder / "summary.md").read_text(encoding="utf8")])
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


@contextmanager
def record_run(root, stage, tag=None):
    """Track successful, failed and interrupted attempts. Never collect environment variables."""
    start = datetime.now(timezone.utc)
    clock = time.monotonic()
    uid = start.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:10]
    folder = root / "experiments" / uid
    dirty = git("status", "--porcelain")
    folder.mkdir(parents=True)
    item = dict(
        id=uid,
        tag=tag,
        stage=stage,
        status="running",
        started=start.isoformat(),
        command=shlex.join([sys.executable, *sys.argv]),
        commit=git("rev-parse", "HEAD"),
        dirty=None if dirty is None else bool(dirty),
        versions=environment(),
        datasets={},
    )
    path = folder / "experiment.json"
    save(path, item)
    print(f"Experiment {path}", flush=True)
    try:
        yield item, folder
    except BaseException as exc:
        item.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    else:
        item["status"] = "completed"
    finally:
        item.update(
            finished=datetime.now(timezone.utc).isoformat(),
            seconds=round(time.monotonic() - clock, 3),
        )
        save(path, item)
        report(folder, item)
        overview = {
            key: item[key]
            for key in ("id", "tag", "stage", "status", "started", "finished", "seconds", "commit")
        }
        overview["config_sha256"] = item.get("config_sha256")
        overview["record"] = str(path.relative_to(root))
        with (root / "experiments.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(overview, ensure_ascii=False) + "\n")


def snapshot_config(item, folder, resolved, files):
    """Retain commented inputs and a standalone, fully expanded YAML for this invocation."""
    import yaml
    from ..config import digest

    # YAML aliases depend on object identity. Preserve insertion order for the "all" preset.
    class ResolvedDumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    originals = {}
    for idx, source in enumerate(dict.fromkeys(Path(p) for p in files if p)):
        target = folder / f"input_{idx}_{source.name}"
        target.write_bytes(source.read_bytes())
        originals[target.name] = dict(path=str(source.resolve()), sha256=digest(target))
    path = folder / "resolved.yaml"
    path.write_text(
        "# 已展开环境变量及命令行覆盖项。运行方式见同目录 report.md。\n"
        + yaml.dump(resolved, Dumper=ResolvedDumper, allow_unicode=True, sort_keys=False),
        encoding="utf8",
    )
    item.update(inputs=originals, config_sha256=digest(path), config_path=str(path.resolve()))
    save(folder / "experiment.json", item)


def provenance(item):
    return dict(
        experiment_id=item["id"],
        config_sha256=item["config_sha256"],
        config_path=item["config_path"],
    )
