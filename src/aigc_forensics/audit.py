from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from aigc_forensics.assets import AssetKind, RequiredAsset, load_required_assets


class AuditStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class AuditCheck:
    code: str
    subject: str
    status: AuditStatus
    message: str
    target_path: str


def audit_assets(root: Path, assets: list[RequiredAsset]) -> list[AuditCheck]:
    checks = []
    for asset in assets:
        target = root / asset.target_path
        exists = target.exists()
        if asset.kind == AssetKind.RUNTIME:
            continue
        checks.append(
            AuditCheck(
                code=f"{asset.kind.value}.present",
                subject=asset.asset_id,
                status=_presence_status(exists, asset.required),
                message="present" if exists else "missing",
                target_path=asset.target_path,
            )
        )
    return checks


def _presence_status(exists: bool, required: bool) -> AuditStatus:
    if exists:
        return AuditStatus.PASS
    return AuditStatus.FAIL if required else AuditStatus.WARN


def audit_runtime() -> list[AuditCheck]:
    checks = [
        AuditCheck(
            code="runtime.os",
            subject="linux-server",
            status=AuditStatus.PASS if platform.system() == "Linux" else AuditStatus.FAIL,
            message=platform.platform(),
            target_path="Linux",
        )
    ]
    try:
        import torch

        cuda = torch.cuda.is_available()
        checks.append(
            AuditCheck(
                code="runtime.cuda",
                subject="cuda",
                status=AuditStatus.PASS if cuda else AuditStatus.FAIL,
                message=f"torch={torch.__version__}, cuda={cuda}",
                target_path="CUDA",
            )
        )
        if cuda:
            memory_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            checks.append(
                AuditCheck(
                    code="runtime.vram",
                    subject="vram",
                    status=AuditStatus.PASS if memory_gib >= 32 else AuditStatus.FAIL,
                    message=f"{memory_gib:.2f} GiB",
                    target_path=">=32 GiB",
                )
            )
    except ImportError:
        checks.append(
            AuditCheck(
                code="runtime.cuda",
                subject="cuda",
                status=AuditStatus.FAIL,
                message="PyTorch not installed",
                target_path="torch",
            )
        )
    return checks


def write_audit_report(checks: list[AuditCheck], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = [
        {**asdict(check), "status": check.status.value}
        for check in checks
    ]
    (output_dir / "audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Phase 0 Asset Audit",
        "",
        "| Status | Check | Subject | Path | Result |",
        "| --- | --- | --- | --- | --- |",
    ]
    for check in checks:
        lines.append(
            f"| {check.status.value.upper()} | `{check.code}` | `{check.subject}` | "
            f"`{check.target_path}` | {check.message} |"
        )
    (output_dir / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--assets", type=Path, default=Path("config/assets.required.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/phase-0"))
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    assets_path = args.assets if args.assets.is_absolute() else root / args.assets
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    checks = audit_assets(root, load_required_assets(assets_path))
    if not args.skip_runtime:
        checks.extend(audit_runtime())
    write_audit_report(checks, output_dir)
    fails = sum(check.status == AuditStatus.FAIL for check in checks)
    warns = sum(check.status == AuditStatus.WARN for check in checks)
    passes = sum(check.status == AuditStatus.PASS for check in checks)
    print(f"Audit complete: {passes} pass, {warns} warn, {fails} fail")
    return 1 if args.strict and fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
