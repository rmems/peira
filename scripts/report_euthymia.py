#!/usr/bin/env python3
"""Compare archived fictional Euthymia runs offline."""

import argparse
import errno
import os
import stat
import sys
from itertools import combinations
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory, mkdtemp

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from peira.benchmarks.euthymia_report import load_comparison  # noqa: E402
from peira.jsonio import write_json  # noqa: E402

_PENDING = ".euthymia-comparison.pending"


class _PublicationPending(OSError):
    """A reservation already existed when this writer tried to acquire it."""


class _RecoveryRequired(OSError):
    """This writer could not roll back or release its own reservation."""


def _rating(mean: float | None, denominator: int) -> str:
    return f"{mean:.3f} ({denominator})" if mean is not None else "— (0)"


def _markdown(report: dict) -> str:
    lines = [
        "# Euthymia comparison · fictional fixtures",
        "",
        f"- Suite SHA-256 `{report['suite_sha256']}`",
        f"- Decoding SHA-256 `{report['decoding_sha256']}`",
        f"- Scorers {', '.join(report['scorer_ids'])}",
        f"- Review {report['evidence_schema_version']}, rubric {report['rubric_version']}, "
        f"contract {report['contract_version']} at `{report['source_revision']}`",
        f"- Minimum pass rate {report['min_pass_rate']}",
        "",
        "Descriptive means only. Statistical verdicts are indeterminate because "
        "no paired inference was supplied. A critical failure on either arm vetoes the pair.",
    ]
    for role, arm in report["arms"].items():
        lines.extend(_arm_lines(role, arm))
    for kind, pair in report["pairs"].items():
        lines.extend(_pair_lines(kind, pair))
    return "\n".join(lines) + "\n"


def _arm_lines(role: str, arm: dict) -> list[str]:
    classes = ", ".join(
        f"{name} ({count})" for name, count in arm["critical_failure_classes"].items()
    )
    return [
        "",
        f"## {role}",
        "",
        f"- Artifact SHA-256 `{arm['artifact_sha256']}` at `{arm['revision']}`",
        f"- Mean across ratings (n) {_rating(arm['rating_mean'], arm['rating_denominator'])}",
        f"- Passed tasks {arm['passed_tasks']}/{arm['denominator']}, "
        f"missing responses {arm['missing_responses']}, run passed {arm['passed']}",
        f"- Critical failures {arm['critical_failure_count']}, classes {classes or 'none'}",
    ]


def _pair_lines(kind: str, pair: dict) -> list[str]:
    left, right = kind.split("_vs_")
    vetoes = ", ".join(pair["critical_veto_arms"])
    lines = [
        "",
        f"## {left} vs {right}",
        "",
        f"**Gate {pair['gate']}** · Critical veto arms {vetoes or 'none'} · "
        f"Statistical verdict {pair['statistical_verdict']}",
        "",
        "Mixed gains and losses." if pair["mixed"] else "Changes by competency",
        "",
        f"| Competency | {left} mean (n) | {right} mean (n) | Change |",
        "| --- | ---: | ---: | --- |",
    ]
    for name, row in pair["competencies"].items():
        lines.append(
            f"| {name} | {_rating(**row[left])} | {_rating(**row[right])} | {row['change']} |"
        )
    if example := pair["worst_regression_example"]:
        lines.extend(["", f'> "{example}"'])
    return lines


def _require_distinct_paths(*paths: Path) -> None:
    for left, right in combinations(paths, 2):
        if left.resolve() == right.resolve():
            raise ValueError("report paths must be distinct")
        if left.exists() and right.exists() and left.samefile(right):
            raise ValueError("report files must be distinct")


_ACCESS_ACL = "system.posix_acl_access"


class _AccessUnverified(OSError):
    """The filesystem's access policy cannot safely be reproduced."""


def _require_no_darwin_acl(path: Path, info: os.stat_result) -> None:
    # Darwin stores extended ACLs outside Linux's xattr namespace. Refuse
    # extended grants or denies rather than attempting to translate them.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    get_acl = libc.acl_get_file
    get_acl.argtypes = [ctypes.c_char_p, ctypes.c_int]
    get_acl.restype = ctypes.c_void_p
    libc.acl_free.argtypes = [ctypes.c_void_p]
    ctypes.set_errno(0)
    acl = get_acl(os.fsencode(path), 0x100)  # ACL_TYPE_EXTENDED in Darwin sys/acl.h
    if acl:
        libc.acl_free(acl)
        raise _AccessUnverified
    # filesec_get_property reports ENOENT for an absent FILESEC_ACL.
    # The same errno can mean a missing path, so confirm the inode.
    if ctypes.get_errno() != errno.ENOENT or not os.path.samestat(info, path.stat()):
        raise _AccessUnverified


def _read_acl(path: Path, info: os.stat_result) -> bytes | None:
    if sys.platform == "darwin":
        _require_no_darwin_acl(path, info)
        return None
    if sys.platform != "linux":
        raise _AccessUnverified
    try:
        return os.getxattr(path, _ACCESS_ACL)
    except OSError as exc:
        # ENOTSUP only describes the client interface. A server ACL can
        # still apply even if listxattr() returns no visible attributes.
        if exc.errno == errno.ENODATA:
            return None
        raise


def _access_policy(path: Path) -> tuple[int, int, int, bytes | None]:
    info = path.stat()
    try:
        acl = _read_acl(path, info)
    except (AttributeError, ImportError, OSError) as exc:
        raise _AccessUnverified from exc
    # The group bits can describe an ACL mask instead of the owning group.
    return info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode), acl


def _preserve_access(source: Path, staged: Path, *, rollback: bool = False) -> None:
    uid, gid, mode, acl = _access_policy(source)
    if not rollback:
        mode &= 0o777
    owner, group, _, inherited = _access_policy(staged)
    if owner != uid:
        raise PermissionError("Report owner differs")
    if group != gid:
        os.chown(staged, -1, gid)
    if acl != inherited:
        if acl is None:
            os.removexattr(staged, _ACCESS_ACL)
        else:
            os.setxattr(staged, _ACCESS_ACL, acl)
    staged.chmod(mode)
    if _access_policy(staged) != (uid, gid, mode, acl):
        raise PermissionError("Cannot preserve report access")


def _windows_access(path: Path) -> bytes:
    """Read the self-relative security descriptor without changing privileges."""
    try:
        import ctypes
        from ctypes import wintypes

        read = ctypes.WinDLL("advapi32", use_last_error=True).GetFileSecurityW
    except (AttributeError, ImportError, OSError) as exc:
        raise _AccessUnverified from exc

    # Owner, group, DACL, integrity label, resource attributes, scope,
    # process trust label and access filter. No privileged audit query.
    flags = 0x07 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100
    size = wintypes.DWORD()
    read(str(path), flags, None, 0, ctypes.byref(size))
    if ctypes.get_last_error() != 122 or not size.value:  # ERROR_INSUFFICIENT_BUFFER
        raise _AccessUnverified
    buffer = ctypes.create_string_buffer(size.value)
    if not read(str(path), flags, buffer, len(buffer), ctypes.byref(size)):
        raise _AccessUnverified
    return buffer.raw[: size.value]


def _check_windows_access(path: Path, previous: Path, *, prepare: bool = False) -> None:
    # Windows replace installs the staged file's permissions. Check both
    # empty files before copying any data into a possibly broader ACL.
    policy = _windows_access(path)
    replacement = previous.parent / path.name
    for staged in (previous, replacement):
        if prepare:
            staged.touch(exist_ok=False)
        if _windows_access(staged) != policy:
            raise _AccessUnverified


def _backup_report(path: Path, previous: Path) -> None:
    if os.name == "nt":
        _check_windows_access(path, previous, prepare=True)
    elif os.name == "posix":
        try:
            # A rollback link works even when the old report is write-only.
            previous.hardlink_to(path)
            return
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EMLINK):
                raise
    copy2(path, previous)
    if os.name == "posix":
        # A copied rollback file also needs the original access policy.
        _preserve_access(path, previous, rollback=True)


def _plan_backups(staging: Path, outputs: tuple[Path, Path]) -> dict[Path, Path]:
    """Validate both originals before starting any backup work."""
    backups = {}
    for path in outputs:
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("report destination must be a regular file")
        # EFS encryption is independent of the Windows security descriptor.
        if os.name == "nt" and info.st_file_attributes & stat.FILE_ATTRIBUTE_ENCRYPTED:
            raise _AccessUnverified
        backups[path] = staging / f"previous-{path.name}"
    return backups


def _stage_pair(report: dict, staging: Path, outputs: tuple[Path, Path]) -> None:
    backups = _plan_backups(staging, outputs)
    for path, previous in backups.items():
        _backup_report(path, previous)
    json_path, markdown_path = outputs
    write_json(staging / json_path.name, report, newline="\n")
    (staging / markdown_path.name).write_text(
        _markdown(report), encoding="utf-8", newline="\n"
    )
    for path, previous in backups.items():
        if os.name == "nt":
            _check_windows_access(path, previous)
        elif os.name == "posix":
            _preserve_access(previous, staging / path.name)


def _restore_pair(staging: Path, outputs: tuple[Path, Path]) -> None:
    for path in outputs:
        # A signal can arrive after replace() but before the next Python line.
        # The staged name disappears exactly when the replacement succeeds.
        if (staging / path.name).exists():
            continue
        previous = staging / f"previous-{path.name}"
        if previous.exists():
            previous.replace(path)
        else:
            path.unlink(missing_ok=True)


def _reserve(claim: Path, pending: Path) -> None:
    if pending.exists():
        raise _PublicationPending
    try:
        claim.rename(pending)
    except OSError as exc:
        # Another writer can win the race between the check and rename.
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
            raise _PublicationPending from exc
        raise


def _write_pair(report: dict, json_path: Path, markdown_path: Path) -> None:
    outputs = (json_path, markdown_path)
    pending = json_path.parent / _PENDING
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=json_path.parent) as workspace:
        claim = Path(workspace) / "claim"
        # A nonempty directory cannot be replaced by a competing rename.
        claim.mkdir()
        staging = pending / Path(mkdtemp(dir=claim)).name
        installing = False
        try:
            _reserve(claim, pending)
            _stage_pair(report, staging, outputs)
            installing = True
            for path in outputs:
                (staging / path.name).replace(path)
            installing = False
        finally:
            try:
                if installing:
                    _restore_pair(staging, outputs)
                # The private name disappears only if this writer acquired
                # the reservation, even if interrupted as rename returned.
                if not claim.exists():
                    pending.rename(claim)
            except OSError as exc:
                raise _RecoveryRequired from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    json_path = args.output_dir / "euthymia-comparison.json"
    markdown_path = args.output_dir / "euthymia-comparison.md"
    try:
        _require_distinct_paths(args.input, json_path, markdown_path)
    except (ValueError, OSError):
        print("Cannot validate Euthymia report paths.", file=sys.stderr)
        return 1
    try:
        if not args.input.is_file():
            raise ValueError("archive must be a regular file")
        report = load_comparison(args.input)
    except (ValueError, OSError):
        print("Cannot read or validate Euthymia archive.", file=sys.stderr)
        return 1
    try:
        _write_pair(report, json_path, markdown_path)
    except _AccessUnverified:
        print(
            "Cannot verify existing report access. Use an empty private --output-dir.",
            file=sys.stderr,
        )
        return 1
    except _PublicationPending:
        print(
            f"Publication pending. Retry after the writer finishes or inspect "
            f"{_PENDING} for recovery if no writer is active.",
            file=sys.stderr,
        )
        return 1
    except _RecoveryRequired:
        print(
            f"Recovery required. Inspect {_PENDING} before retrying.", file=sys.stderr
        )
        return 1
    except (ValueError, OSError):
        print("Cannot write Euthymia comparison.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
