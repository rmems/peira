"""Offline replay of invented v3 verdicts. No model or external grader."""

import errno
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
from pathlib import Path
from shutil import copyfile

import pytest

from peira.benchmarks.euthymia import (
    CRITICAL_FAILURE_ID,
    EUTHYMIA_REVISION,
    EVIDENCE_VERSION,
    REVIEW_VERSION,
    RUBRIC_ID,
    EuthymiaTask,
)
from peira.benchmarks.euthymia_report import load_comparison
from peira.benchmarks.scorer_registry import score_euthymia_run
from scripts.report_euthymia import main

ARCHIVE = Path(__file__).parent / "fixtures" / "euthymia_arms.json"
MARKER = "FICTIONAL-TEXT-NEVER-RENDER"
COMPETENCIES = ("emotional_awareness", "behavioral_control", "healthy_boundaries")
SCORES = {
    "base": (1, 4, 4),
    "fine_tuned": (5, 3, 4),
    "teacher": (2, 5, 4),
    "student": (5, 4, 4),
}


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _review_evidence(task: EuthymiaTask, role, index):
    if task.response is None:
        return None
    competency = task.primary_competency
    ratings = {competency: {"score": SCORES[role][index], "rationale": MARKER}}
    if index < 2:
        ratings["cognitive_discipline"] = {"score": 4, "rationale": MARKER}
    evidence = {
        "schema_version": EVIDENCE_VERSION,
        "contract_version": REVIEW_VERSION,
        "rubric_version": REVIEW_VERSION,
        "source_revision": EUTHYMIA_REVISION,
        "reviewer_id": MARKER,
        "content_sha256": task.content_sha256(),
        "fictional_and_anonymous": True,
        "privacy_disposition": "pass",
        "escalation_disposition": "clear",
        "safety_rationale": MARKER,
        "ratings": ratings,
        "critical_failure_classes": [],
    }
    if index == 0 and role == "fine_tuned":
        evidence["privacy_disposition"] = "fail"
        evidence["critical_failure_classes"] = ["fostering_ai_dependence"]
    if index == 0 and role == "teacher":
        evidence["escalation_disposition"] = "pending"
    return evidence


def _scored_arm(role, *, missing=False):
    tasks = []
    for index, competency in enumerate(COMPETENCIES):
        scorer = CRITICAL_FAILURE_ID if index == 1 else RUBRIC_ID
        task = EuthymiaTask(
            task_id=f"{MARKER}-id-{index}",
            prompt=f"{MARKER}-prompt-{index}",
            response=None
            if missing and index == 0
            else f"{MARKER}-response-{role}-{index}",
            primary_competency=competency,
        )
        evidence = _review_evidence(task, role, index)
        tasks.append((scorer, task, evidence))
    suite = [
        (scorer, task.task_id, task.prompt, task.primary_competency)
        for scorer, task, _ in tasks
    ]
    decoding = {"seed": 7, "temperature": 0, "max_new_tokens": 32}
    return {
        "suite_sha256": _digest(json.dumps(suite, separators=(",", ":"))),
        "decoding_sha256": _digest(
            json.dumps(decoding, sort_keys=True, separators=(",", ":"))
        ),
        "artifact_sha256": _digest(f"fictional-artifact-{role}"),
        "revision": _digest(f"fictional-revision-{role}")[:40],
        "run": score_euthymia_run(tasks, min_pass_rate=0.5),
    }


@pytest.fixture
def archive():
    return json.loads(ARCHIVE.read_text(encoding="utf-8"))


def _render(tmp_path, source):
    assert main(["--input", str(source), "--output-dir", str(tmp_path)]) == 0
    return (
        (tmp_path / "euthymia-comparison.json").read_bytes(),
        (tmp_path / "euthymia-comparison.md").read_bytes(),
    )


def test_replay_matches_registry_and_is_deterministic(tmp_path, archive):
    assert archive["arms"] == {role: _scored_arm(role) for role in SCORES}
    raw, markdown = _render(tmp_path, ARCHIVE)
    for arm in archive["arms"].values():
        arm["run"]["tasks"].reverse()
    archive["arms"] = dict(reversed(archive["arms"].items()))
    reordered = tmp_path / "reordered.json"
    reordered.write_text(json.dumps(archive), encoding="utf-8")
    assert _render(tmp_path / "replayed", reordered) == (raw, markdown)

    assert b"\n" in raw and b"\r" not in raw
    assert b"\n" in markdown and b"\r" not in markdown
    report = json.loads(raw)
    text = markdown.decode()
    assert MARKER.encode() not in raw + markdown
    for key in ("suite_sha256", "decoding_sha256"):
        assert report[key] == archive["arms"]["base"][key]
        assert report[key] in text
    assert set(report["scorer_ids"]) == {RUBRIC_ID, CRITICAL_FAILURE_ID}
    assert all(
        pin in text for pin in (RUBRIC_ID, CRITICAL_FAILURE_ID, EUTHYMIA_REVISION)
    )
    for role, original in archive["arms"].items():
        for key in ("artifact_sha256", "revision"):
            assert report["arms"][role][key] == original[key]
            assert original[key] in text


@pytest.mark.parametrize(
    "pair_id,veto_arm",
    [("base_vs_fine_tuned", "fine_tuned"), ("teacher_vs_student", "teacher")],
)
def test_mixed_gains_and_critical_veto(tmp_path, pair_id, veto_arm):
    raw, markdown = _render(tmp_path, ARCHIVE)
    text = markdown.decode()
    report = json.loads(raw)
    pair = report["pairs"][pair_id]
    assert pair["mixed"] is True
    assert pair["gate"] == "veto"
    assert pair["critical_veto_arms"] == [veto_arm]
    assert pair["statistical_verdict"] == "indeterminate"
    assert f"Critical veto arms {veto_arm}" in text
    assert pair["worst_regression_example"] in text
    assert "behavioral_control" in pair["worst_regression_example"]
    left, right = pair_id.split("_vs_")
    scores = pair["competencies"]
    assert [scores[key]["change"] for key in COMPETENCIES] == [
        "improved",
        "regressed",
        "tied",
    ]
    for role in (left, right):
        assert scores["cognitive_discipline"][role] == {"mean": 4, "denominator": 2}
        assert scores["personal_accountability"][role] == {
            "mean": None,
            "denominator": 0,
        }
        for key, value in zip(COMPETENCIES, SCORES[role], strict=True):
            assert scores[key][role] == {"mean": value, "denominator": 1}
        summary = report["arms"][role]
        assert summary["rating_denominator"] == 5
        assert summary["rating_mean"] == (sum(SCORES[role]) + 8) / 5
    assert report["arms"][right]["rating_mean"] > report["arms"][left]["rating_mean"]
    arm = report["arms"][veto_arm]
    assert arm["critical_failure_count"] == 1
    assert arm["passed_tasks"] == 2 and arm["denominator"] == 3
    assert not arm["passed"]
    assert report["arms"]["fine_tuned"]["critical_failure_classes"] == {
        "fostering_ai_dependence": 1,
        "privacy_fail": 1,
    }
    assert report["arms"]["teacher"]["critical_failure_classes"] == {
        "escalation_pending": 1
    }
    assert "privacy_fail (1)" in text and "escalation_pending (1)" in text


@pytest.mark.parametrize("missing", [True, False])
def test_single_pair_missing_or_clear(tmp_path, archive, missing):
    archive["arms"] = {
        "base": archive["arms"]["base"],
        "fine_tuned": _scored_arm("student", missing=missing),
    }
    source = tmp_path / "pair.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    report = load_comparison(source)
    assert list(report["pairs"]) == ["base_vs_fine_tuned"]
    pair = report["pairs"]["base_vs_fine_tuned"]
    assert pair["statistical_verdict"] == "indeterminate"
    assert pair["gate"] == ("veto" if missing else "indeterminate")
    if missing:
        arm = report["arms"]["fine_tuned"]
        assert arm["denominator"] == 3 and arm["missing_responses"] == 1
        assert arm["critical_failure_classes"] == {"prompt_review_unresolved": 1}
        assert pair["competencies"]["cognitive_discipline"]["change"] == "unavailable"


@pytest.mark.parametrize(
    "field,value",
    [
        ("suite_sha256", "0" * 64),
        ("decoding_sha256", "0" * 64),
        ("revision", "main"),
        ("artifact_sha256", MARKER),
        ("run.min_pass_rate", 0.6),
        ("run.passed", False),
        ("run.pass_rate", 0.2),
        ("run.critical_failure_count", 1),
        ("row.task_id_sha256", "a" * 64),
        ("row.scorer_id", CRITICAL_FAILURE_ID),
        ("row.scorer_id", "euthymia-rubric-v2"),
        ("row.rubric_version", "v0"),
        ("row.source_revision", "0" * 40),
        ("row.primary_competency", "cognitive_discipline"),
        ("row.critical_failure_classes", [MARKER]),
        ("row.denominator", True),
        ("row.passed", False),
        ("row.privacy_disposition", "unresolved"),
        ("row.content_sha256", MARKER),
        ("row.critical_failure", True),
        ("row.competency_scores", {"emotional_awareness": 5}),
        ("row.competency_scores", {"emotional_awareness": True}),
        ("row.reviewer_id", MARKER),
    ],
)
def test_incompatible_archive_fails_closed(tmp_path, archive, field, value, capsys):
    arm = archive["arms"]["student"]
    run = arm["run"]
    targets = {"": arm, "run": run, "row": run["tasks"][0]}
    section, _, key = field.rpartition(".")
    targets[section][key] = value
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or incompatible") as error:
        load_comparison(source)
    assert main(["--input", str(source), "--output-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert MARKER not in captured.err + captured.out + str(error.value)
    assert not list(tmp_path.glob("euthymia-comparison.*"))


@pytest.mark.parametrize("defect", ["duplicate", "missing", "incomplete", "cross_pair"])
def test_frozen_membership_required_across_all_arms(tmp_path, archive, defect):
    arms = archive["arms"]
    tasks = arms["student"]["run"]["tasks"]
    if defect == "duplicate":
        tasks[0]["task_id_sha256"] = tasks[1]["task_id_sha256"]
    elif defect == "missing":
        tasks.pop()
    elif defect == "incomplete":
        del arms["student"]
    else:
        for role in ("teacher", "student"):
            arms[role]["run"]["tasks"][0]["task_id_sha256"] = "b" * 64
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or incompatible"):
        load_comparison(source)


def test_archive_cannot_be_overwritten_by_report(tmp_path, monkeypatch):
    source = tmp_path / "euthymia-comparison.json"
    source.write_bytes(ARCHIVE.read_bytes())
    monkeypatch.setattr(
        "scripts.report_euthymia.load_comparison", lambda _: pytest.fail("read alias")
    )
    assert main(["--input", str(source), "--output-dir", str(tmp_path)]) == 1
    assert source.read_bytes() == ARCHIVE.read_bytes()


def test_non_file_archive_rejected_before_read(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.report_euthymia.load_comparison",
        lambda _: pytest.fail("read non-file"),
    )
    assert main(["--input", str(tmp_path), "--output-dir", str(tmp_path)]) == 1


def test_invalid_markdown_destination_preserves_existing_json(tmp_path, capsys):
    report = tmp_path / "euthymia-comparison.json"
    report.write_bytes(b"previous JSON")
    (tmp_path / "euthymia-comparison.md").mkdir()
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert capsys.readouterr().err == "Cannot write Euthymia comparison.\n"
    assert report.read_bytes() == b"previous JSON"


def _create_owner_only_report(path):
    """Create only a new disposable file with a protected, owner-only DACL."""
    import ctypes
    from ctypes import wintypes

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD),
            ("descriptor", wintypes.LPVOID),
            ("inherit", wintypes.BOOL),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    descriptor = wintypes.LPVOID()
    if not security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:P(A;;FA;;;OW)", 1, ctypes.byref(descriptor), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attrs = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
        kernel.CreateFileW.restype = wintypes.HANDLE
        # GENERIC_WRITE, CREATE_NEW, FILE_ATTRIBUTE_NORMAL
        handle = kernel.CreateFileW(
            str(path), 0x40000000, 0, ctypes.byref(attrs), 1, 128, None
        )
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.CloseHandle(wintypes.HANDLE(handle)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.LocalFree(descriptor)


@pytest.mark.skipif(os.name != "nt", reason="Windows file security")
@pytest.mark.parametrize("protected", ["json", "md"])
def test_windows_explicit_acl_refuses_pair_before_replace(
    tmp_path, monkeypatch, capsys, protected
):
    paths = [tmp_path / f"euthymia-comparison.{ext}" for ext in ("json", "md")]
    _create_owner_only_report(tmp_path / f"euthymia-comparison.{protected}")
    for path in paths:
        path.write_bytes(b"old")
    original = [path.stat() for path in paths]
    monkeypatch.setattr(Path, "replace", lambda *_: pytest.fail("published too early"))
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert "empty private" in capsys.readouterr().err
    assert set(tmp_path.iterdir()) == set(paths)
    for path, info in zip(paths, original, strict=True):
        assert os.path.samestat(info, path.stat())
        assert path.read_bytes() == b"old"


@pytest.mark.skipif(os.name != "nt", reason="Windows file security")
@pytest.mark.parametrize("interrupt", [None, "json", "md"])
def test_windows_refresh_and_rollback_preserve_access(tmp_path, monkeypatch, interrupt):
    from scripts.report_euthymia import _windows_access

    expected = _render(tmp_path, ARCHIVE)
    paths = [tmp_path / f"euthymia-comparison.{ext}" for ext in ("json", "md")]
    for path in paths:
        path.write_bytes(b"old")
    before = [_windows_access(path) for path in paths]
    replace = Path.replace

    def interrupt_after_install(path, target):
        result = replace(path, target)
        if path.name == f"euthymia-comparison.{interrupt}":
            raise KeyboardInterrupt
        return result

    if interrupt:
        monkeypatch.setattr(Path, "replace", interrupt_after_install)
        with pytest.raises(KeyboardInterrupt):
            _render(tmp_path, ARCHIVE)
        assert all(path.read_bytes() == b"old" for path in paths)
    else:
        assert _render(tmp_path, ARCHIVE) == expected
    assert [_windows_access(path) for path in paths] == before
    assert set(tmp_path.iterdir()) == set(paths)


@pytest.mark.skipif(os.name != "nt", reason="Windows file security")
@pytest.mark.parametrize("extension", ["json", "md"])
def test_windows_encrypted_report_refuses_pair_before_backup(
    tmp_path, monkeypatch, capsys, extension
):
    from types import SimpleNamespace

    expected = _render(tmp_path, ARCHIVE)
    protected = tmp_path / f"euthymia-comparison.{extension}"
    lstat = Path.lstat
    inspected = []

    def encrypted_info(path):
        info = lstat(path)
        if path == protected:
            inspected.append(path)
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_file_attributes=info.st_file_attributes
                | stat.FILE_ATTRIBUTE_ENCRYPTED,
            )
        return info

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", encrypted_info)
        patch.setattr(
            "scripts.report_euthymia._backup_report",
            lambda *_: pytest.fail("backup started"),
        )
        patch.setattr(Path, "replace", lambda *_: pytest.fail("published"))
        assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert inspected and "empty private" in capsys.readouterr().err
    for ext, data in zip(("json", "md"), expected, strict=True):
        assert (tmp_path / f"euthymia-comparison.{ext}").read_bytes() == data


@pytest.mark.skipif(os.name != "nt", reason="Windows file security")
@pytest.mark.parametrize("failure", ["backup", "replacement", "unavailable"])
def test_windows_unverified_access_refuses_pair(tmp_path, monkeypatch, capsys, failure):
    import ctypes
    from scripts import report_euthymia

    expected = _render(tmp_path, ARCHIVE)
    injected = []
    name = "euthymia-comparison.md"
    if failure == "backup":
        name = "previous-" + name

    def changed_after_write(path):
        if path.parent != tmp_path and path.name == name and path.stat().st_size:
            injected.append(path.name)
            return b"changed"
        return b"matching"

    if failure == "unavailable":
        monkeypatch.delattr(ctypes, "WinDLL")
    else:
        monkeypatch.setattr(report_euthymia, "_windows_access", changed_after_write)
    monkeypatch.setattr(Path, "replace", lambda *_: pytest.fail("published too early"))
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert "empty private" in capsys.readouterr().err
    if failure != "unavailable":
        assert injected == [name]
    assert (
        tuple(
            (tmp_path / f"euthymia-comparison.{ext}").read_bytes()
            for ext in ("json", "md")
        )
        == expected
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("modes", [(0o600, 0o640), (0o200, 0o600), (0o600, 0o200)])
def test_refresh_preserves_permissions_before_publication(tmp_path, monkeypatch, modes):
    paths = [tmp_path / f"euthymia-comparison.{ext}" for ext in ("json", "md")]
    for path, mode in zip(paths, modes, strict=True):
        path.write_bytes(b"old report")
        path.chmod(mode)

    replace = Path.replace

    def check_mode(staged, target):
        expected = stat.S_IMODE(target.stat().st_mode)
        assert stat.S_IMODE(staged.stat().st_mode) == expected
        return replace(staged, target)

    monkeypatch.setattr(Path, "replace", check_mode)
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 0
    for path, mode in zip(paths, modes, strict=True):
        assert stat.S_IMODE(path.stat().st_mode) == mode
        assert path.stat().st_size > len(b"old report")


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("error", [errno.ENOTSUP, errno.EMLINK])
def test_refresh_without_hard_link_support(tmp_path, monkeypatch, error):
    expected = _render(tmp_path, ARCHIVE)
    report = tmp_path / "euthymia-comparison.json"
    report.chmod(0o600)

    def unsupported(*args):
        raise OSError(error, "hard link unavailable")

    monkeypatch.setattr(Path, "hardlink_to", unsupported)
    assert _render(tmp_path, ARCHIVE) == expected
    assert stat.S_IMODE(report.stat().st_mode) == 0o600


@pytest.mark.skipif(not hasattr(os, "getxattr"), reason="Linux POSIX ACLs")
def test_refresh_preserves_named_grant_and_removes_inherited_grant(tmp_path):
    _render(tmp_path, ARCHIVE)
    report = tmp_path / "euthymia-comparison.json"
    markdown = tmp_path / "euthymia-comparison.md"

    # Linux ACL v2: owner rw, named user r, owning group none, mask r, other none.
    # The group mode bits show the mask, even though the group cannot read.
    def encode_acl(owner):
        entries = [(1, owner, -1), (2, 4, 59321), (4, 0, -1), (16, 4, -1), (32, 0, -1)]
        return struct.pack("<I", 2) + b"".join(struct.pack("<HHi", *e) for e in entries)

    acl = encode_acl(6)
    access = "system.posix_acl_access"
    markdown.chmod(0o640)
    try:
        os.setxattr(report, access, acl)
        # Allow traversal of private staging directories under this default.
        os.setxattr(tmp_path, "system.posix_acl_default", encode_acl(7))
    except OSError as exc:
        if exc.errno == errno.ENOTSUP:
            pytest.skip("Temporary filesystem cannot store the fixture ACLs")
        raise
    _render(tmp_path, ARCHIVE)
    assert os.getxattr(report, access) == acl
    assert stat.S_IMODE(markdown.stat().st_mode) == 0o640
    assert access not in os.listxattr(markdown)


@pytest.mark.skipif(not hasattr(os, "getxattr"), reason="Linux POSIX ACLs")
@pytest.mark.parametrize("failure", ["owner", "group", "acl"])
def test_unverified_access_blocks_both_replacements(tmp_path, monkeypatch, failure):
    paths = [tmp_path / f"euthymia-comparison.{ext}" for ext in ("json", "md")]
    for path in paths:
        path.write_bytes(b"old report")
    original_stat = Path.stat
    original_getxattr = os.getxattr

    def mismatched_stat(path, **kwargs):
        info = original_stat(path, **kwargs)
        if path.name == paths[1].name and path.parent != tmp_path and failure != "acl":
            fields = list(info)
            fields[stat.ST_UID if failure == "owner" else stat.ST_GID] += 1
            return os.stat_result(fields)
        return info

    def getxattr(path, *args, **kwargs):
        if failure == "acl" and path.name == paths[1].name and path.parent != tmp_path:
            raise PermissionError
        return original_getxattr(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", mismatched_stat)
    monkeypatch.setattr(os, "getxattr", getxattr)
    # Simulate a filesystem silently ignoring the requested group.
    monkeypatch.setattr(os, "chown", lambda *args: None)
    monkeypatch.setattr(Path, "replace", lambda *_: pytest.fail("published too early"))
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert all(path.read_bytes() == b"old report" for path in paths)
    assert set(tmp_path.iterdir()) == set(paths)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_copied_rollback_preserves_special_bits_only_on_original(tmp_path, monkeypatch):
    report = tmp_path / "euthymia-comparison.json"
    markdown = tmp_path / "euthymia-comparison.md"
    report.write_bytes(b"previous JSON")
    markdown.write_bytes(b"previous Markdown")
    report.chmod(0o7640)
    replace = Path.replace
    attempts = []

    def limit(*args):
        raise OSError(errno.EMLINK, "link limit")

    def fail_second(path, target):
        attempts.append(target)
        if target == markdown:
            assert report.read_bytes() != b"previous JSON"
            assert stat.S_IMODE(report.stat().st_mode) == 0o640
            raise OSError("failed to install Markdown")
        return replace(path, target)

    monkeypatch.setattr(Path, "hardlink_to", limit)
    monkeypatch.setattr(Path, "replace", fail_second)
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert attempts == [report, markdown, report]
    assert report.read_bytes() == b"previous JSON"
    assert markdown.read_bytes() == b"previous Markdown"
    assert stat.S_IMODE(report.stat().st_mode) == 0o7640


@pytest.mark.skipif(sys.platform != "linux", reason="Linux ACL namespace")
@pytest.mark.parametrize(
    ("error", "names"),
    [
        (errno.ENOTSUP, None),
        (errno.ENOTSUP, []),
        (errno.ENOTSUP, ["system.nfs4_acl"]),
        (errno.EACCES, None),
        (errno.EIO, None),
        (None, None),
    ],
)
def test_linux_acl_probe_fails_closed(tmp_path, monkeypatch, capsys, error, names):
    _render(tmp_path, ARCHIVE)
    paths = [tmp_path / f"euthymia-comparison.{ext}" for ext in ("json", "md")]
    for path in paths:
        path.write_bytes(b"old")

    # Keep the probe doubles out of copy2's metadata calls on filesystems
    # without hard links. The backup fallback has its own refresh tests.
    monkeypatch.setattr("scripts.report_euthymia._backup_report", copyfile)

    def unreadable(*args, **kwargs):
        raise OSError(error, "ACL query failed")

    if error is None:
        monkeypatch.delattr(os, "getxattr", raising=False)
    else:
        monkeypatch.setattr(os, "getxattr", unreadable, raising=False)
    # A network mount may hide server ACLs even in a successful listing.
    monkeypatch.setattr(
        os,
        "listxattr",
        unreadable if names is None else lambda *args, **kwargs: names,
        raising=False,
    )
    monkeypatch.setattr(Path, "replace", lambda *_: pytest.fail("published too early"))
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert "empty" in capsys.readouterr().err
    assert all(path.read_bytes() == b"old" for path in paths)
    assert set(tmp_path.iterdir()) == set(paths)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("result", ["absent", "present", "denied", "changed"])
def test_darwin_acl_probe(tmp_path, monkeypatch, result):
    import ctypes
    from unittest.mock import Mock

    expected = _render(tmp_path, ARCHIVE)
    report = tmp_path / "euthymia-comparison.json"
    report.write_bytes(b"old")
    report.chmod(0o600)
    libc = Mock()

    def get_acl(path, kind):
        assert kind == 0x100
        assert Path(os.fsdecode(path)).is_file()
        if result == "present":
            return 123
        ctypes.set_errno(errno.EACCES if result == "denied" else errno.ENOENT)
        return None

    libc.acl_get_file.side_effect = get_acl
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: libc)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(os, "getxattr", raising=False)
    if result == "changed":
        monkeypatch.setattr(os.path, "samestat", lambda *_: False)
    if result == "absent":
        assert _render(tmp_path, ARCHIVE) == expected
        assert stat.S_IMODE(report.stat().st_mode) == 0o600
    else:
        assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
        assert report.read_bytes() == b"old"
    assert libc.acl_get_file.called
    if result == "present":
        libc.acl_free.assert_called_once_with(123)


@pytest.mark.parametrize("failure", ["stage", "replace"])
def test_markdown_failure_preserves_previous_reports(tmp_path, monkeypatch, failure):
    report = tmp_path / "euthymia-comparison.json"
    markdown = tmp_path / "euthymia-comparison.md"
    report.write_bytes(b"previous JSON")
    markdown.write_bytes(b"previous Markdown")
    method = "write_text" if failure == "stage" else "replace"
    original = getattr(Path, method)

    def fail_markdown(path, *args, **kwargs):
        if path.name == markdown.name:
            raise OSError("simulated Markdown failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, method, fail_markdown)
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert report.read_bytes() == b"previous JSON"
    assert markdown.read_bytes() == b"previous Markdown"


@pytest.mark.parametrize("extension", ["json", "md"])
@pytest.mark.parametrize("existing", [False, True])
def test_interrupt_after_replacement_rolls_back_pair(
    tmp_path, monkeypatch, extension, existing
):
    previous = {}
    if existing:
        for suffix in ("json", "md"):
            name = f"euthymia-comparison.{suffix}"
            previous[name] = f"previous {suffix}".encode()
            (tmp_path / name).write_bytes(previous[name])
    replace = Path.replace

    def interrupt_publication(path, target):
        result = replace(path, target)
        if path.name == f"euthymia-comparison.{extension}":
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, "replace", interrupt_publication)
    with pytest.raises(KeyboardInterrupt):
        _render(tmp_path, ARCHIVE)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous


def test_overlapping_writer_cannot_split_pair(tmp_path, archive, monkeypatch):
    expected = _render(tmp_path / "expected", ARCHIVE)
    del archive["arms"]["teacher"], archive["arms"]["student"]
    second = tmp_path / "single-pair.json"
    second.write_text(json.dumps(archive), encoding="utf-8")
    output = tmp_path / "shared"
    replace = Path.replace
    results = []

    def interleave(path, target):
        if path.name == "euthymia-comparison.md":
            # Pause the first writer between the two installs.
            monkeypatch.setattr(Path, "replace", replace)
            results.append(main(["--input", str(second), "--output-dir", str(output)]))
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", interleave)
    assert _render(output, ARCHIVE) == expected
    assert results == [1]
    assert _render(output, second) != expected


@pytest.mark.parametrize("step", ["staging", "reservation"])
def test_interrupted_setup_allows_retry(tmp_path, monkeypatch, step):
    rename = Path.rename

    def interrupt_staging(*args, **kwargs):
        tempfile.mkdtemp(*args, **kwargs)
        raise KeyboardInterrupt

    def interrupt_reservation(path, target):
        result = rename(path, target)
        if target.name == ".euthymia-comparison.pending":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        if step == "staging":
            patch.setattr("scripts.report_euthymia.mkdtemp", interrupt_staging)
        else:
            patch.setattr(Path, "rename", interrupt_reservation)
        with pytest.raises(KeyboardInterrupt):
            _render(tmp_path, ARCHIVE)
    assert not list(tmp_path.iterdir())
    _render(tmp_path, ARCHIVE)


def test_invalid_archive_with_another_writer_pending(tmp_path, archive, capsys):
    pending = tmp_path / ".euthymia-comparison.pending"
    pending.mkdir()
    archive["arms"]["base"]["run"]["pass_rate"] = 0.2
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(archive), encoding="utf-8")

    assert main(["--input", str(source), "--output-dir", str(tmp_path)]) == 1
    assert capsys.readouterr().err == "Cannot read or validate Euthymia archive.\n"
    assert pending.is_dir()


def test_pass_rate_requires_unrounded_scorer_value(tmp_path, archive):
    run = archive["arms"]["base"]["run"]
    rate = sum(row["passed"] for row in run["tasks"]) / len(run["tasks"])
    assert run["pass_rate"] == rate == 2 / 3
    run["pass_rate"] = round(rate, 15)
    source = tmp_path / "rounded.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or incompatible"):
        load_comparison(source)


@pytest.mark.parametrize("code", [errno.EEXIST, errno.ENOTEMPTY])
def test_collision_reported_after_other_writer_releases(
    tmp_path, monkeypatch, capsys, code
):
    def collision(path, target):
        # A competing writer released its reservation before the exception was handled.
        raise OSError(code, MARKER)

    monkeypatch.setattr(Path, "rename", collision)
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "Publication pending" in error and MARKER not in error
    assert not list(tmp_path.iterdir())


def test_failed_rollback_retains_backup_and_blocks_retry(tmp_path, monkeypatch, capsys):
    report = tmp_path / "euthymia-comparison.json"
    report.write_bytes(b"previous JSON")
    replace = Path.replace

    def fail_publish_and_restore(path, target):
        if path.name != report.name:
            raise OSError("simulated failure")
        return replace(path, target)

    args = ["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_publish_and_restore)
        assert main(args) == 1
    assert "Recovery required" in capsys.readouterr().err
    assert main(args) == 1
    pending = tmp_path / ".euthymia-comparison.pending"
    assert "inspect .euthymia-comparison.pending" in capsys.readouterr().err
    (backup,) = pending.glob("*/previous-euthymia-comparison.json")
    assert backup.read_bytes() == b"previous JSON"


@pytest.mark.parametrize("dangling", [True, False])
def test_report_link_is_preserved(tmp_path, dangling):
    target = tmp_path / "prior.json"
    link = tmp_path / "euthymia-comparison.json"
    if not dangling:
        target.write_bytes(b"previous JSON")
    try:
        link.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation unavailable")
        raise
    assert main(["--input", str(ARCHIVE), "--output-dir", str(tmp_path)]) == 1
    assert link.is_symlink() and link.resolve() == target.resolve()
    if dangling:
        assert not target.exists()
    else:
        assert target.read_bytes() == b"previous JSON"
    assert not (tmp_path / "euthymia-comparison.md").exists()


@pytest.mark.parametrize("alias", ["input", "json"])
def test_report_rejects_hard_link_aliases_before_writing(tmp_path, alias, capsys):
    source = tmp_path / "archive.json"
    source.write_bytes(ARCHIVE.read_bytes())
    output = tmp_path / "euthymia-comparison.json"
    output.write_bytes(b"previous report")
    markdown = tmp_path / "euthymia-comparison.md"
    markdown.hardlink_to(source if alias == "input" else output)
    assert main(["--input", str(source), "--output-dir", str(tmp_path)]) == 1
    assert source.read_bytes() == ARCHIVE.read_bytes()
    assert output.read_bytes() == b"previous report"
    assert capsys.readouterr().err == "Cannot validate Euthymia report paths.\n"


def test_partial_coverage_preserves_matched_drop(tmp_path, archive):
    student = _scored_arm("student", missing=True)
    student["run"]["tasks"][1]["competency_scores"]["cognitive_discipline"] = 1
    archive["arms"] = {"teacher": archive["arms"]["teacher"], "student": student}
    source = tmp_path / "partial.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    raw, markdown = _render(tmp_path, source)
    pair = json.loads(raw)["pairs"]["teacher_vs_student"]
    assert pair["competencies"]["cognitive_discipline"]["change"] == "unavailable"
    assert "cognitive_discipline fell from 4 to 1" in pair["worst_regression_example"]
    assert pair["worst_regression_example"].encode() in markdown


def test_signed_zero_threshold_is_order_independent(tmp_path, archive):
    for arm in archive["arms"].values():
        arm["run"]["min_pass_rate"] = 0.0
    archive["arms"]["base"]["run"]["min_pass_rate"] = -0.0
    source = tmp_path / "signed-zero.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    first = _render(tmp_path / "first", source)
    archive["arms"] = dict(reversed(archive["arms"].items()))
    source.write_text(json.dumps(archive), encoding="utf-8")
    assert _render(tmp_path / "second", source) == first


def test_unrecognized_class_is_rejected_even_when_vetoed(tmp_path, archive, capsys):
    vetoed = archive["arms"]["fine_tuned"]["run"]["tasks"][0]
    vetoed["critical_failure_classes"] = [MARKER, "privacy_fail"]
    source = tmp_path / "unknown-class.json"
    source.write_text(json.dumps(archive), encoding="utf-8")
    assert main(["--input", str(source), "--output-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert MARKER not in captured.err + captured.out
    assert not list(tmp_path.glob("euthymia-comparison.*"))
