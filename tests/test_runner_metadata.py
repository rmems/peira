"""Run metadata must not be a precondition for running a benchmark.

Git provenance describes a run; it does not enable one. A benchmark launched
from an installed wheel, a source tarball, or a container layer without a
`.git` directory has no provenance to record and must still produce a report.
"""

from __future__ import annotations

import string
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from peira.benchmarks import runner
from peira.benchmarks.runner import (
    UNKNOWN_GIT_INFO,
    _build_run_id,
    _peira_checkout_root,
    build_metadata,
    get_git_info,
)


def _completed(stdout: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["git"], 0, stdout=stdout, stderr="")


def _init_unrelated_repo(path: Path) -> str:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(
        ["git", "config", "user.email", "smoke@example.com"], cwd=path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Wheel Smoke"], cwd=path, check=True)
    subprocess.run(
        ["git", "commit", "--allow-empty", "-q", "-m", "unrelated"],
        cwd=path,
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=path, text=True
    ).strip()


def test_git_info_ignores_the_callers_working_directory(
    tmp_path: Path, monkeypatch
) -> None:
    """Checkout provenance comes from the Peira tree, not the caller's cwd."""
    other_head = _init_unrelated_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    commit, branch = get_git_info()
    checkout_head = _checkout_head()
    assert commit == checkout_head
    assert commit != other_head
    assert branch


def _checkout_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _checkout_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=_checkout_root(),
        text=True,
    ).strip()


def _mock_git_run(stdout_by_command: dict[tuple[str, ...], str] | None = None):
    """Return a subprocess.run stand-in that still reports the real checkout."""
    checkout = str(_checkout_root())
    defaults = {
        ("git", "rev-parse", "--show-toplevel"): checkout + "\n",
        ("git", "rev-parse", "HEAD"): "abc123\n",
        ("git", "rev-parse", "--abbrev-ref", "HEAD"): "abc123\n",
    }
    if stdout_by_command:
        defaults.update(stdout_by_command)

    def _run(argv, **_kwargs):
        return _completed(defaults[tuple(argv)])

    return _run


def test_git_dir_override_cannot_replace_checkout_provenance(
    tmp_path: Path, monkeypatch
) -> None:
    """GIT_DIR must not redirect Peira provenance to another repository."""
    checkout_head = _checkout_head()
    other_head = _init_unrelated_repo(tmp_path)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))

    commit, branch = get_git_info()
    assert commit == checkout_head
    assert commit != other_head
    assert branch


def test_source_tree_without_git_does_not_inherit_parent_repo(
    tmp_path: Path, monkeypatch
) -> None:
    """An unpacked source tree must not pick up a parent repository HEAD."""
    parent_head = _init_unrelated_repo(tmp_path)
    archive = tmp_path / "peira-src"
    archive.mkdir()
    (archive / "pyproject.toml").write_text(
        '[project]\nname = "peira"\n', encoding="utf-8"
    )
    (archive / "src").mkdir()
    monkeypatch.setattr(
        "peira.benchmarks.runner._peira_checkout_root", lambda: archive
    )

    commit, branch = get_git_info()
    assert commit == UNKNOWN_GIT_INFO
    assert branch == UNKNOWN_GIT_INFO
    assert parent_head not in {commit, branch}


def test_wheel_installed_under_src_does_not_record_checkout_git(
    monkeypatch,
) -> None:
    """A venv under src/ must not inherit the surrounding checkout HEAD."""
    checkout = _checkout_root()
    fake_runner = (
        checkout
        / "src"
        / ".venv"
        / "lib"
        / "python3.14"
        / "site-packages"
        / "peira"
        / "benchmarks"
        / "runner.py"
    )
    monkeypatch.setattr(runner, "__file__", str(fake_runner))

    assert _peira_checkout_root() is None
    assert get_git_info() == (UNKNOWN_GIT_INFO, UNKNOWN_GIT_INFO)


def test_git_queries_clear_repository_selection_overrides(monkeypatch) -> None:
    monkeypatch.setenv("GIT_DIR", "/tmp/unrelated.git")
    monkeypatch.setenv("GIT_WORK_TREE", "/tmp/unrelated")
    with mock.patch(
        "peira.benchmarks.runner.subprocess.run", side_effect=_mock_git_run()
    ) as run:
        get_git_info()

    assert run.call_args_list, "git was never invoked"
    for call in run.call_args_list:
        env = call.kwargs["env"]
        assert "GIT_DIR" not in env
        assert "GIT_WORK_TREE" not in env


def test_installed_package_does_not_record_caller_git(
    tmp_path: Path, monkeypatch
) -> None:
    """A wheel install must report unknown rather than the caller's HEAD."""
    other_head = _init_unrelated_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "peira.benchmarks.runner._peira_checkout_root", lambda: None
    )

    commit, branch = get_git_info()
    assert commit == UNKNOWN_GIT_INFO
    assert branch == UNKNOWN_GIT_INFO
    assert other_head not in {commit, branch}


def test_build_metadata_without_a_checkout_still_succeeds(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "peira.benchmarks.runner._peira_checkout_root", lambda: None
    )

    metadata = build_metadata("run-without-git", seed=7)
    assert metadata.git_commit == UNKNOWN_GIT_INFO
    assert metadata.git_branch == UNKNOWN_GIT_INFO
    assert metadata.run_name == "run-without-git"
    assert metadata.seed == 7
    assert metadata.run_id


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(128, "git"),
        subprocess.TimeoutExpired("git", 5),
        FileNotFoundError("git"),
    ],
)
def test_git_info_survives_every_subprocess_failure(failure: Exception) -> None:
    """git missing from PATH, or hung, must degrade the same way."""
    with mock.patch("peira.benchmarks.runner.subprocess.run", side_effect=failure):
        assert get_git_info() == (UNKNOWN_GIT_INFO, UNKNOWN_GIT_INFO)


def test_git_commands_are_given_a_timeout() -> None:
    """A hung git invocation must not hang the benchmark indefinitely."""
    with mock.patch(
        "peira.benchmarks.runner.subprocess.run", side_effect=_mock_git_run()
    ) as run:
        get_git_info()

    assert run.call_args_list, "git was never invoked"
    for call in run.call_args_list:
        assert call.kwargs.get("timeout"), f"no timeout passed: {call}"
        assert call.kwargs.get("check") is True
        assert call.kwargs.get("capture_output") is True
        assert call.kwargs.get("text") is True


def test_blank_git_output_is_treated_as_unknown() -> None:
    with mock.patch(
        "peira.benchmarks.runner.subprocess.run", return_value=_completed("  \n")
    ):
        assert get_git_info() == (UNKNOWN_GIT_INFO, UNKNOWN_GIT_INFO)


def test_git_missing_from_path_is_treated_as_unknown() -> None:
    with mock.patch(
        "peira.benchmarks.runner.subprocess.run", side_effect=FileNotFoundError("git")
    ):
        assert get_git_info() == (UNKNOWN_GIT_INFO, UNKNOWN_GIT_INFO)


def test_git_is_invoked_with_literal_argv() -> None:
    """Semgrep only accepts a fully static argv list at each call site."""
    with mock.patch(
        "peira.benchmarks.runner.subprocess.run", side_effect=_mock_git_run()
    ) as run:
        get_git_info()

    assert [call.args[0] for call in run.call_args_list] == [
        ["git", "rev-parse", "--show-toplevel"],
        ["git", "rev-parse", "HEAD"],
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
    ]


def test_run_ids_do_not_collide_within_one_millisecond() -> None:
    """Parallel runs of the same commit must not overwrite each other's reports."""
    with mock.patch("peira.benchmarks.runner.time.time", return_value=1_767_225_600.123):
        ids = {_build_run_id("abcdef1234567890") for _ in range(64)}
    assert len(ids) == 64, "run ids collide when the clock does not advance"


def test_run_id_still_carries_the_commit_prefix() -> None:
    run_id = _build_run_id("abcdef1234567890")
    assert "abcdef1" in run_id, "the commit prefix identifies which build ran"


def test_run_id_ends_with_a_full_random_hex_suffix() -> None:
    """It is the suffix that separates concurrent runs, so check all of it.

    `endswith(tuple(HEXDIGITS))` would only constrain the final character.
    """
    suffix = _build_run_id("abcdef1234567890").rsplit("-", 1)[-1]
    assert len(suffix) == 8, f"expected 8 hex characters, got {suffix!r}"
    assert set(suffix) <= set(string.hexdigits.lower()), f"not hex: {suffix!r}"


def test_run_id_is_a_safe_single_path_component() -> None:
    """The run id is interpolated straight into report paths."""
    for commit in ("abcdef1234567890", UNKNOWN_GIT_INFO):
        run_id = _build_run_id(commit)
        assert "/" not in run_id
        assert "\\" not in run_id
        assert ".." not in run_id
