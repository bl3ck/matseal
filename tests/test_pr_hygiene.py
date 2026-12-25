"""Unit tests for PR Conventional Commit title and ## Summary hygiene checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_pr import evaluate_pr, main  # noqa: E402

VALID_BODY = """\
## Related Issue / Discussion
Fixes #12

## Summary
Pair each primitive lattice length with its opposite angle in matseal-struct-v5.

## Compatibility & Checks
- [x] `make check` passes locally
"""

UNTOUCHED_TEMPLATE = """\
## Related Issue / Discussion
<!-- Link the triaged issue, e.g. Fixes #123 or Towards #123 -->


## Summary
<!-- Briefly describe what this PR changes and why. -->


## Compatibility & Checks
- [ ] Related issue was discussed first
- [ ] `make check` passes locally

## AI Assistance Disclosure
<!-- Note if AI tools assisted with code, tests, or docs, and verify everything. -->
"""


@pytest.mark.parametrize(
    "title",
    [
        "fix(canonical): pair lattice angles with axes",
        "fix(canonical)!: keep lattice angles paired with axes",
        "feat(cli): add batch digest export command",
        "docs(readme): clarify offline verification steps",
        "ci: enforce conventional PR titles and summaries",
        "chore(deps): bump spglib requirement",
    ],
)
def test_valid_conventional_pr_passes(title: str) -> None:
    res = evaluate_pr(title=title, body=VALID_BODY)
    assert res.ok, res.errors


@pytest.mark.parametrize(
    "bad_title",
    [
        "Fix/verification hardening",
        "Update README",
        "Fix(canonical): uppercase type",
        "fix(): empty scope",
        "fix(canonical):missing space after colon",
        "unknown(cli): unsupported type",
        "wip: temporary changes",
        "fix: ok",
    ],
)
def test_invalid_pr_title_fails(bad_title: str) -> None:
    res = evaluate_pr(title=bad_title, body=VALID_BODY)
    assert not res.ok
    assert any("Conventional Commits" in err or "5 meaningful" in err for err in res.errors)


@pytest.mark.parametrize(
    "bad_body",
    [
        "",
        UNTOUCHED_TEMPLATE,
        "## Summary\n\nTBD\n",
        "Fixed a bunch of bugs without a summary heading.",
        "## Compatibility & Checks\n- [x] Done\n",
    ],
)
def test_missing_or_empty_summary_fails(bad_body: str) -> None:
    res = evaluate_pr(title="fix(merkle): verify leaf positions", body=bad_body)
    assert not res.ok
    assert any("Summary" in err for err in res.errors)


def test_ai_disclosure_and_non_conventional_commit_warnings() -> None:
    res = evaluate_pr(
        title="fix(canonical)!: pair lattice angles with axes",
        body=UNTOUCHED_TEMPLATE.replace(
            "<!-- Briefly describe what this PR changes and why. -->",
            "Fixes lattice angle permutation collision in canonical structure hashing.",
        ),
        commits=[
            {"sha": "abc1234", "message": "wip quick check"},
            {
                "sha": "def5678",
                "message": (
                    "fix(canonical)!: update schema\n\n"
                    "Co-Authored-By: Claude <noreply@anthropic.com>"
                ),
            },
        ],
    )
    assert res.ok
    assert res.breaking is True
    assert "major" in res.semver_preview
    assert any("Squash and merge" in warn for warn in res.warnings)
    assert any("AI Assistance Disclosure" in warn for warn in res.warnings)


def test_dependabot_pr_exempt_from_summary_heading() -> None:
    res = evaluate_pr(
        title="build(deps): bump actions/checkout from 4 to 5",
        body="Bumps actions/checkout from 4 to 5 with release notes attached.",
        author_login="dependabot[bot]",
    )
    assert res.ok


def test_cli_event_file_exit_codes(tmp_path: Path) -> None:
    bad_event = tmp_path / "bad.json"
    bad_event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 6,
                    "title": "Fix/verification hardening",
                    "body": UNTOUCHED_TEMPLATE,
                    "user": {"login": "contributor"},
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["--event-path", str(bad_event)]) == 1

    good_event = tmp_path / "good.json"
    good_event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 7,
                    "title": "ci(pr): enforce conventional titles and summaries",
                    "body": VALID_BODY,
                    "user": {"login": "bl3ck"},
                }
            }
        ),
        encoding="utf-8",
    )
    assert main(["--event-path", str(good_event)]) == 0
