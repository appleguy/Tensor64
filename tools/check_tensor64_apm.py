"""Check the Tensor64 APM overlay structure and repository-local SOP links."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = Path("docs/TENSOR64_APM.md")
RESEARCH = "## Public state of the art first"
DECISIONS = "## Decisions before experiments"
HEADINGS = {"# Tensor64 APM overlay", "## Scope and roles", RESEARCH, DECISIONS,
            "## Active work", "## Git, CI, and proof"}
REQUIRED_SOPS = {
    Path("AGENTS.md"),
    Path("docs/TENSOR64_LEAD.md"),
    Path("docs/PORTFOLIO_LANES.md"),
    Path("docs/TRAINING_NAMES.md"),
    Path("docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md"),
    Path("docs/PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md"),
    Path("docs/lead-review/README.md"),
    Path("tools/n1_readiness/README.md"),
}
LINK = re.compile(r"\[[^\]\n]+\]\(([^)\n]+)\)")


def check_overlay(root: Path) -> list[str]:
    root = root.resolve()
    overlay = root / OVERLAY
    if not overlay.is_file() or overlay.is_symlink():
        return [f"Expected a regular overlay file at {OVERLAY}"]
    try:
        text = overlay.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return [f"Cannot read {OVERLAY} as UTF-8"]

    errors = [f"Missing heading: {heading}" for heading in sorted(HEADINGS - set(text.splitlines()))]
    research = text.partition(RESEARCH + "\n")[2].partition("\n## ")[0].casefold()
    for term in ("mandatory", "public evidence", "cite the primary sources",
                 "local tests", "justify any departure", "search gap"):
        if term not in research:
            errors.append(f"Missing public research requirement: {term}")
    decisions = text.partition(DECISIONS + "\n")[2].partition("\n## ")[0].casefold()
    for term in ("mandatory for lead and ml", "default action", "what would change the action",
                 "reusable controls", "skip the experiment", "smallest useful test",
                 "full cost", "stopping rule", "before launch", "after every material result",
                 "confidence is sufficient", "withdraw unnecessary follow-ups", "trigger to reopen",
                 "training infrastructure owns execution"):
        if term not in decisions:
            errors.append(f"Missing experiment decision requirement: {term}")
    for filename, marker in (
        ("AGENTS.md", "TENSOR64_APM.md#decisions-before-experiments"),
        ("docs/TENSOR64_LEAD.md", "## Deciding which experiments to run"),
        (".agents/skills/t64-training-knowledge/SKILL.md", "TENSOR64_APM.md#decisions-before-experiments"),
    ):
        file = root / filename
        if not file.is_file() or marker not in file.read_text(encoding="utf-8"):
            errors.append(f"Missing experiment decision guidance in {filename}")
    for term in ("`t64`", "`tensor64`", "case-insensitively", "no separator", "seat",
                 "lane", "audit", "mechanical", "Git", "CI", "Slurm", "oc-dispatch"):
        if term.casefold() not in text.casefold():
            errors.append(f"Missing project requirement: {term}")
    if "through temporal" in text.casefold() or "temporal for managed" in text.casefold():
        errors.append("Retired delegation route in project guide")
    found = set()
    for target in LINK.findall(text):
        try:
            parts = urlsplit(target)
            relative = Path(unquote(parts.path))
            if parts.scheme or parts.netloc or parts.query or not parts.path or relative.is_absolute():
                raise ValueError
            local = (overlay.parent / relative).resolve()
            repo_path = local.relative_to(root)
        except (ValueError, OSError, RuntimeError):
            errors.append("Overlay links must resolve to repository-relative SOP paths")
            continue
        if local.is_file():
            found.add(repo_path)
        else:
            errors.append(f"Missing overlay link target: {repo_path}")
    errors.extend(f"Missing required SOP link: {path}" for path in sorted(REQUIRED_SOPS - found))
    return errors


def main() -> int:
    errors = check_overlay(ROOT)
    if errors:
        for error in errors:
            print(error)
        return 1
    print("Tensor64 APM overlay and SOP links passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
