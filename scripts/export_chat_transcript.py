#!/usr/bin/env python3
"""Mechanically export the current session transcript to the repository.

Extracts user prompts, assistant responses, and tool call traces into a clean
Markdown document and preserves the canonical JSONL log without consuming
LLM context/output tokens.
"""

import argparse
import datetime
import json
import os
import pathlib
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Export session transcript")
    parser.add_argument(
        "--source-jsonl",
        type=pathlib.Path,
        default=pathlib.Path(
            "/Users/tech/.gemini/antigravity-cli/brain/d28c4958-6809-4773-9558-84b2bf53fd41/.system_generated/logs/transcript_full.jsonl"
        ),
        help="Path to transcript_full.jsonl",
    )
    parser.add_argument(
        "--compact-jsonl",
        type=pathlib.Path,
        default=pathlib.Path(
            "/Users/tech/.gemini/antigravity-cli/brain/d28c4958-6809-4773-9558-84b2bf53fd41/.system_generated/logs/transcript.jsonl"
        ),
        help="Path to transcript.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("docs/transcripts/2026-10-11-hil-codesign"),
        help="Target directory in repository",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = args.output_dir.resolve()
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.source_jsonl.is_file():
        print(f"Error: source JSONL not found: {args.source_jsonl}", file=sys.stderr)
        return 1

    # 1. Copy raw canonical JSONLs
    import shutil
    shutil.copy2(args.source_jsonl, raw_dir / "transcript_full.jsonl")
    if args.compact_jsonl.is_file():
        shutil.copy2(args.compact_jsonl, raw_dir / "transcript.jsonl")

    # 2. Parse and format Markdown rendering
    md_lines = [
        "# Tensor64 HIL Co-Design Session Transcript",
        "",
        f"- **Date**: {datetime.date.today().isoformat()}",
        "- **Session ID**: `d28c4958-6809-4773-9558-84b2bf53fd41`",
        f"- **Raw Source**: `raw/transcript_full.jsonl` ({args.source_jsonl.stat().st_size:,} bytes)",
        "",
        "---",
        "",
    ]

    turn_user = 0
    with open(args.source_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            step_idx = entry.get("step_index", 0)
            step_type = entry.get("type", "")
            created_at = entry.get("created_at", "")
            content = entry.get("content", "")

            if step_type == "USER_INPUT":
                turn_user += 1
                md_lines.append(f"## User Turn {turn_user} (Step {step_idx})")
                md_lines.append(f"*Timestamp: `{created_at}`*")
                md_lines.append("")
                md_lines.append(content.strip())
                md_lines.append("")
                md_lines.append("---")
                md_lines.append("")
            elif step_type == "PLANNER_RESPONSE":
                # Check for visible text
                tool_calls = entry.get("tool_calls", [])
                if content and content.strip():
                    md_lines.append(f"### Assistant Response (Step {step_idx})")
                    md_lines.append(f"*Timestamp: `{created_at}`*")
                    md_lines.append("")
                    md_lines.append(content.strip())
                    md_lines.append("")
                if tool_calls:
                    md_lines.append(f"#### Tool Executions (Step {step_idx})")
                    for tc in tool_calls:
                        name = tc.get("name", "tool")
                        summary = tc.get("args", {}).get("toolSummary", name)
                        action = tc.get("args", {}).get("toolAction", "")
                        cmd = tc.get("args", {}).get("CommandLine", "")
                        md_lines.append(f"- **`{name}`**: {summary} ({action})")
                        if cmd:
                            md_lines.append(f"  - Command: `{cmd}`")
                    md_lines.append("")

    transcript_path = out_dir / "TRANSCRIPT.md"
    transcript_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Successfully exported transcript to {out_dir}:")
    print(f"  - Markdown: {transcript_path} ({transcript_path.stat().st_size:,} bytes)")
    print(f"  - Raw full: {raw_dir / 'transcript_full.jsonl'} ({(raw_dir / 'transcript_full.jsonl').stat().st_size:,} bytes)")
    print(f"  - Raw compact: {raw_dir / 'transcript.jsonl'} ({(raw_dir / 'transcript.jsonl').stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
