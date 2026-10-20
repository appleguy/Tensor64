#!/usr/bin/env python3
"""Parser and structural verifier for SD tail probe USB telemetry schema 1."""

from __future__ import annotations

from collections import defaultdict


def _fields(parts: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(f"malformed key/value field: {part!r}")
        key, value = part.split("=", 1)
        if not key or key in result:
            raise ValueError(f"empty or duplicate telemetry key: {key!r}")
        result[key] = value
    return result


def _int(fields: dict[str, str], key: str) -> int:
    try:
        return int(fields[key], 0)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"missing or invalid integer field {key!r}") from exc


def _rank_index(count: int, pct_per_mille: int) -> int:
    return (count * pct_per_mille + 999) // 1000 - 1


def _expected_quantile(summary: dict, histogram: dict[int, int],
                       pct_per_mille: int) -> int:
    count = summary["successful"]
    if not count:
        return 0
    rank = _rank_index(count, pct_per_mille)
    cumulative = 0
    shift = summary["bin_shift"]
    for bin_index in sorted(histogram):
        cumulative += histogram[bin_index]
        if cumulative > rank:
            nominal_upper = (bin_index + 1) << shift
            if (bin_index == summary["hist_bins"] - 1 and
                    summary["max_ticks"] >= nominal_upper):
                return summary["max_ticks"]
            return min(nominal_upper - 1, summary["max_ticks"])
    raise ValueError("histogram does not contain the requested percentile rank")


def _ticks_to_us(ticks: int, hz: int) -> int:
    return (ticks * 1_000_000 + hz // 2) // hz


def parse_and_verify_telemetry(telemetry_text: str) -> dict:
    """Parse full USB text, validating counts, histograms, quantiles and top-32.

    The histogram quantiles are conservative upper bounds within their bucket;
    raw CP0 Count ticks and exact top samples remain the primary observations.
    """
    metadata = None
    geometry = None
    cases: dict[str, dict] = {}
    summaries: dict[tuple[str, str], dict] = {}
    histograms: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    top_samples: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    statuses: dict[str, str] = {}
    status_fields: dict[str, dict[str, str]] = {}
    errors: list[dict] = []
    retrieval_diagnostic = None
    done = None
    saw_begin = False

    for raw_row in telemetry_text.splitlines():
        row = raw_row.strip()
        if not row:
            continue
        parts = row.split(",")
        if row.startswith("META,"):
            fields = _fields(parts[1:])
            if metadata is not None:
                raise ValueError("duplicate META row")
            metadata = fields
        elif row.startswith("STATUS,"):
            if len(parts) < 3:
                raise ValueError(f"malformed STATUS row: {row}")
            statuses[parts[1]] = parts[2]
            status_fields[parts[1]] = _fields(parts[3:])
        elif row.startswith("DIAG,sd_engram_retrieval_check,"):
            if retrieval_diagnostic is not None:
                raise ValueError("duplicate SD engram retrieval diagnostic")
            retrieval_diagnostic = {"line": row, **_fields(parts[2:])}
        elif row == "T64BENCH,SD_TAIL_BEGIN,1":
            if saw_begin:
                raise ValueError("duplicate SD_TAIL_BEGIN marker")
            saw_begin = True
        elif row.startswith("T64BENCH,SD_TAIL_DONE,"):
            if done is not None or len(parts) != 3 or parts[2] not in {"0", "1"}:
                raise ValueError(f"malformed or duplicate SD_TAIL_DONE row: {row}")
            done = parts[2] == "1"
        elif row.startswith("T64BENCH,SD_TAIL_GEOMETRY,"):
            if geometry is not None:
                raise ValueError("duplicate SD_TAIL_GEOMETRY row")
            geometry = _fields(parts[2:])
        elif row.startswith("T64BENCH,SD_TAIL_CASE,"):
            fields = _fields(parts[2:])
            name = fields.get("case")
            if not name or name in cases:
                raise ValueError(f"missing or duplicate case definition: {name!r}")
            cases[name] = fields
        elif row.startswith("T64BENCH,SD_TAIL_SUMMARY,"):
            fields = _fields(parts[2:])
            key = (fields.get("case", ""), fields.get("metric", ""))
            if not all(key) or key in summaries:
                raise ValueError(f"missing or duplicate distribution summary: {key}")
            integer_names = (
                "attempts", "successful", "failures", "min_ticks", "p50_ticks",
                "p95_ticks", "p99_ticks", "p999_ticks", "max_ticks",
                "p50_us", "p95_us", "p99_us", "p999_us", "max_us",
                "bin_shift", "hist_bins",
            )
            summary = {name: _int(fields, name) for name in integer_names}
            summary["case"] = key[0]
            summary["metric"] = key[1]
            summaries[key] = summary
        elif row.startswith("T64BENCH,SD_TAIL_HIST,"):
            fields = _fields(parts[2:])
            key = (fields.get("case", ""), fields.get("metric", ""))
            bin_index = _int(fields, "bin")
            if not all(key) or bin_index in histograms[key]:
                raise ValueError(f"missing key or duplicate histogram bin: {key}, {bin_index}")
            histograms[key][bin_index] = {
                "lower_ticks": _int(fields, "lower_ticks"),
                "upper_ticks": _int(fields, "upper_ticks"),
                "count": _int(fields, "count"),
            }
        elif row.startswith("T64BENCH,SD_TAIL_TOP,"):
            fields = _fields(parts[2:])
            key = (fields.get("case", ""), fields.get("metric", ""))
            rank = _int(fields, "rank")
            if not all(key) or rank in top_samples[key]:
                raise ValueError(f"missing key or duplicate top rank: {key}, {rank}")
            fields["rank"] = rank
            for name in ("idx", "token_idx", "read_idx", "ticks", "start_count",
                         "end_count", "lba"):
                fields[name] = _int(fields, name)
            try:
                fields["lbas"] = [int(value, 0) for value in fields["lbas"].split("|")]
            except (KeyError, ValueError) as exc:
                raise ValueError("invalid top sample LBA list") from exc
            top_samples[key][rank] = fields
        elif row.startswith("T64BENCH,SD_TAIL_ERROR,"):
            errors.append(_fields(parts[2:]))

    if metadata is None or metadata.get("kind") != "sd_tail_probe" or _int(metadata, "schema") != 1:
        raise ValueError("telemetry missing schema=1 kind=sd_tail_probe")
    if not saw_begin or done is None:
        raise ValueError("telemetry missing complete begin/done markers")
    hz = _int(metadata, "ticks_per_second")
    if hz != 46875000 or metadata.get("ticks_class") != "CP0_COUNT":
        raise ValueError("unexpected Count clock metadata")
    if metadata.get("read_only") != "1":
        raise ValueError("probe metadata does not affirm read-only SD mode")
    lba_min = _int(metadata, "sd_lba_min")
    lba_max = _int(metadata, "sd_lba_max")
    if (lba_min, lba_max) != (8192, 524288):
        raise ValueError("unexpected SD safe range")
    if _int(metadata, "sd_bytes") != 512:
        raise ValueError("probe did not measure 512-byte SD reads")
    if metadata.get("sd_path") != "cart_card_rd_dram":
        raise ValueError("probe did not measure the cart_card_rd_dram SD path")
    if _int(metadata, "sd_sdram_target") != 0x13F00000:
        raise ValueError("probe used an unexpected SC64 SDRAM staging address")
    if _int(metadata, "sd_diag_timeout_ticks") != 2 * hz:
        raise ValueError("probe used an unexpected diagnostic SD timeout")
    if (_int(metadata, "pi_source_base") != 0x13E00000 or
            _int(metadata, "pi_source_window") != 0x00100000 or
            _int(metadata, "pi_source_offset_start") != 0x03E00000 or
            _int(metadata, "pi_source_offset_end") != 0x03F00000):
        raise ValueError("unexpected PI source SDRAM range")
    if _int(metadata, "pi_bytes_per_token") != 7100000 or _int(metadata, "pi_chunk_bytes") != 65536:
        raise ValueError("unexpected PI stream geometry")

    if geometry is None:
        raise ValueError("telemetry missing validated SD geometry")
    if _int(geometry, "first_lba") > lba_min or _int(geometry, "last_lba") < lba_max:
        raise ValueError("reported partition does not cover the measured SD range")
    if statuses.get("sd_geometry") != "validated" or statuses.get("sd_repeat_read") != "passed":
        raise ValueError("telemetry missing successful geometry/re-read safety checks")
    if statuses.get("sd_engram_init") not in {"ok", "failed"}:
        raise ValueError("telemetry missing SC64 SD engram initialization result")
    retrieval_status = statuses.get("sd_engram_retrieval_check")
    if retrieval_status not in {"passed", "failed"}:
        raise ValueError("telemetry missing SC64 SD retrieval diagnostic result")
    if retrieval_diagnostic is None:
        raise ValueError("telemetry missing SC64 SD retrieval diagnostic line")
    step = retrieval_diagnostic.get("step")
    if step not in {"init", "prefetch", "wait_ready", "dma_to_rdram", "memcmp", "passed"}:
        raise ValueError(f"unexpected SC64 SD retrieval diagnostic step: {step!r}")
    if (step == "passed") != (retrieval_status == "passed"):
        raise ValueError("SC64 SD retrieval diagnostic disagrees with its status")
    if (statuses["sd_engram_init"] == "failed") != (step == "init"):
        raise ValueError("SC64 SD retrieval diagnostic disagrees with init status")
    if step in {"init", "prefetch", "wait_ready", "dma_to_rdram", "passed"}:
        _int(retrieval_diagnostic, "rc")
    elif step == "memcmp":
        offset = _int(retrieval_diagnostic, "offset")
        window_offset = _int(retrieval_diagnostic, "window_offset")
        expected_hex = retrieval_diagnostic.get("expected_hex", "")
        actual_hex = retrieval_diagnostic.get("actual_hex", "")
        if (not 0 <= window_offset <= 504 or
                not window_offset <= offset < window_offset + 8 or
                len(expected_hex) != 16 or len(actual_hex) != 16 or
                expected_hex == actual_hex or
                any(char not in "0123456789abcdefABCDEF"
                    for char in expected_hex + actual_hex)):
            raise ValueError("malformed SC64 SD memcmp diagnostic window")
        expected_bytes = bytes.fromhex(expected_hex)
        actual_bytes = bytes.fromhex(actual_hex)
        first_difference = next(
            (index for index, (left, right) in
             enumerate(zip(expected_bytes, actual_bytes)) if left != right),
            None,
        )
        if first_difference != offset - window_offset:
            raise ValueError("memcmp diagnostic does not identify its first differing byte")
    if statuses.get("sd_read_only") != "enabled":
        raise ValueError("telemetry missing read-only guard status")
    if statuses.get("pi_source_range") != "ok":
        raise ValueError("telemetry missing safe PI source range status")
    pi_source_status = status_fields.get("pi_source_range", {})
    if (_int(pi_source_status, "offset_start") != 0x03E00000 or
            _int(pi_source_status, "offset_end") != 0x03F00000 or
            _int(pi_source_status, "cart_size") < 0x03F00000):
        raise ValueError("runtime PI source range exceeds reported cart SDRAM")
    if statuses.get("sd_tail_probe") not in {"passed", "failed"}:
        raise ValueError("telemetry missing final probe status")

    required_counts = {
        ("RND_512B_100K", "read"): _int(metadata, "rnd_reads"),
        ("TOKEN_8RND", "read"): _int(metadata, "token_8rnd_tokens") * 8,
        ("TOKEN_8RND", "token"): _int(metadata, "token_8rnd_tokens"),
    }
    pi_tokens = _int(metadata, "pi_tokens_per_variant")
    for case_name in ("TOKEN_8RND_PLUS_PI", "TOKEN_8RND_PLUS_PI_MID"):
        required_counts[(case_name, "sd_read")] = pi_tokens * 8
        for metric in ("sd", "pi", "total"):
            required_counts[(case_name, metric)] = pi_tokens

    if set(summaries) != set(required_counts):
        missing = sorted(set(required_counts) - set(summaries))
        extra = sorted(set(summaries) - set(required_counts))
        raise ValueError(f"distribution set mismatch; missing={missing}, extra={extra}")
    if set(cases) != {name for name, _ in required_counts}:
        raise ValueError("case definition set is incomplete or unexpected")

    for key, expected_attempts in required_counts.items():
        summary = summaries[key]
        histogram = histograms.get(key, {})
        tops = top_samples.get(key, {})
        if summary["attempts"] != expected_attempts:
            raise ValueError(f"wrong attempt count for {key}: {summary['attempts']}")
        if summary["attempts"] != summary["successful"] + summary["failures"]:
            raise ValueError(f"sample/failure counts do not add up for {key}")
        if summary["hist_bins"] != 65536 or summary["bin_shift"] not in {6, 12}:
            raise ValueError(f"unexpected histogram geometry for {key}")
        if sum(item["count"] for item in histogram.values()) != summary["successful"]:
            raise ValueError(f"histogram sample count mismatch for {key}")
        if set(tops) != set(range(1, min(32, summary["successful"]) + 1)):
            raise ValueError(f"top-32 sample count/ranks mismatch for {key}")

        counts_by_bin: dict[int, int] = {}
        for bin_index, item in histogram.items():
            lower = bin_index << summary["bin_shift"]
            upper = min((bin_index + 1) << summary["bin_shift"], 0xFFFFFFFF)
            if not 0 <= bin_index < summary["hist_bins"] or item["count"] <= 0:
                raise ValueError(f"invalid histogram bucket for {key}: {bin_index}")
            if (item["lower_ticks"], item["upper_ticks"]) != (lower, upper):
                raise ValueError(f"incorrect histogram bounds for {key}: {bin_index}")
            counts_by_bin[bin_index] = item["count"]

        for pct, name in ((500, "p50_ticks"), (950, "p95_ticks"),
                          (990, "p99_ticks"), (999, "p999_ticks")):
            expected = _expected_quantile(summary, counts_by_bin, pct)
            if summary[name] != expected:
                raise ValueError(f"{name} mismatch for {key}: {summary[name]} != {expected}")
        ordered = [tops[index] for index in range(1, len(tops) + 1)]
        for previous, current in zip(ordered, ordered[1:]):
            if previous["ticks"] < current["ticks"] or (
                previous["ticks"] == current["ticks"] and previous["idx"] > current["idx"]
            ):
                raise ValueError(f"top samples are not correctly ranked for {key}")
        if summary["successful"] and ordered[0]["ticks"] != summary["max_ticks"]:
            raise ValueError(f"top sample max disagrees with summary for {key}")
        if summary["successful"]:
            if not (summary["min_ticks"] <= summary["p50_ticks"] <=
                    summary["p95_ticks"] <= summary["p99_ticks"] <=
                    summary["p999_ticks"] <= summary["max_ticks"]):
                raise ValueError(f"non-monotonic quantiles for {key}")
        for name, tick_key in (("p50_us", "p50_ticks"), ("p95_us", "p95_ticks"),
                               ("p99_us", "p99_ticks"), ("p999_us", "p999_ticks"),
                               ("max_us", "max_ticks")):
            if summary[name] != _ticks_to_us(summary[tick_key], hz):
                raise ValueError(f"{name} conversion mismatch for {key}")
        for sample in ordered:
            if not lba_min <= sample["lba"] <= lba_max:
                raise ValueError(f"top sample LBA outside safe range for {key}")
            if not sample["lbas"] or any(not lba_min <= lba <= lba_max for lba in sample["lbas"]):
                raise ValueError(f"invalid top sample LBA list for {key}")
            if sample["read_idx"] >= len(sample["lbas"]):
                raise ValueError(f"top sample read index outside its LBA list for {key}")
            if sample["lba"] != sample["lbas"][sample["read_idx"]]:
                raise ValueError(f"top sample LBA/read index mismatch for {key}")
            if key[1] != "pi" and (
                (sample["end_count"] - sample["start_count"]) & 0xFFFFFFFF
            ) != sample["ticks"]:
                raise ValueError(f"raw Count endpoints disagree with duration for {key}")

    passed = done and statuses["sd_tail_probe"] == "passed" and not errors
    return {
        "schema": 1,
        "complete": True,
        "passed": passed,
        "done": done,
        "metadata": metadata,
        "geometry": geometry,
        "cases": cases,
        "summaries": {
            case: {metric: summary for (case_key, metric), summary in summaries.items()
                   if case_key == case}
            for case in cases
        },
        "histograms": {
            f"{case}/{metric}": [
                {"bin": bin_index, **histograms[(case, metric)][bin_index]}
                for bin_index in sorted(histograms[(case, metric)])
            ]
            for case, metric in summaries
        },
        "top_samples": {
            f"{case}/{metric}": [top_samples[(case, metric)][rank]
                                  for rank in sorted(top_samples[(case, metric)])]
            for case, metric in summaries
        },
        "errors": errors,
        "statuses": statuses,
        "status_fields": status_fields,
        "sd_engram_retrieval_diagnostic": retrieval_diagnostic,
    }
