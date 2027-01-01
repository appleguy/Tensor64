"""What a whole-reply plan chose, what it only priced and what it left out. Printed with every result.

A plan is whole only when nothing is priced only and nothing is missing. A part moves up when the code that
chooses or prices it exists, never by wording: each line below reads the description, prices or settings it reports on.
"""

from launches import largest

CHOSEN, PRICED, MISSING = "chosen", "priced only", "missing"


def coverage(work, settings, prices, refills):
    """[(part, standing, why)] for one searched plan. settings: every choice offered and its options."""
    wide = {name for name, options in settings.items() if len(options) > 1}
    has = lambda text: any(text in name for name in wide)
    jobs = work.get("jobs", {})
    # Jobs that could carry more positions than one, though only one size was left worth trying.
    ruled = {name for name, job in jobs.items() if ("most" in job or "memory" in job) and largest(job) > 1}
    launched = {item["kernel"] for stage in work["stages"] for item in stage["blocks"] if "kernel" in item}
    kinds = {item["kind"] for stage in work["stages"] for item in (stage, *stage["blocks"]) if len(item.get("either", ())) > 1}
    chooses = any("choice" in block for stage in work["stages"] for block in stage["blocks"])
    rows = [
        ("weights: card, cartridge or RDRAM", CHOSEN, "four rules and a share kept of each group, not every home"),
        ("weights: blocks a transfer and a card read", CHOSEN, "1 to 4 each"),
        ("landing buffers and card pages", CHOSEN, "number and address"),
        ("prompt positions a pass", CHOSEN, "whole prompt or 2, 3, 4, 8 parts"),
        ("prompt positions a launch", CHOSEN, ", ".join(sorted(jobs))) if has("positions a launch") else
        ("prompt positions a launch", CHOSEN, "one size is best whatever else is chosen: " + ", ".join(sorted(ruled))) if ruled else
        ("prompt positions a launch", MISSING, "no launch jobs described: each position is priced alone"),
        *([("program for the same result", CHOSEN, "; ".join(f"{name}: {len(names)} ways" for name, names in work["options"].items()))]
          if work.get("options") else []),
        ("CPU or RSP", CHOSEN, ", ".join(sorted(kinds))) if kinds else
        ("CPU or RSP", MISSING, "no work offers both processors"),
        ("order: picked items of a stage", CHOSEN, "three rules, not every order") if has("order of the picked items") else
        ("order: picked items of a stage", MISSING if chooses else CHOSEN, "no order offered" if chooses else "nothing is picked"),
        ("order: stages and layers", MISSING, "follows the description"),
        ("start times of transfers and launches", PRICED, "each starts as soon as it can; later starts are not tried"),
        ("RSP instruction memory", CHOSEN, "programs kept loaded") if has("code kept loaded") else
        ("RSP instruction memory", MISSING, "no program load times described"),
        ("RSP data memory", PRICED if jobs or launched else MISSING,
         "inside each kernel's price; its layout is not chosen" if jobs or launched else "no kernels named"),
        ("CPU caches", *((PRICED, f'refills from {refills["source"]}; addresses are not chosen')
                         if refills["standing"] == "priced" else (MISSING, refills["why"]))),
        ("RDRAM banks and open rows", PRICED, "inside measured transfer, kernel and refill prices; addresses are not chosen"),
        ("cartridge memory banks", CHOSEN, "bank of each card page") if has("cartridge bank of each card page") else
        ("cartridge memory banks", PRICED if getattr(prices, "bank", None) else MISSING, "no bank choice offered with these prices"),
        ("cartridge memory rows", MISSING, "no price by row"),
        ("polls and interrupts", PRICED, "inside measured CPU work; moments are not chosen"),
    ]
    return [dict(part=part, standing=standing, why=why) for part, standing, why in rows]


def lines(rows):
    left = [row for row in rows if row["standing"] != CHOSEN]
    head = "covers the whole machine" if not left else f"partial plan: {len(left)} of {len(rows)} parts are not chosen"
    return [head, *(f'  {row["standing"]:11} {row["part"]}: {row["why"]}' for row in rows)]
