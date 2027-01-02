"""What a whole-reply plan chose, what it only priced and what it left out. Printed with every result.

A plan is whole only when nothing is priced only and nothing is missing. "No choice" needs its evidence in the prices. A part moves up when the code that
chooses or prices it exists, never by wording: each line below reads the description, prices or settings it reports on.
"""

from launches import largest

CHOSEN, PRICED, MISSING, NONE = "chosen", "priced only", "missing", "no choice"     # no choice: shown by test to change nothing, or set by the question


def coverage(work, settings, prices, refills, *, jobs=False):
    """[(part, standing, why)] for one searched plan. settings: every choice offered and its options.

    jobs: the plan is a list of timed jobs (window.py, places.py), not passes with fixed buffers (whole_reply.py)."""
    wide = {name for name, options in settings.items() if len(options) > 1}
    has = lambda text: any(text in name for name in wide)
    timed, jobs = jobs, work.get("jobs", {})
    # Jobs that could carry more positions than one, though only one size was left worth trying.
    ruled = {name for name, job in jobs.items() if ("most" in job or "memory" in job) and largest(job) > 1}
    launched = {item["kernel"] for stage in work["stages"] for item in stage["blocks"] if "kernel" in item}
    kinds = {item["kind"] for stage in work["stages"] for item in (stage, *stage["blocks"]) if len(item.get("either", ())) > 1}
    chooses = any("choice" in block for stage in work["stages"] for block in stage["blocks"])
    guessed = any("early_after" in block for stage in work["stages"] for block in stage["blocks"])
    rows = [
        ("weights: card, cartridge or RDRAM", CHOSEN, "four rules and a share kept of each group, not every home"),
        ("weights: blocks a transfer and a card read", CHOSEN, "1 to 4 each"),
        ("landing buffers and card pages", CHOSEN, "bytes of landing space and number of pages" if timed else "number and address"),
        ("landing addresses over time", PRICED, "a whole equal slot for each block, so an address is always free; small ones share a slot") if timed else
        ("landing addresses over time", PRICED, "equal fixed buffers used in turn; other shapes are not tried"),
        ("kept weights that change during a reply", CHOSEN, "more may stay from the second word on, also where the prompt had its working areas; none leaves, and picked ones never stay")
        if has("stay from the second word") else
        ("kept weights that change during a reply", CHOSEN, "in RDRAM from the start or from their first use; no later change is tried")
        if has("when kept weights arrive") else
        ("kept weights that change during a reply", MISSING, "the same weights stay from first word to last"),
        ("what is loaded before the prompt", CHOSEN, "the kept weights, or nothing and each comes at its first use") if has("when kept weights arrive") else
        ("what is loaded before the prompt", NONE, "a cold start was asked for: nothing but the program, and each weight comes at its first use") if "when kept weights arrive" in settings else
        ("what is loaded before the prompt", MISSING, "fixed by the kind of start asked for"),
        ("prompt positions a pass", CHOSEN, "whole prompt, or equal parts one after another; only a whole prompt can run some ahead") if timed and has("positions a pass") else
        ("prompt positions a pass", MISSING, "one pass for the whole prompt") if timed else
        ("prompt positions a pass", CHOSEN, "whole prompt or 2, 3, 4, 8 parts"),
        ("prompt positions running ahead", CHOSEN, "none, or how many go a layer ahead; two groups at most") if has("running ahead") else
        ("prompt positions running ahead", MISSING, "all positions of a pass go together"),
        ("prompt positions a launch", CHOSEN, ", ".join(sorted(jobs))) if has("positions a launch") else
        ("prompt positions a launch", CHOSEN, "one size is best whatever else is chosen: " + ", ".join(sorted(ruled))) if ruled else
        ("prompt positions a launch", MISSING, "no launch jobs described: each position is priced alone"),
        *([("program for the same result", CHOSEN, "; ".join(f"{name}: {len(names)} ways" for name, names in work["options"].items()))]
          if work.get("options") else []),
        ("versions of a program's code", MISSING, "one version and price for each program; a job cannot list several to pick from"),
        ("CPU or RSP", CHOSEN, ", ".join(sorted(kinds))) if kinds else
        ("CPU or RSP", MISSING, "no work offers both processors"),
        ("order: picked items of a stage", CHOSEN, "three rules, not every order") if has("order of the picked items") else
        ("order: picked items of a stage", MISSING if chooses else CHOSEN, "no order offered" if chooses else "nothing is picked"),
        *([("reading likely picks before the choice is made", CHOSEN if guessed else MISSING,
            "the picks list which guesses were right; reads for wrong guesses are not charged" if guessed else
            "no guesses described: every picked weight waits for the choice")] if chooses else []),
        ("order: stages and layers", PRICED, "one rule over the whole reply; every order only inside a window (--part), not yet fed back") if timed else
        ("order: stages and layers", MISSING, "follows the description"),
        ("start times of transfers and launches", PRICED, "set by that rule; free only inside a window (--part)" if timed else
         "each starts as soon as it can; later starts are not tried"),
        ("joined or split work", PRICED, "only between whole programs: " + ", ".join(work["options"]) + "; no step may join or split another") if work.get("options") else
        ("joined or split work", MISSING, "each step is taken as described"),
        ("number format of each weight group", CHOSEN, "formats the description allows") if has("number format") else
        ("number format of each weight group", MISSING, "fixed by the description, which lists no allowed set"),
        ("card request length and shape", PRICED, "blocks a read are chosen; place on the card and reading through gaps are not"),
        ("home of history and tables", CHOSEN, "offered by the description") if has("home of history") else
        ("home of history and tables", MISSING, "fixed bytes in the description" if work.get("ram_fixed") else "the description does not list them"),
        ("RSP instruction memory", CHOSEN, "which programs stay and which leave, exactly, for the order the RSP runs them in") if jobs and any(
            "load_us" in job for job in work.get("jobs", {}).values()) else
        ("RSP instruction memory", CHOSEN, "programs kept loaded") if has("code kept loaded") else
        ("RSP instruction memory", MISSING, "no program load times described"),
        ("RSP data memory", PRICED if jobs or launched else MISSING,
         "inside each kernel's price; its layout is not chosen" if jobs or launched else "no kernels named"),
        ("CPU caches", *((PRICED, f'refills from {refills["source"]}; addresses are not chosen')
                         if refills["standing"] == "priced" else (MISSING, refills["why"]))),
        ("RDRAM banks and open rows", PRICED, "inside measured transfer, kernel and refill prices; addresses are not chosen"),
        ("cached or uncached access and write-back", MISSING, "inside measured CPU work as built; no other way is offered"),
        ("memory and bus time for display and sound", PRICED, "set aside by the description") if work.get("reserved") else
        ("memory and bus time for display and sound", MISSING, "nothing is set aside"),
        ("cartridge memory banks", CHOSEN, "bank of each card page" + (", and the page each read takes" if timed else "")) if has("cartridge bank of each card page") else
        ("cartridge memory banks", PRICED if getattr(prices, "bank", None) else MISSING, "no bank choice offered with these prices"),
        ("cartridge memory rows", NONE, prices.bank["rows"]) if (getattr(prices, "bank", None) or {}).get("rows") else
        ("cartridge memory rows", MISSING, "no price by row"),
        ("polls and interrupts", CHOSEN, "how transfers start: " + ", ".join(next(options for name, options in settings.items() if "how transfers start" in name)))
        if has("how transfers start") else
        ("polls and interrupts", PRICED, "inside measured CPU work; moments are not chosen"),
    ]
    return [dict(part=part, standing=standing, why=why) for part, standing, why in rows]


def lines(rows):
    left = [row for row in rows if row["standing"] not in (CHOSEN, NONE)]
    head = "covers the whole machine" if not left else f"partial plan: {len(left)} of {len(rows)} parts are not chosen"
    return [head, *(f'  {row["standing"]:11} {row["part"]}: {row["why"]}' for row in rows)]
