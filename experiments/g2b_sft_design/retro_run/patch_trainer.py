#!/usr/bin/env python3
"""Make train_t64cs_retro.py from train_t64cs.py: add --init-from (weights only, step 0, fresh AdamW)."""
import sys
src, dst = sys.argv[1:3]
s = open(src, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
rep('    ap.add_argument("--no-resume", action="store_true")',
    '    ap.add_argument("--no-resume", action="store_true")\n    ap.add_argument("--init-from", type=Path, default=None, help="retro run: load weights from this ckpt, step 0, fresh optimizer")')
rep('    main_to_replay = False\n    if replay_fork and ck is None:',
    '    main_to_init = False\n    if args.init_from is not None and ck is None:\n        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)\n        resume_path = args.init_from\n        main_to_init = True\n    main_to_replay = False\n    if replay_fork and ck is None:')
rep('if not args.reset_optimizer and not main_to_sft and not main_to_replay:', 'if not args.reset_optimizer and not main_to_sft and not main_to_replay and not main_to_init:')
rep('start_step, tokens_seen = ((0, 0) if main_to_replay else', 'start_step, tokens_seen = ((0, 0) if (main_to_replay or main_to_init) else')
rep('if not (main_to_sft or main_to_replay) and (saved_schedule', 'if not (main_to_sft or main_to_replay or main_to_init) and (saved_schedule')
open(dst, "w", encoding="utf-8").write(s)
