"""Create a separately retained guarded copy of the previous HOST audit."""
from pathlib import Path

here = Path(__file__).resolve().parent
source = (here / 'audit_ce_v2.py').read_text()
source = source.replace('from router_v2 import route_top1\n', 'from router_v2 import route_top1\nfrom route_audit_v2 import compare_routes\n')
start = source.index('def all_flips(')
end = source.index('def main():', start)
source = source[:start] + source[end:]
source = source.replace("run=HERE/'ce_graph_audit_v2'", "run=HERE/'ce_graph_audit_guarded_v2'")
source = source.replace("harness_hash=sha_file(__file__); binding_hash=sha_file(BINDING)", "harness_hash=sha_file(__file__); binding_hash=sha_file(BINDING)\n guard_hash=sha_file(HERE/'route_audit_v2.py')")
source = source.replace('flips=all_flips(ref.routes,candidate.routes)', 'flips,margin_pass=compare_routes(ref.routes,candidate.routes)')
source = source.replace("'dynamic':ga.summarize_logits(rlog,clog),'route_total':sum(x['ids'].numel() for x in ref.routes),'flips':flips}", "'dynamic':ga.summarize_logits(rlog,clog),'route_total':sum(x['ids'].numel() for x in ref.routes),\n   'reference_calls':len(ref.routes),'candidate_calls':len(candidate.routes),'margin_pass':margin_pass,'flips':flips}")
source = source.replace("if sha_file(__file__)!=harness_hash or sha_file(BINDING)!=binding_hash:", "if sha_file(__file__)!=harness_hash or sha_file(BINDING)!=binding_hash or sha_file(HERE/'route_audit_v2.py')!=guard_hash:")
source = source.replace("'binding_sha256':binding_hash,'harness_sha256':harness_hash,", "'binding_sha256':binding_hash,'harness_sha256':harness_hash,'guard_sha256':guard_hash,")
source = source.replace("'margin_pass':all(f['reference_margin']<0.01 for x in results for f in x['flips'])", "'margin_pass':all(x['margin_pass'] for x in results)")
assert 'all_flips' not in source and 'compare_routes(ref.routes,candidate.routes)' in source
(here / 'audit_ce_guarded_v2.py').write_text(source)
