"""Build mixed v6 on the console SDK or run the N1 host planner with the n1-host subcommand."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'tinybrain'
REPO = HERE.parents[2]
DEFAULT = HERE / 'development' / 'v6' / 'bundle.json'


def select_retention_bundle(manifest):
    """Price intact linked placements from declared, pre-choice phase-1 demand."""
    import math
    from fractions import Fraction
    from codesign.tick_e2e.joint_horizon import select_rows
    from joint_placement_v8 import _model, load as load_placement
    from joint_placement_reader import layout_c
    from token_search_v6 import prefix_costs
    manifest = manifest.resolve()
    spec = json.loads(manifest.read_text())
    if (spec.get('schema') != 'tick-retention-bundles-v1' or
            spec.get('demand_scope') not in ('offline-calibration', 'prechoice-binding') or
            not spec.get('demand_source') or len(spec.get('bundles', ())) != 2):
        raise ValueError('explicit pre-choice retention demand required')
    if (type(spec.get('decisions')) is not int or spec['decisions'] < 1 or
            not isinstance(spec.get('seconds'), (int, float)) or isinstance(spec['seconds'], bool) or
            not math.isfinite(spec['seconds']) or spec['seconds'] < 0):
        raise ValueError('invalid horizon or timeout')
    setup = spec.get('setup_ticks')
    if (spec.get('setup_basis') != 'per-reserved-slot' or not isinstance(setup, dict) or
            any(type(setup.get(k)) is not int or setup[k] < 0
                                         for k in ('partial', 'whole'))):
        raise ValueError('explicit partial and whole setup prices required')
    service = spec['service']
    if (any(not isinstance(service.get(k), (int, float)) or isinstance(service[k], bool) or
            not math.isfinite(service[k]) or service[k] <= 0 for k in ('hz','sd_Bps','pi_Bps')) or
            any(type(service.get(k)) is not int or service[k] < 1 for k in ('pages','landings')) or
            any(type(service.get('use', {}).get(k)) is not int or service['use'][k] < 0
                for k in ('gate','down','activation'))):
        raise ValueError('complete finite retention service prices required')
    grant = (manifest.parent / spec['grant']).resolve()
    paths = [(manifest.parent / name).resolve() for name in spec['bundles']]
    if len(set(paths)) != len(paths):
        raise ValueError('duplicate retention bundle')
    entries, common_config, common_files = [], None, None
    for bundle in paths:
        config = json.loads(bundle.read_text())
        files = {k:(bundle.parent/v).resolve() for k,v in config['inputs'].items()}
        summary, flags = options(bundle)
        description = json.loads(files['model-description'].read_text())
        placement = load_placement(files['placement'], description=description, grant_path=grant, paired=True)
        from joint_session_v8 import load as load_session
        session = load_session(files['session-plan'], description)
        schedule = json.loads(files['whole-schedule'].read_text())
        if (session.get('credits') != service['pages'] or session.get('lifetime') != 'handback' or
                len(schedule['layout']) != service['landings'] or
                len(schedule.get('rolling_pages', ())) != service['pages']):
            raise ValueError('retention service pages or landings differ from linked session')
        policy = json.loads(files['placement'].read_text())
        policy = policy.get('placement', policy)
        fixed_config = {k:v for k,v in config.items() if k != 'inputs'}
        fixed_files = {k:v.read_bytes() for k,v in files.items() if k != 'placement'}
        if common_config is None:
            common_config, common_files = fixed_config, fixed_files
        elif fixed_config != common_config or fixed_files != common_files:
            raise ValueError('retention bundles differ outside the admitted placement')
        entries.append((bundle, summary, flags, description, placement, policy))
    model = _model(entries[0][3])
    fanout = spec['fanout']
    positions = spec['positions']
    if len(fanout) != len(model['expert_layers']) or len(positions) != len(fanout):
        raise ValueError('incomplete phase-1 fanout')
    cuts, ranked = {}, []
    for layer, (fan, shape) in enumerate(zip(fanout, model['expert_layers'], strict=True)):
        if len(fan) != model['experts'] or any(type(v) is not int or v < 0 for v in fan):
            raise ValueError('invalid phase-1 fanout')
        n, rem = divmod(sum(fan), model['top_k'])
        if (not n or rem or type(positions[layer]) is not int or positions[layer] != n or
                any(type(v) is not int or not 0 <= v <= n for v in fan)):
            raise ValueError('invalid phase-1 fanout')
        ranked.append([Fraction(v, n) for v in sorted(fan, reverse=True)])
        cuts[layer] = [next(i for i,p in enumerate(shape['request_extents']) if p['role'] == 'down')]
    costs = prefix_costs(model, cuts, service)
    scale = math.lcm(*(v.denominator for row in ranked for v in row))
    rows, warm, once = [], [], []
    for bundle, summary, flags, description, checked, plan in entries:
        saving, initial = Fraction(0), 0
        for layer, (start, stop) in enumerate(zip(checked.starts, checked.starts[1:])):
            end = len(model['expert_layers'][layer]['request_extents'])
            for rank, slot in enumerate(checked.slots[start:stop]):
                cut = slot.resident_packets or end
                if cut not in costs[layer]:
                    raise ValueError('unsupported admitted prefix cut')
                saving += ranked[layer][rank] * (costs[layer][0]-costs[layer][cut])
                initial += setup['whole' if cut == end else 'partial']
        miss = model['top_k'] * sum(costs[i][0] for i in range(len(costs)))
        ticks = Fraction(miss) - saving
        if ticks < 0:
            raise ValueError('invalid retention service price')
        warm.append(ticks)
        once.append(initial)
        rows.append(dict(wall=int((ticks * spec['decisions'] + initial)*scale),
                         windows=[], issues=[], early=False, metrics={}))
    result = select_rows(rows, {'wall':1}, spec['seconds'])
    index = result['index'] if result['status'] == 'OPTIMAL' else 0
    info = dict(measurement='modeled', scope=spec['demand_scope'], source=spec['demand_source'],
                status=result['status'], index=index, decisions=spec['decisions'],
                reason=('timeout keeps incumbent' if result['status'] != 'OPTIMAL' else
                        'incumbent on tie' if index == 0 and rows[0]['wall'] == rows[1]['wall'] else
                        'minimum modeled admitted elapsed'),
                common_costs='equal prefill, handback and non-expert costs canceled; expert timelines include PI',
                setup_basis='per-reserved-slot',
                warm_ticks=[float(x) for x in warm], setup_ticks=once,
                scaled_totals=[row['wall'] for row in rows], scale=scale,
                break_even=[max(0.0, float(Fraction(once[i]-once[0], 1)/(warm[0]-warm[i])))
                            if warm[0] > warm[i] else None for i in range(len(rows))])
    bundle, summary, flags, *_ = entries[index]
    layout_c(entries[index][4], quota_floor=4, peer=entries[1-index][4])
    peer = entries[1-index][0]
    peer_doc = json.loads(peer.read_text())
    peer_placement = (peer.parent/peer_doc['inputs']['placement']).resolve()
    if '--placement-grant' in flags or '--placement-peer' in flags:
        raise ValueError('retention inputs already contain a grant or peer override')
    return bundle, dict(summary, retention_selection=info), [*flags, '--placement-grant', str(grant),
                                                            '--placement-peer', str(peer_placement)]


def workload_info(path, *, active_demand=False):
    from joint_workload_v6 import load
    from plan_measurements import _identity
    workload = load(path, active_demand=active_demand)
    return dict(name=workload.name, position=workload.position, cap=workload.cap,
                prompt_id=_identity(workload.prompt))


def check_binding(info, binding):
    """Nondefault observations and guest prompt must identify the same workload."""
    if binding is None:
        if info is not None:
            raise ValueError("workload requires a matching route binding")
        return
    if info is None and binding.resolve() not in (HERE / "v6_decision_inputs.json",
                                                  HERE / "development/v6/calibration/binding.json"):
        raise ValueError("alternate route binding requires a workload")
    if json.loads(binding.read_text()).get("workload_info") != info:
        raise ValueError("route binding does not match workload identity")


def select_credit_bundle(manifest, *, sizing=False):
    """Select among complete, matched linked bundles under explicit current demand."""
    from cart_pages_v6 import page_spans
    from codesign.tick_e2e.prefix_timeline import PacketTime
    from joint_placement_v8 import load as load_placement
    from joint_queue_v8 import envelope
    from joint_session_v8 import FAST_SD, load as load_session
    from whole_queue_v6 import select_credit

    manifest = manifest.resolve()
    spec = json.loads(manifest.read_text())
    if (spec.get('schema') != 'tick-credit-bundles-v1' or not spec.get('bundles') or
            not isinstance(spec.get('demand_source'),str) or not spec['demand_source'].strip()):
        raise ValueError('missing credit bundle candidates')
    guest_mode = spec.get('guest_mode')
    if guest_mode not in (None, 'q6-down-pair'):
        raise ValueError('unknown credit guest mode')
    def path(value):
        return (manifest.parent / value).resolve()
    def contents(bundle):
        config = json.loads(bundle.read_text())
        if config.get('schema') != 'tinybrain-development-v1' or not config.get('strict_tickets'):
            raise ValueError('credit selection requires a strict linked bundle')
        paths = {k:(bundle.parent/v).resolve() for k,v in config['inputs'].items()}
        for key in ('placement','whole-schedule','model-description','session-plan','split-schedule'):
            if key not in paths or not paths[key].is_file():
                raise ValueError('missing linked credit input: '+key)
        return config, paths
    bundle_paths = [path(x) for x in spec['bundles']]
    if len(set(bundle_paths)) != len(bundle_paths):
        raise ValueError('duplicate credit bundle')
    envelope_bundle = path(spec['envelope'])
    _, envelope_paths = contents(envelope_bundle)
    full = json.loads(envelope_paths['whole-schedule'].read_text())
    if len(full['rolling_pages']) != 8 or not set(full['rolling_pages']) <= set(spec['granted_pages']):
        raise ValueError('common eight-page envelope exceeds the grant')
    exports, entries = [], []
    common_config = common_files = common_policy = common_whole = common_session = None
    for bundle in bundle_paths:
        config, paths = contents(bundle)
        # Reconciliation verifies the whole policy, linked windows, split and reader inputs.
        summary, flags = options(bundle, sizing=sizing)
        description = json.loads(paths['model-description'].read_text())
        if guest_mode == 'q6-down-pair':
            from joint_imem_v8 import load as load_imem
            from linked_pages_v8 import q6_down_choice
            program = json.loads(paths['imem-plan'].read_text())
            program = program.get('program', program)
            q6_down_choice(dict(program, q6_down_backing='scheduled'), description)
            binding = load_imem(paths['imem-plan'], description)
            if (binding.strip_backing != 'scheduled' or binding.q4s_backing != 'qw' or
                    binding.pages[7] not in ('q6', 'strip') or 'strip' in binding.pages[:7]):
                raise ValueError('Q6D pair requires scheduled strip, Q4W and role 7')
        whole = json.loads(paths['whole-schedule'].read_text())
        policy = json.loads(paths['placement'].read_text())
        selected_session = load_session(paths['session-plan'],description)
        pages = whole['rolling_pages']
        if (selected_session.get('credits') != len(pages) or
                selected_session.get('lifetime') != 'handback' or
                selected_session.get('sd_receive') != FAST_SD or not config.get('observe')):
            raise ValueError('credit and linked split session differ')
        envelope(whole,full)
        placement = load_placement(paths['placement'],description=description)
        page_spans(placement,full['rolling_pages'],whole['rolling_domain'])
        fixed_config = {k:v for k,v in config.items() if k != 'inputs'}
        fixed_files = {k:v.read_bytes() for k,v in paths.items()
                       if k not in ('placement','whole-schedule','session-plan')}
        fixed_policy = {k:v for k,v in policy.items() if k != 'groups'}
        fixed_whole = {k:v for k,v in whole.items() if k not in ('groups','rolling_pages')}
        fixed_policy['groups'] = [g for g in policy['groups'] if not g['id'].endswith('.bypass')]
        fixed_whole['groups'] = [g for g in whole['groups'] if not g['id'].endswith('.bypass')]
        fixed_session = {k:v for k,v in selected_session.items() if k != 'credits'}
        if common_config is None:
            common_config,common_files,common_policy,common_whole,common_session = (
                fixed_config,fixed_files,fixed_policy,fixed_whole,fixed_session)
        elif (fixed_config != common_config or fixed_files != common_files or
              fixed_policy != common_policy or fixed_whole != common_whole or
              fixed_session != common_session):
            raise ValueError('credit bundles differ outside the rolling choice')
        groups = [g for g in whole['groups'] if g['id'].endswith('.bypass')]
        export = {k:whole[k] for k in ('image','layout','rolling_pages','rolling_domain')}
        export['groups'] = groups
        exports.append(export)
        entries.append((bundle,summary,flags,placement))
    prices = {}
    for key, price in spec['prices'].items():
        prices[key] = dict(price,packets=[PacketTime(**p) for p in price['packets']])
    result = select_credit(exports,spec['demand'],prices,objective=spec['objective'],
                           placement=entries[0][3],granted_pages=spec['granted_pages'],
                           granted_landings=spec['granted_landings'],
                           eligible_depths=spec['eligible_depths'],seconds=spec['seconds'])
    bundle, summary, flags, _ = entries[result['index']]
    credit = {k:v for k,v in result.items() if k != 'selected'}
    credit.update(demand_source=spec['demand_source'],depth=len(result['selected']['rolling_pages']),
                  bundle=str(bundle), guest_mode=guest_mode)
    summary = dict(summary,credit_selection=credit)
    flags = [*flags,'--queue-envelope',str(envelope_paths['whole-schedule'])]
    return bundle, summary, flags


def _kernel_span(span):
    return (isinstance(span, (list, tuple)) and len(span) == 2
            and all(type(n) is int for n in span)
            and 0x80000000 <= span[0] < span[1] <= 0x80800000)


def _queue_document(path, image, grant=None):
    """Check the whole guarded envelope. bind_pages rechecks the chosen placement."""
    from types import SimpleNamespace
    from cart_pages_v6 import page_spans
    full = json.loads(path.read_text())
    pages, domain = full["rolling_pages"], full["rolling_domain"]
    if (full["image"] != image or not isinstance(pages, list) or len(pages) != 8
            or not isinstance(domain, dict) or not domain.get("grants")
            or set(domain) - {"grants", "reservations"}):
        raise ValueError("invalid eight-page queue")
    empty = SimpleNamespace(slots=())
    page_spans(empty, pages, domain)
    if grant is not None:
        spans = [grant] if grant and type(grant[0]) is int else grant
        page_spans(empty, pages, dict(domain, grants=spans))


def select_kernel_offers(*, info, binding_doc, binding_dir, kernel, incumbent, image,
                         session, resolve, kernel_grants=None):
    """Bind nondefault inputs independently. The linked selectors still choose the arms."""
    from joint_session_v8 import FAST_SD

    if (not isinstance(info, dict) or not isinstance(binding_doc, dict)
            or binding_doc.get("workload_info") != info
            or not isinstance(image, str) or not image):
        raise ValueError("invalid workload binding or image")
    offers = binding_doc.get("kernel_offers", {})
    grants = binding_doc.get("kernel_grants", {}) if kernel_grants is None else kernel_grants
    if not isinstance(offers, dict) or not isinstance(grants, dict):
        raise ValueError("invalid kernel offers or grants")
    eligible, effective, reasons = {}, {}, {}
    credits = session.get("credits") if isinstance(session, dict) else None
    hz = binding_doc.get("clock_hz", 46875000)

    def matched(key):
        offer = offers[key]
        grant = grants.get(key)
        if (not isinstance(offer, dict) or offer.get("workload_info") != info
                or offer.get("image") != image or not grant or offer.get("grant") != grant
                or (key != "queue" and not _kernel_span(grant))):
            raise ValueError("stale binding or grant")
        return offer

    def supplied(key, field):
        name = matched(key)[field]
        if not isinstance(name, str) or not name:
            raise ValueError("invalid offer path")
        return (binding_dir / name).resolve()

    # Cartridge addresses and guards have different geometry from RDRAM.
    if type(credits) is int and credits in (4, 8) and session.get("lifetime") == "handback":
        try:
            path = (supplied("queue", "queue_envelope") if "queue" in offers
                    else resolve(kernel["queue_envelope"]))
            if "queue" in grants and not grants["queue"]:
                raise ValueError("missing queue grant")
            _queue_document(path, image, grants.get("queue"))
        except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, TypeError, IndexError):
            reasons["queue"] = "missing or incompatible guarded queue"
        else:
            eligible["queue"] = dict(queue_envelope=str(path))
            effective.update(eligible["queue"])
    else:
        reasons["queue"] = "requires four or eight credits through handback"

    # expand_offers loads only the exact registered router row on an alternate workload.
    # The router shell requires an admitted queue and the confidence implementation.
    if "queue" in eligible:
        try:
            table = json.loads(resolve(kernel["price_table"]).read_text())
            row, = (r for r in table["router_workloads"] if r["workload_info"] == info)
            grant = row["grant"]
            columns = table["router"]["columns"]
            if (hz != 46875000 or table["clock_hz"] != hz or not _kernel_span(grant)
                    or table["router_kind"] != "modeled"
                    or not isinstance(table["basis"]["router"], str) or not table["basis"]["router"].strip()
                    or grant != grants.get("router", grant)
                    or not resolve(kernel["router_confidence"]).is_file()
                    or not isinstance(columns, list) or len(set(columns)) != len(columns)
                    or not set("tile layer rows cpu pack cert rsp rescore fallback close reload other".split()) <= set(columns)
                    or not isinstance(row["values"], list) or not row["values"]
                    or any(not isinstance(r, list) or len(r) != len(columns)
                           or any(type(x) is not int or x < 0 for x in r) for r in row["values"])):
                raise ValueError("unusable router offer")
        except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, TypeError):
            reasons["router"] = "missing matched router prices, certificate or grant"
        else:
            eligible["router"] = dict(grant=grant)
            effective.update(price_table=kernel["price_table"],
                             router_confidence=kernel["router_confidence"], router_grant=grant)
    else:
        reasons["router"] = "router shell requires an admitted queue"

    if "activation" not in offers:
        reasons["activation"] = "no matched activation offer"
    elif credits != 4:
        reasons["activation"] = "requires four rolling credits"
    elif "router" not in eligible:
        reasons["activation"] = "requires a joined router workspace"
    else:
        try:
            from benchmarks.n64.tinybrain_packed_kernels.activation_plan import _prices
            from v6_tile_geometry import tile_capacity
            path = supplied("activation", "ap_prices")
            prices = json.loads(path.read_text())
            rows = prices["rows"]
            policy = offers["activation"].get("ap_policy", "selected")
            if (grants["activation"] != eligible["router"]["grant"]
                    or prices["clock_hz"] != hz or prices["prompt"] != info["position"]
                    or prices["steps"] != info["cap"] or policy != "selected"
                    or not isinstance(rows, list) or not rows
                    or info["position"] > tile_capacity()
                    or info["position"] + info["cap"] + 1 > 128
                    or any(not isinstance(row[arm], dict) or not row[arm].get("kernel_ticks")
                           for row in rows for arm in ("cpu", "rsp"))):
                raise ValueError("incompatible activation prices")
            _prices(prices, dict(prompt=info["position"], steps=info["cap"],
                                 layers=12, tiles=(info["position"],)))
        except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, TypeError, AttributeError):
            reasons["activation"] = "missing or incompatible activation prices or grant"
        else:
            eligible["activation"] = dict(ap_prices=str(path), ap_policy=policy)
            effective.update(eligible["activation"])

    dense = None
    if "dense" in offers:
        try:
            candidate = matched("dense")["dense_incumbent"]
            if (type(candidate["offset"]) is not int or candidate["offset"] < 0
                    or type(candidate["early"]) is not bool
                    or type(candidate["margin_ticks"]) is not int or candidate["margin_ticks"] < 0
                    or not isinstance(candidate["rom"], str) or not candidate["rom"]):
                raise ValueError("invalid dense candidate")
        except (ValueError, KeyError, TypeError):
            reasons["dense"] = "incompatible dense incumbent or grant"
        else:
            dense = dict(candidate, grant=grants["dense"])
            eligible["dense"] = dict(dense_incumbent=dense)
    else:
        reasons["dense"] = "no matched dense incumbent"

    # planner_kernel_choices._value currently admits only default-workload prices.
    reasons["value"] = "no alternate-workload V selector"
    # Q6H is an inline offer. Its price and whole-epoch leases are decided
    # only after lowering against the chosen program and live occupancy.
    if eligible and "q6h" in kernel:
        effective["q6h"] = kernel["q6h"]
    seed = dict(incumbent, v_kernel="v-a12-stock")
    seed.pop("dense_incumbent", None)
    exclusions = [f"{key}: {reason}" for key, reason in reasons.items()]
    return dict(kernel=effective if eligible else None, incumbent=seed,
                dense_incumbent=dense, sd_profile=FAST_SD if "queue" in eligible else None,
                exclusions=exclusions, reasons=reasons, eligible=eligible, keep=bool(eligible))


def produce(config, out, *, producer=None, bind=None, link=None, ring_issue=None, q4s_backing=None, sd_profile=None,
            observe=None, split_cache=False, issue_model=None, head_strip=None, route_cpu=None,
            workload=None, binding=None):
    """Run the selected planners, then reconcile the actual generated inputs before link."""
    if head_strip is not None and not link:
        raise ValueError("selecting a head strip requires the sized link")
    config, out = config.resolve(), out.resolve()
    spec = json.loads(config.read_text())
    if spec['schema'] != 'tinybrain-search-v1' or spec['adapter'] != 'mixed-v6':
        raise ValueError('unsupported planner description')
    if out.exists():
        raise ValueError('choose a fresh planner output directory')
    params = dict(spec['options'])
    # A default observed link can size the guest but cannot grant its final buffer.
    sizing = link is None
    # options() binds --rolling-cache-strip with scale=True and the RSP
    # selector for this mixed-v6 producer. Split readers are bound separately.
    params['dense_cache'] = 4
    info = workload_info(workload, active_demand=params.get('active_demand', False)) if workload is not None else None
    check_binding(info, binding)
    if info is not None:
        params['position'] = info['position']
    from v6_tile_geometry import first_tile_rows
    cut = first_tile_rows(params, params.get('position'))
    if route_cpu is None:
        route_cpu = spec.get('route_cpu')
    stock_router = route_cpu == 'stock'
    if stock_router:
        route_cpu = None
    if route_cpu not in (None, 'paired'):
        raise ValueError('unknown CPU router implementation')
    if observe is None:
        observe = spec.get('observe', False)
    if ring_issue is not None:
        params['ring_issue'] = ring_issue
    if q4s_backing is not None:
        params['q4s_backing'] = q4s_backing
    if issue_model is not None:
        params['issue_model'] = json.loads(issue_model.read_text())
    if sd_profile is not None:
        params['sd_profile'] = sd_profile
    def resolve(path):
        return (config.parent / path).resolve()
    if params.get("text_placement", {}).get("prices"):
        offer = params["text_placement"]
        params["text_placement"] = dict(offer, prices=str(resolve(offer["prices"])))
    kernel = spec.get("kernel_options")
    incumbent = spec.get("kernel_incumbent")
    # A standalone activation offer must not seed or resize the ordinary solve.
    independent_q6h = kernel is not None and set(kernel) == {"q6h"}
    if independent_q6h:
        kernel = incumbent = None
    exclusions = []
    if incumbent:
        for incompatible, reason in (
                (not observe, "requires observation"),
                (split_cache, "split cache control"),
                (stock_router, "stock CPU router control"),
                (binding is not None and info is None, "different binding"),
                (ring_issue not in (None, "lookahead"), "different issue policy"),
                (q4s_backing not in (None, "qw"), "different Q4 backing"),
                (sd_profile not in (None, "auto", "step5r2-phase4") or issue_model, "different service model"),
                (head_strip not in (None, "auto", "scheduled"), "different head strip"),
                (os.environ.get("T64_STEP5_BANK"), "stock bank splice")):
            if incompatible:
                exclusions.append(reason)
        if exclusions:
            kernel = None
            print("kernel offers excluded:", ", ".join(exclusions), file=sys.stderr)
        else:
            kernel_inputs_available(config, spec, alternate=info is not None)
            if info is not None:
                choice = select_kernel_offers(
                    info=info, binding_doc=json.loads(binding.read_text()), binding_dir=binding.parent,
                    kernel=kernel or {}, incumbent=incumbent, resolve=resolve,
                    image=json.loads(resolve(params["model_description"]).read_text())["image"],
                    session=json.loads(resolve(params["session_plan"]).read_text())["selected"])
                kernel, incumbent = choice["kernel"], choice["incumbent"]
                independent_q6h = kernel is None and "q6h" in spec.get("kernel_options", {})
                exclusions.extend(choice["exclusions"])
                params.pop("dense_incumbent", None)
                if choice["dense_incumbent"] is not None:
                    params["dense_incumbent"] = choice["dense_incumbent"]
                if choice["sd_profile"] is not None:
                    params["sd_profile"] = choice["sd_profile"]
            else:
                params["dense_incumbent"] = incumbent["dense_incumbent"]
            if kernel is not None:
                link = link or resolve(incumbent["link"])
                head_strip = None
                route_cpu, ring_issue = "paired", "lookahead"
                params.update(q4s_backing="qw", ring_issue=ring_issue)
    if kernel is not None:
        if "t4_prices" in kernel or "t5_prices" in kernel:
            raise ValueError("T4 and T5 use the joint v_prices comparison")
        from router_choice_v6 import default_workload
        if info is None:
            default = default_workload()
            prompt, steps = len(default.prompt), default.cap
        else:
            prompt, steps = info["position"], info["cap"]
        if params["position"] != prompt:
            raise ValueError("kernel choices require the guest's actual prompt")
        kernel = dict(kernel, prompt=prompt, steps=steps,
                      workload=str(workload.resolve()) if workload else None)
        for key in ("queue_envelope", "router_confidence", "router_prices", "ap_prices",
                    "v_prices", "v_evidence", "price_table", "schedule_table"):
            if kernel.get(key):
                kernel[key] = str(resolve(kernel[key]))
        params["kernel_options"] = kernel
    import plan_measurements as measurements
    tables = json.loads(resolve(spec['measurements']).read_text()) if 'measurements' in spec else None
    if link is None and observe and spec.get('observed_link'):
        link = resolve(spec['observed_link'])
        if tables and not workload and cut is None and spec.get('observed_alternatives'):
            links = [link, *map(resolve, spec['observed_alternatives'])]
            link = measurements.choose_link(links, tables, params, observed=observe, split_cache=split_cache)
            head_strip = 'auto'
    paths = {key: resolve(spec[key]) for key in ('timed', 'lane', 'link', 'score')}
    if link:
        paths['link'] = link.resolve()
    for key in ('imem_plan', 'session_plan', 'model_description', 'producer_evidence', 'dense_contacts'):
        if key in params:
            params[key] = resolve(params[key])
    if 'position' not in params:
        raise ValueError('the known prompt length is required')
    offsets = spec.get('offsets')
    fixed_offset = os.environ.get("T64_STEP5_OFFSET")
    if fixed_offset is not None:
        from joint_precision_v8 import MAX_OFFSET
        shift = int(fixed_offset, 0)
        if shift < 0 or shift > MAX_OFFSET or shift % 64:
            raise ValueError("invalid step5r2 offset")
        offsets = [shift]
    if offsets is not None and (not offsets or any(type(x) is not int or x < 0 for x in offsets)):
        raise ValueError('invalid landing offsets')
    if producer is None:
        from planner_producer import produce as producer
    if bind is None:
        from token_inputs import TokenInputs
        bind = TokenInputs.deployed
    # No prompt answers or routes are passed to the offline selector.
    source = {'binding': resolve(spec['binding'])} if 'binding' in spec else {}
    if binding is not None:
        source['binding'] = binding.resolve()
    inputs = bind(paths['timed'], paths['lane'], routes=(), landing_count=2,
                  offsets=None if offsets is None else tuple(offsets), **source)
    if link:
        import planned_session
        out.mkdir(parents=True)
        if kernel is not None and incumbent:
            from joint_kernel_choices import expand_offers, seed_program
            params["kernel_options"] = kernel = expand_offers(kernel, out)
            params["imem_plan"] = seed_program(params["imem_plan"], inputs.description, incumbent, out)
        resized = {"q4s": "qw"} if params.get("q4s_backing") == "qw" else {}
        params['imem_plan'] = planned_session.rebind(params['imem_plan'], inputs.description,
                                                       paths['link'], out, head_strip=head_strip, **resized)
    # solve() returns its last generated candidate. Keep only that candidate's
    # in-memory dense trace, outside the JSON audit and the solver arguments.
    dense_capture = {}
    def assemble(*, out, options):
        if 'history' in spec:
            # V → O may straddle attention only if its KV reads stay local.
            # Use the actual link's choice, not the requested context length.
            import planned_session
            out.mkdir(parents=True, exist_ok=True)
            history = planned_session.history(spec['history'], paths['link'], out)
            options = dict(options, local_history_capacity=planned_session.read_history(history).capacity)
        dense_capture.clear()
        extra = {"dense_capture": dense_capture} if kernel is not None else {}
        files, audit = producer(inputs=inputs, out=out, options=options, **paths, **extra)
        if 'lifecycle' in spec:
            files['lifecycle'] = resolve(spec['lifecycle'])
        if 'history' in spec:
            files['history-plan'] = history
        return files, audit

    table = context = None
    if tables is not None:
        context = measurements.context(paths['link'], params, observe, split_cache)
        if cut is not None:
            context['first_tile_rows'] = cut
        if workload is not None:
            # Equal prompt lengths need not visit the same experts.
            context['workload'] = info
        table = measurements.compatible(tables, context)
        if fixed_offset is not None or route_cpu is not None:
            # Reuse the compatible feature seed only. A different layout or router is unmeasured.
            table = dict(table, programs=[])
        if (getattr(inputs, 'incumbent', None) or {}).get('exposed_issue_ticks'):
            # The measured archive has no per-matrix costs. Preserve only
            # compatible kernel and transport choices as an unpriced seed.
            table = dict(table, programs=[])
    files, audit = measurements.solve(assemble, table=table, context=context, options=params, out=out)
    if exclusions:
        audit["kernel_exclusions"] = exclusions
    doc = dict(schema='tinybrain-development-v1', strict_tickets=True,
               inputs={key: os.path.relpath(p, out) for key, p in files.items()})
    if workload is not None:
        doc.update(workload=os.path.relpath(workload.resolve(), out), workload_info=info)
        audit['workload'] = info
    if binding is not None:
        doc['binding'] = os.path.relpath(binding.resolve(), out)
    if route_cpu is not None:
        doc['route_cpu'] = route_cpu
        audit['route_cpu'] = route_cpu
    if observe:
        doc['observe'] = True
    if audit.get('measurement', {}).get('applied'):
        reference = audit['measurement']['reference']
        doc['reference_rom'] = reference['rom']
        doc['scout_head_strip'] = measurements.head_proposal(tables, context, reference)
    bundle = out / 'bundle.json'
    summary, _ = options(bundle, config=doc)
    if summary.get('strip_backing') == 'stock-padded':
        audit.update({k: summary[k] for k in ('strip_backing', 'strip_upload_bytes', 'strip_slot_bytes')})
    if (summary['candidate'] != audit['candidate'] or summary['slots'] != audit['slots']
            or summary['planned_early_sd'] != audit['early_sd']
            or summary.get('first_tile_rows') != cut or audit.get('first_tile_rows') != cut
            or summary.get('placement_rule') != audit.get('placement_rule')
            or summary.get('early_expert_sd_templates', 0) != audit.get('early_expert_sd_templates', 0)):
        raise ValueError('selected plan and reader inputs disagree')
    (out / 'search.json').write_text(json.dumps(audit, indent=2)+'\n')
    bundle.write_text(json.dumps(doc, indent=2)+'\n')
    # An unseeded workload can keep "auto" after local ring selection.
    # Its per-shape schedule still needs the cross-wave and layout solve.
    if (spec.get("whole_token_seconds") and link and route_cpu == "paired" and
            ring_issue in (None, "auto") and audit.get("ring_issue") in ("auto", "lookahead")):
        from token_search_v6 import lower
        # The sized link must include exactly the controller families we
        # offer here. Old or explicitly supplied links retain their ABI.
        cart_policy = os.environ.get("T64_CART_POLICY") if observe else None
        mode = "attention" if os.environ.get("T64_SCOUT_OUTPUT") == "1" else "solve"
        lower(config,bundle,inputs,paths["timed"],audit,seconds=spec["whole_token_seconds"],
              handoffs=mode if observe else None,cart_policy=cart_policy)
        options(bundle)
        (out / "search.json").write_text(json.dumps(audit,indent=2)+"\n")
    elif observe and route_cpu == "paired":
        # An explicit issue override keeps the sized controller, with no open cuts.
        target = files["whole-schedule"]
        if target.resolve().parent != out:
            raise ValueError("cannot change an external schedule")
        whole = json.loads(target.read_text())
        whole["matrix_handoffs"] = []
        target.write_text(json.dumps(whole,indent=2)+"\n")
        options(bundle)
    if independent_q6h and observe:
        from joint_kernel_choices import standalone_q6h
        standalone_q6h(bundle, spec["kernel_options"]["q6h"], workload, audit)
    if kernel is not None:
        from joint_kernel_choices import bind_pages
        from planner_producer import bind_kernel_choices
        if kernel.get("queue_envelope"):
            bind_pages(files, kernel["queue_envelope"], out)
        doc.pop("reference_rom", None)
        binding_options = params
        if "warm_router" in kernel:
            from joint_warm_router import offer
            binding_options = dict(params, warm_router_sizing=sizing,
                                   kernel_options=offer(kernel, spec["kernel_options"], paths["link"], sizing))
        bind_kernel_choices(files=files, options=binding_options, link=paths["link"], out=out,
                            audit=audit, dense_capture=dense_capture)
        doc["inputs"] = {k:os.path.relpath(p, out) for k,p in files.items()}
        summary, _ = options(bundle, config=doc, warm_sizing=sizing)
        audit["early_sd"] = summary["planned_early_sd"]
        audit["early_expert_sd_templates"] = summary.get("early_expert_sd_templates", 0)
        bundle.write_text(json.dumps(doc, indent=2)+"\n")
        (out/"search.json").write_text(json.dumps(audit, indent=2)+"\n")
    if params.get("text_placement", {}).get("prices") and kernel is not None:
        from planner_producer import bind_text_placement
        bind_text_placement(files=files, options=params, out=out, audit=audit, bundle=bundle)
        doc["inputs"]["text-placement"] = os.path.relpath(files["text-placement"], out)
        options(bundle, config=doc, warm_sizing=sizing)
        bundle.write_text(json.dumps(doc, indent=2)+"\n")
        (out/"search.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(dict(bundle=str(bundle), search=audit), sort_keys=True), flush=True)
    return bundle


def _count_chunk(chunk):
    from joint_split_schedule import validate_actions
    rows, count = chunk['actions'], chunk['count']
    if chunk['backend'] == 'compound' and rows == []:
        return 0, 0
    if chunk['backend'] != 'split':
        raise ValueError('unknown split backend or unexpected actions')
    validate_actions(count, rows)
    early = sum(row[1] == 'SD_ISSUE' and i > 0 and rows[i-1][1] == 'PI_JOIN_RESTORE'
                for i, row in enumerate(rows))
    return count, early


def reconcile_split(split, cold, waves):
    if (split['schema'] != 'tick-split-v1' or split['image'] != cold['image']
            or split['landing'] != cold['landing']):
        raise ValueError('split schedule differs from the cold link')
    streams = {(w['layer'], w['role']): len(w['packets']) for w in waves}
    pending = {}
    for g in cold['groups']:
        key = g['layer'], g['role']
        if key in streams:
            if streams.pop(key) != len(g['requests']) or g['id'] in pending:
                raise ValueError('mismatched dense stream')
            pending[g['id']] = len(g['requests'])
    if streams or len(pending) != len(waves):
        raise ValueError('missing or duplicated matrix')
    if "attention_runs" in split:
        from joint_split_schedule import selected_tables
        split, cold = selected_tables(split, cold, ((w["layer"], w["role"]) for w in waves))
        pending = {g["id"]: len(g["requests"]) for g in cold["groups"] if g["id"] in pending}
    placed = dict.fromkeys(pending, 0)
    packets = early = 0
    for chunk in split['chunks']:
        key, first, count = chunk['id'], chunk['first'], chunk['count']
        if (type(first) is not int or placed.get(key) != first or type(count) is not int
                or not 0 < count < 256 or first + count > pending[key]):
            raise ValueError('split chunks must partition the corresponding cold packets')
        placed[key] += count
        n, e = _count_chunk(chunk)
        packets += n
        early += e
    if not pending or placed != pending:
        raise ValueError('incomplete dense cold schedule')
    result = dict(split_packets=packets, planned_early_sd=early)
    if 'experts' not in split:
        return result
    # Templates are repeated only for experts that actually win a fill at runtime.
    roles = {}
    for g in cold['groups']:
        if g['role'] in ('gate', 'up', 'down'):
            roles.setdefault(g['layer'], []).extend(
                (p['ordinal'], g['role']) for p in g['requests'])
    if (not roles or sorted(roles) != list(range(len(roles)))
            or [r['layer'] for r in split['experts']] != sorted(roles)):
        raise ValueError('expert template layers differ from selected model')
    packets = early = 0
    for entry in split['experts']:
        order = sorted(roles[entry['layer']])
        if [i for i,_ in order] != list(range(len(order))) or {r for _,r in order} != {'gate','up','down'}:
            raise ValueError('invalid expert ordinals')
        fence = next(i for i,r in order if r == 'down')
        if any(r != 'down' for _,r in order[fence:]):
            raise ValueError('interleaved activation dependency')
        start = 0
        for chunk in entry['chunks']:
            first, count = chunk['first'], chunk['count']
            if (type(first) is not int or first != start or type(count) is not int
                    or not 0 < count < 256 or first < fence < first + count):
                raise ValueError('expert split gap or activation fence crossed')
            n, e = _count_chunk(chunk)
            packets += n
            early += e
            start += count
        if start != len(order):
            raise ValueError('incomplete cold expert template')
    return dict(result, expert_split_packets=packets, early_expert_sd_templates=early)


def reconcile(policy, whole, dense, mixed):
    """Cross-check the producer's selected stream and three reader inputs."""
    selection = policy['selection']
    index = selection['index']
    if type(index) is not int or not 0 <= index < len(selection['rows']):
        raise ValueError('no feasible policy was exported')
    winner = selection['rows'][index]
    if any(layout != winner['windows'] for layout in
           (whole['layout'], dense['layout'], mixed['layout'])):
        raise ValueError('linked landings differ from the selected windows')
    if (whole['image'] != mixed['image'] or
            whole['image'] != policy['placement']['packed_image']):
        raise ValueError('different packed images in one plan')
    if len(policy['placement']['slots']) != winner['slots']:
        raise ValueError('resident packing differs from selection')
    groups = policy['groups']
    expected = policy['bootstrap'] + [g for g in groups if g['kind'] != 'dense']
    if whole['groups'] != expected:
        raise ValueError('native or expert schedule differs from selected policy')
    matrices = [g for g in groups if g['kind'] == 'dense']
    for g, wave in zip(matrices, dense['waves'], strict=True):
        layer = -1 if g['role'] == 'head' else g['layer']
        if ((layer, g['role']) != (wave['layer'], wave['role']) or
                g['actions'] != wave['actions']):
            raise ValueError(f"{g['id']}: selected matrix or action order changed")
        for request, packet in zip(g['requests'], wave['packets'], strict=True):
            if ((request['lba'], request['cart'], request['pi_bytes'], request['valid_bytes'], request['row'])
                    != (packet['lba'], packet['source'], packet['bytes'], packet['valid'], packet['row'])):
                raise ValueError(f"{g['id']}: matrix transfer changed")
        for request, op, _, slot in g['actions']:
            if op == 'PI_ISSUE' and g['requests'][request]['ram'] != whole['layout'][slot][0]:
                raise ValueError(f"{g['id']}: selected destination changed")
    summary = dict(candidate=winner['label'], matrices=len(matrices), groups=len(expected),
                   slots=winner['slots'], image=whole['image'], status=selection['status'])
    if "matrix_handoffs" in whole:
        import resident_cuts_v6
        selected = resident_cuts_v6.validate(dense, whole["matrix_handoffs"])
        if any(r[2] == 3 for r in selected) and not whole.get("matrix_output"):
            raise ValueError("selected an unavailable output projection handoff")
        summary["matrix_handoffs"] = len(selected)
    return summary


def options(bundle, *, config=None, route_cpu=None, workload=None, binding=None, sizing=False,
            warm_sizing=False):
    if config is None:
        config = json.loads(bundle.read_text())
    if config['schema'] != 'tinybrain-development-v1':
        raise ValueError('unknown development plan')
    paths = {key: (bundle.parent / value).resolve() for key, value in config['inputs'].items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = reconcile(*(json.loads(paths[name].read_text()) for name in
                          ('placement', 'whole-schedule', 'token-waves', 'mixed-issue-plan')))
    sources = {
        'policy': HERE / 'multi_policy.inc', 'template': HERE / 'ahead_policy.inc',
        'down-policy': HERE / 'down_policy.inc', 'head-policy': HERE / 'head_pi_policy.inc',
        'transport': CORE / 'v8_image_c_ahead.h', 'controller': CORE / 'v8_image_c_head_pi.h',
        'abi': HERE / 'joint_guest.h', 'actions': HERE / 'joint_actions.inc',
        'placement-policy': HERE / 'placement_policy.inc',
        'attention-actions': HERE / 'attention_actions.inc', 'roll-controller': CORE / 'v8_image_c_roll.h',
    }
    required = {'placement', 'producer-evidence', 'model-description', 'whole-schedule', 'token-waves',
                'mixed-issue-plan', 'precision-plan', 'imem-plan', 'session-plan'}
    if 'imem-plan' in paths:
        from linked_pages_v8 import images, strip_choice, q4s_choice, q6_down_choice
        program = json.loads(paths['imem-plan'].read_text())
        program = program.get('program', program)
        strip = strip_choice(program)
        variant, digest = q4s_choice(program)
        if variant == 'qw' or 'rebound_from' in program:
            summary.update(q4s_backing=variant, q4s_zhash=digest,
                           q4s_upload_bytes=images(strip, variant)['q4s'][0],
                           q4s_kernel_ticks=None, status_scope='placement only')
            if 'rebound_from' in program or program.get("scope") == "scout only, kernel wall unpriced":
                summary.update(placement_status=summary['status'], status='REUSED')
        if ('q6_down_backing' in program and
                q6_down_choice(program, json.loads(paths['model-description'].read_text())) == 'scheduled'):
            summary.update(q6_down_backing='scheduled', q6_down_page=3,
                           q6_down_upload_bytes=images(strip, variant)['strip'][0],
                           q6_down_kernel_ticks=None,
                           q6_down_price_basis='stock Q6 scheduling proxy')
        if strip == 'stock-padded':
            summary.update(strip_backing=strip, strip_upload_bytes=images(strip)['strip'][0],
                           strip_slot_bytes=images('scheduled')['strip'][0])
        if strip == 'scheduled':
            summary.update(strip_backing='scheduled', strip_zhash=program['strip_zhash'])
    if 'history-plan' in paths:
        import planned_session
        history = planned_session.read_history(paths['history-plan'])
        summary.update(history_capacity=history.capacity, history_lanes=len(history.bases))
        required.add('history-plan')
    if 'lifecycle' in paths:
        if config.get('strict_tickets') is not True:
            raise ValueError('lifecycle requires the strict owner checks')
        import joint_lifecycle
        life = joint_lifecycle.select(paths['lifecycle'], model_description=paths['model-description'],
                                      whole_schedule=paths['whole-schedule'],
                                      mixed_issue_plan=paths['mixed-issue-plan'])
        summary.update(lifecycle_events=len(life.events()['events']), scratch=life.scratch,
                       video=life.video_accounting())
        required.add('lifecycle')
    policy = json.loads(paths['placement'].read_text())
    if 'placement-policy' in paths or 'placement_rule' in policy:
        from codesign.tick_e2e import whole_selection
        required.add('placement-policy')
        rule = policy['placement_rule']
        experts = json.loads(paths['model-description'].read_text())['experts']
        if (rule != whole_selection.bind(policy, experts, rule['tie'])
                or paths['placement-policy'].read_bytes() != whole_selection.emit(rule).encode()):
            raise ValueError('prefill selector differs from winning plan')
        summary['placement_rule'] = rule
    if 'cold-schedule' in paths:
        required.add('cold-schedule')
        cold = json.loads(paths['cold-schedule'].read_text())
        document = json.loads(paths['whole-schedule'].read_text())
        if (cold['image'] != summary['image'] or cold['landing'] != document['layout'][0]
                or cold['schema'] != 'tick-whole-v1'):
            raise ValueError('different cold image or linked landing')
        summary['cold_templates'] = sum(len(g['requests']) for g in cold['groups'])
    split = {}
    if 'split-schedule' in paths:
        if not config.get('strict_tickets') or 'cold-schedule' not in paths:
            raise ValueError('split schedules require strict tickets and cold inputs')
        required.add('split-schedule')
        waves = json.loads(paths['token-waves'].read_text())['waves']
        split = json.loads(paths['split-schedule'].read_text())
        summary.update(reconcile_split(split, cold, waves))
    if "text-placement" in paths:
        required.add("text-placement")
        from joint_kernel_choices import text_placement
        summary["text_placement"] = text_placement(paths["text-placement"])
    if "kernel-choices" in paths:
        required.add("kernel-choices")
        from joint_kernel_choices import summary_for
        summary.update(summary_for(paths, program))
    if set(paths) != required:
        raise ValueError(f'wrong development inputs: {sorted(set(paths) ^ required)}')
    flags = ['--checked-lookup', '--rolling-cache-strip', '--head-grants', '2', '--attention-arm', 'early']
    if 'dense_backing' in config:
        import dense_sd
        image, _ = dense_sd.binding(bundle)
        if image != summary['image']:
            raise ValueError('planned backing differs from schedule')
        flags += ['--dense-backing', str(bundle.resolve())]
        summary['dense_manifest'] = config['dense_backing']['manifest_digest']
        if 'physical_packed_lba' in config['dense_backing']:
            summary['physical_packed_lba'] = config['dense_backing']['physical_packed_lba']
    resolved_binding = None
    for key, requested in (('workload', workload), ('binding', binding)):
        saved = (bundle.parent / config[key]).resolve() if key in config else None
        if requested is not None and not sizing and requested.resolve() != saved:
            raise ValueError(f'{key} differs from the solved bundle, replan first')
        path = requested.resolve() if requested is not None else saved
        if path is None:
            continue
        if key == 'workload':
            info = workload_info(path, active_demand=split.get('active_demand') is True)
            if not sizing and info != config.get('workload_info'):
                raise ValueError('workload changed since solve')
            summary[key] = info
            flags += ['--workload', str(path)]
        else:
            resolved_binding = path
    check_binding(summary.get('workload'), resolved_binding)
    if "kernel-choices" in paths:
        choices = json.loads(paths["kernel-choices"].read_text())
        if "warm_router" in choices:
            from joint_warm_router import bind
            from router_choice_v6 import default_workload
            mixed = paths["mixed-issue-plan"]
            cap = summary["workload"]["cap"] if "workload" in summary else default_workload().cap
            scout = sizing or warm_sizing
            bind(choices["warm_router"], cap=cap, sizing=scout,
                 nm=None if scout else (mixed.parent/json.loads(mixed.read_text())["linked"]).read_text())
            summary["warm_router"] = choices["warm_router"]
    from v6_tile_geometry import planned_cut
    cut = planned_cut(split, summary.get('workload', {}).get('position'))
    if cut is not None:
        summary.update(prompt_rows=cut[0], first_tile_rows=cut[1])
    if route_cpu == 'stock':
        if config.get('route_cpu') is not None:
            raise ValueError('router differs from the planned implementation')
        route_cpu = None
    if route_cpu is not None and config.get('route_cpu', route_cpu) != route_cpu:
        raise ValueError('router differs from the planned implementation')
    route_cpu = config.get('route_cpu') if route_cpu is None else route_cpu
    if route_cpu is not None:
        if route_cpu != 'paired':
            raise ValueError('unknown CPU router implementation')
        flags += ['--route-cpu', route_cpu]
        summary['route_cpu'] = route_cpu
    if type(config.get('strict_tickets', False)) is not bool:
        raise ValueError('strict_tickets must be a boolean')
    if config.get('strict_tickets'):
        if 'cold-schedule' not in paths:
            raise ValueError('strict tickets require a cold schedule')
        flags.append('--strict-tickets')
        summary['strict_tickets'] = True
    if config.get("unpriced_collection") is True:
        if (not config.get("observe") or "workload" not in summary or
                route_cpu != "paired" or config.get("reference_rom")):
            raise ValueError("first collection requires an observed paired workload without a reference")
        flags.append("--observe-ranks")
        summary.update(status_scope="unpriced first collection", q6_down_price_basis=None)
        from planner_calibration_probe import LABEL
        probe = "probe" in json.loads(resolved_binding.read_text())
        if probe != (summary["candidate"] == LABEL):
            raise ValueError("probe evidence and overlap calibration program differ")
        if probe:
            flags.append("--observe-transition")
            summary["status_scope"] = LABEL
    for name, path in {**sources, **paths}.items():
        flags.extend(['--'+name, str(path)])
    return summary, flags


def development_router(bundle, search):
    """Use the matched router comparison only to choose what to link and reprice."""
    from plan_measurements import variant_proposal
    doc = json.loads(bundle.read_text())
    spec = json.loads(search.read_text())
    def read(name):
        return json.loads((bundle.parent / doc['inputs'][name]).read_text())
    context = dict(image=read('model-description')['image'], position=spec['options']['position'],
                   head_strip=doc.get('scout_head_strip'), observed=doc.get('observe', False),
                   sd_profile=read('session-plan')['selected'].get('sd_receive', 'ordinary'))
    if spec['options'].get('sd_profile') not in ('auto', context['sd_profile']):
        return None
    return variant_proposal(spec.get('route_comparison'), context, ('stock', 'paired'))


def proposed_router(args):
    if args.route_cpu:
        return args.route_cpu
    if (os.environ.get("T64_SEARCH") or args.observe is False or args.planned_split_cache
            or args.operator_costs or args.controller_costs or args.sd_exposure):
        return None
    return development_router(DEFAULT, DEFAULT.with_name('tinybrain-search.json'))


def kernel_inputs_available(config, spec, *, alternate=False):
    incumbent = spec.get("kernel_incumbent")
    if not incumbent:
        return False
    offers = spec.get("kernel_options", {})
    if set(offers) == {"q6h"}:
        return False
    names = () if alternate else ("queue_envelope", "router_confidence", "price_table", "schedule_table")
    for name, filename in (("link", incumbent["link"]), ("imem_plan", spec["options"]["imem_plan"]),
                           *((key, offers[key]) for key in names)):
        path = (config.parent / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing kernel input {name}: {path}")
    return True


def sdk_selection(bundle, summary, flags, output):
    """Keep the selected identity independent of the recipe ultimately published."""
    measured = summary.get("measured_bundle", {})
    text = summary.get("text_placement", {})
    whole = measured.get("schema") == "whole-run-v1"
    reference = (flags[flags.index("--reference-rom")+1] if "--reference-rom" in flags
                 else None)
    reason = summary.get("fallback_reason") or measured.get("reason") or text.get("reason")
    if ("--observe-ranks" in flags or "--data-slot" in flags) and not reason:
        reason = summary.get("status_scope", "unpriced first collection")
    unpriced = bool(summary.get("fallback_reason") or (whole and not measured.get("clocks"))
                    or (not whole and text and not text["priced"]))
    selected = dict(variant=measured.get("variant"), bundle=str(bundle),
                    rom=measured.get("measured_reference") or text.get("rom") or reference,
                    symbols=measured.get("final_symbols") or text.get("symbols"))
    placement = measured.get("text_placement") or text or summary.get("section_slot", {})
    if placement or "b10_exec_offset" in summary:
        selected["offset"] = placement.get("offset", summary.get("b10_exec_offset"))
    return dict(selected=selected, output=str(output), fallback=unpriced,
                reason=reason or ("measured reference" if selected["rom"] else "unpriced build"))


def link_guest(bundle, summary, flags, output, env, *, ordinary_fallback=None):
    """A changed executable invalidates the replay, never the observed source."""
    from joint_kernel_choices import STALE_TEXT_LINK

    selection = sdk_selection(bundle, summary, flags, output)

    def link(where, args, environment=env, *, recipe=None, reason=None):
        if "--mixed-link-scout" not in args:
            context = dict(selection, recipe=recipe or selection["selected"], staged=where != output)
            if reason:
                context.update(fallback=True, reason=reason)
            if context["fallback"]:
                print(f'WARNING: SDK fallback to {context["recipe"]["bundle"]} '
                      f'({context["reason"]}). No timing applies.', file=sys.stderr, flush=True)
            args = [*args, "--sdk-selection", json.dumps(context)]
        print(f'Linking on mac.local in {where}', flush=True)
        return subprocess.call([sys.executable, '-B', str(HERE / 'joint_guest_build.py'),
                                *args, '--output', str(where)], cwd=REPO, env=environment)

    measured = summary.get("measured_bundle", {})
    whole = measured.get("schema") == "whole-run-v1"
    selected = summary.get("text_placement", {})
    if not whole and (not selected.get("priced") or "--mixed-link-scout" in flags):
        return link(output, flags)
    from build_stream import remote
    from uuid import uuid4
    def candidate(args, environment, **context):
        trial = output.with_name(output.name + "-candidate-" + uuid4().hex[:12])
        code = link(trial, args, environment, **context)
        if code == 0:
            # Publish only the verified candidate at the requested SDK path.
            remote("python3", "-c", """
import json, os, sys
trial, output = sys.argv[1:]
with open(os.path.join(trial, "build", "measurement.json")) as f:
    outcome = json.load(f)
os.rename(trial, output)
print(json.dumps(dict(final_bundle=outcome["built"]["bundle"], output=output, sdk_outcome=outcome)))
""", str(trial), str(output), directory=str(output.parent))
        return code

    # The measured control may deliberately use a conflicting code placement.
    # Ordinary builds already have a solved baseline independent of that control.
    def ordinary(reason):
        path = ordinary_fallback.resolve()
        _, args = options(path)
        if json.loads(path.read_text()).get("observe"):
            args.append("--observe")
        if "--final-map" in flags:
            args += ["--final-map", flags[flags.index("--final-map")+1]]
        return candidate(args, dict(env, T64_Q6D_PAIR="1"),
                         recipe=dict(variant="ordinary", bundle=str(path)),
                         reason=reason)

    if ordinary_fallback and not measured.get("clocks"):
        return ordinary(measured.get("reason") or "no applicable whole-run price")
    code = candidate(flags, env)
    if whole:
        from whole_run_link import STALE_WHOLE_LINK, recipe_flags
        if code == STALE_WHOLE_LINK and ordinary_fallback:
            return ordinary("selected ROM or final symbol map changed, retained ordinary solve")
        fallback = measured["fallback"]
        if code != STALE_WHOLE_LINK or all(measured[k] == v for k, v in fallback.items()):
            return code
        # Rebuild from the entire incumbent recipe. Only the requested map
        # destination belongs to the caller rather than to the selected arm.
        path = Path(fallback["bundle"])
        _, args = options(path)
        if json.loads(path.read_text()).get("observe"):
            args.append("--observe")
        args += recipe_flags(fallback)
        if "--final-map" in flags:
            args += ["--final-map", flags[flags.index("--final-map")+1]]
        clean = env.copy()
        clean.pop("T64_Q6D_PAIR", None)
        if fallback["guest_mode"] == "q6-down-pair":
            clean["T64_Q6D_PAIR"] = "1"
        return candidate(args, clean,
                         recipe=dict(variant=measured.get("incumbent"), bundle=str(path)),
                         reason="selected ROM or final symbol map changed, retained incumbent")
    if code == 0:
        return 0
    if code != STALE_TEXT_LINK:
        return code
    # Keep the original proposal intact. The new export has no timing claim.
    final = output.with_name(output.name + "-incumbent")
    export = bundle.with_name(final.name + ".json")
    row = bundle.with_name(final.name + "-text.json")
    doc = json.loads(bundle.read_text())
    doc.pop("reference_rom", None)
    doc["inputs"]["text-placement"] = row.name
    fallback = dict(schema="exec-down-v1", offset=selected["incumbent_offset"],
                    reservation=32, priced=False, reason="stale executable, retained incumbent")
    with row.open("x") as f:
        json.dump(fallback, f)
    with export.open("x") as f:
        json.dump(doc, f, indent=2)
    args = list(flags)
    args[args.index("--text-placement")+1] = str(row.resolve())
    if "--reference-rom" in args:
        index = args.index("--reference-rom")
        del args[index:index+2]
    code = link(output, args, recipe=dict(variant=None, bundle=str(export), offset=fallback["offset"]),
                reason=fallback["reason"])
    if code == 0:
        print(json.dumps(dict(final_bundle=str(export), output=str(output),
                              text_placement=fallback)), flush=True)
    return code


def development_command(args):
    """Size the selected controller and its tables, then solve on the actual symbols."""
    from datetime import datetime
    out = os.environ.get("T64_PLAN_OUT") or CORE / "build" / datetime.now().strftime("plan-%Y%m%d-%H%M%S-%f")
    command = ["make", "-C", str(CORE), "solve-link", f"PYTHON={sys.executable}",
               f"T64_PLAN_OUT={Path(out).resolve()}"]
    if args.output:
        command.append(f"T64_OUTPUT={args.output}")
    for key in ("workload", "binding"):
        path = getattr(args, key)
        if path is not None:
            command.append(f"T64_{key.upper()}={path.resolve()}")
    config = DEFAULT.with_name("tinybrain-search.json")
    if (not any(os.environ.get(k) for k in ("T64_SEARCH","T64_SEED","T64_STEP5_BANK","T64_STEP5_OFFSET"))
            and args.route_cpu != "stock" and args.head_strip in (None, "auto", "scheduled")
            and args.sd_profile in (None, "auto", "step5r2-phase4")
            and not any((args.operator_costs, args.controller_costs, args.sd_exposure, args.planned_split_cache))
            and args.observe is not False and kernel_inputs_available(
                config, json.loads(config.read_text()), alternate=args.workload is not None)):
        if args.route_cpu:
            command.append(f"T64_ROUTE_CPU={args.route_cpu}")
        if args.observe:
            command.append("T64_OBSERVE=1")
        if args.sd_profile:
            command.append(f"T64_SD_PROFILE={args.sd_profile}")
        if args.head_strip:
            command.append(f"T64_HEAD_STRIP={args.head_strip}")
        return command
    if not os.environ.get("T64_SEARCH") and not os.environ.get("T64_SEED"):
        # The old export has eight cart states. A larger cursor relocates
        # code, KV history and both landings. Restrict only the sizing solve.
        command.append("T64_SEED_OFFSET=" + os.environ.get("T64_STEP5_OFFSET", "0"))
    for name, value in (("OBSERVE", args.observe), ("CONTROLLER_COSTS", args.controller_costs),
                        ("OPERATOR_COSTS", args.operator_costs), ("SD_EXPOSURE", args.sd_exposure),
                        ("SPLIT_CACHE", args.planned_split_cache)):
        if value or (name == "OBSERVE" and value is False):
            command.append(f"T64_{name}={int(value)}")
    if args.sd_profile:
        command.append(f"T64_SD_PROFILE={args.sd_profile}")
    if args.head_strip:
        command.append(f"T64_HEAD_STRIP={args.head_strip}")
    if args.route_cpu == "stock":
        command.append("T64_ROUTE_CPU=stock")
    elif proposed_router(args) == "paired":
        command.append("T64_ROUTE_CPU=paired")
        if not args.head_strip:
            command.append("T64_HEAD_STRIP=auto")
        command.extend(["T64_SCOUT_OUTPUT=1","T64_CART_POLICY=solve",
                        f"T64_SCOUT_PAGES={DEFAULT.with_name('tinybrain-search.json')}"])
    return command


def prefix_plan(argv):
    """Solve, then lower the winning rank cuts directly into the reader bundle."""
    sys.path[:0] = [str(HERE), str(CORE), str(REPO)]
    import token_search_v6
    parser = argparse.ArgumentParser(description=prefix_plan.__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT.with_name("tinybrain-search.json"))
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--score",type=Path,required=True,help="physical control receipt")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--decisions",type=int,required=True,help="warm decisions including STOP")
    parser.add_argument("--sd-Bps",type=int,required=True)
    parser.add_argument("--partial-setup",type=int,required=True,help="assumed cold ticks per short slot")
    parser.add_argument("--seconds",type=float,default=3)
    parser.add_argument("--study-max-pages",type=int,help="explore larger queues without emitting a guest")
    opts = parser.parse_args(argv)
    result = token_search_v6.split_search(
        opts.config,opts.bundle,opts.score,seconds=opts.seconds,coverage=False,rate=opts.sd_Bps,
        decisions=opts.decisions,partial_setup=opts.partial_setup,max_pages=opts.study_max_pages)
    opts.output.mkdir(parents=True,exist_ok=False)
    proposal = opts.output/"proposal.json"
    proposal.write_text(json.dumps(result,indent=2)+"\n")
    if opts.study_max_pages is None:
        token_search_v6.emit_prefix(opts.bundle,proposal,opts.output/"guest")
    audit = result["audit"]
    print(json.dumps(dict(status=audit["status"], pages=audit["service"]["pages"],
                          slots=len(result["placement"]["slots"]), setup_ticks=audit["setup_ticks"],
                          replayed_delta_ticks=audit.get("replayed_delta_ticks"),
                          emitted=opts.study_max_pages is None)))
    return 0


def main():
    if sys.argv[1:2] == ["prefix-plan"]:
        return prefix_plan(sys.argv[2:])
    if sys.argv[1:2] in (["sd-plan"], ["sd-bind"]):
        sys.path[:0] = [str(HERE), str(CORE), str(REPO)]
        import dense_sd
        return dense_sd.main(sys.argv[1:])
    if sys.argv[1:2] == ["n1-host"]:
        # The host reader exercises the same Tick plan on incoming N1 routes.
        # Keep image, window and retention options owned by its existing driver.
        sys.path.insert(0, str(REPO))
        from codesign.planner import n1_live_host
        n1_live_host.main(sys.argv[2:])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--bundle', type=Path)
    selection.add_argument('--produce', type=Path, help='solve from a linked model description')
    selection.add_argument('--measured-bundles', type=Path,
                           help='select an already linked bundle from a matched measurement table')
    selection.add_argument('--credit-bundles', type=Path,
                           help='select matched linked credit bundles using declared modeled prices')
    selection.add_argument('--retention-bundles', type=Path,
                           help='select admitted linked placements from declared pre-choice demand')
    parser.add_argument('--objective', choices=('answer', 'decode'),
                        help='rank measured bundles by total answer or decode ticks per decision')
    parser.add_argument('--plan-out', type=Path, help='fresh directory for solver output')
    parser.add_argument('--workload', type=Path, default=os.environ.get('T64_WORKLOAD') or None,
                        help='prompt and decision cap for both the sizing link and the deployed guest')
    parser.add_argument('--binding', type=Path, default=os.environ.get('T64_BINDING') or None,
                        help='matching model and historical calibration for whole-token planning')
    parser.add_argument('--link', type=Path, help='rebind to sized symbols from a provisional link')
    parser.add_argument('--scout', type=Path, help='link for geometry only and emit provisional symbols')
    parser.add_argument('--fallback-reason', help='why the producer retained the unpriced incumbent bundle')
    parser.add_argument('--ordinary-fallback', type=Path,
                        help='use this solved ordinary bundle on whole-answer price or link drift')
    parser.add_argument('--b10-exec-offset', type=int, choices=(0, 1024),
                        help='use the original fixed-space b10 layout on an explicit bundle')
    parser.add_argument('--section-slot', type=Path, help='explicit fixed-capacity text slot on a supplied bundle')
    parser.add_argument('--data-slot', type=Path, help='unpriced CPU BSS experiment on a supplied bundle')
    parser.add_argument('--final-map', type=Path, help='emit the final linked symbols for this bundle')
    parser.add_argument('--check', action='store_true', help='compare exported inputs without the SDK')
    parser.add_argument('--sd-exposure', action='store_true',
                        help='group charged SD waits by first observed readiness and consumer')
    parser.add_argument('--controller-costs', action='store_true',
                        help='include native copy, transfer, PI poll and routing windows')
    parser.add_argument('--route-cpu', choices=('stock', 'paired'),
                        help='select the original or paired ordered CPU router')
    parser.add_argument('--operator-costs', action='store_true',
                        help='record kernel and KV Count windows on an observed IMEM plan')
    parser.add_argument('--observe', action=argparse.BooleanOptionalAction, default=None,
                        help='measure completed transfer boundaries after handback')
    parser.add_argument('--sd-profile', choices=('ordinary', 'step5r2-phase4', 'auto'),
                        help='auto offers both clocks on step5r2 hardware, otherwise use the selected profile')
    parser.add_argument('--q4s-backing', choices=('q', 'qi', 'qw'),
                        help='bind one Q4 strip implementation, qw requires its own sized --link')
    parser.add_argument('--issue-model', type=Path,
                        help='price linked implementations when there is no matching measurement')
    parser.add_argument('--ring-issue', choices=('auto','serial','lookahead'),
                        help='restrict the miss issue search for a matched measurement')
    parser.add_argument('--planned-split-cache', action='store_true',
                        help='execute generated cache actions at split PI transfer boundaries')
    parser.add_argument('--output', type=Path, help='new SDK build directory on mac.local')
    parser.add_argument('--head-strip', choices=('stock', 'scheduled', 'stock-padded', 'auto'),
                        help='select tied Q6 head backing during scout and linked solve')
    args = parser.parse_args()
    if args.data_slot and not args.bundle:
        parser.error("--data-slot requires an explicit --bundle")
    if not args.bundle and os.environ.get("T64_PLAN"):
        args.bundle = Path(os.environ["T64_PLAN"])
    if args.ordinary_fallback and (not args.measured_bundles or args.objective != "answer"):
        parser.error("--ordinary-fallback requires --measured-bundles --objective answer")
    if args.fallback_reason is not None and (not args.bundle or not args.fallback_reason.strip()):
        parser.error("--fallback-reason requires an explicit bundle and a reason")
    if args.b10_exec_offset is not None and (not args.bundle or args.section_slot):
        parser.error("--b10-exec-offset requires an explicit bundle without --section-slot")
    if args.section_slot and not args.bundle:
        parser.error("--section-slot requires an explicit --bundle")
    selected = args.bundle or args.measured_bundles or args.credit_bundles or args.retention_bundles
    development = not (selected or args.produce or args.check or args.scout)
    if args.objective and not args.measured_bundles:
        parser.error('--objective requires --measured-bundles')
    if (args.measured_bundles or args.credit_bundles or args.retention_bundles) and (any((
            args.bundle, args.workload, args.binding, args.link,
            args.scout if (args.measured_bundles or args.retention_bundles) else None, args.route_cpu,
            args.sd_profile, args.q4s_backing, args.issue_model, args.ring_issue, args.head_strip,
            args.controller_costs, args.operator_costs, args.sd_exposure, args.planned_split_cache,
    )) or args.observe is not None):
        parser.error('bundle selection requires the linked configuration without overrides')
    if (args.measured_bundles or args.credit_bundles or args.retention_bundles) and not args.check and (
            os.environ.get('T64_Q4W_EVENTS') == '1' or os.environ.get('T64_STEP5_BANK')
            or 'T64_STEP5_OFFSET' in os.environ):
        parser.error('bundle selection builds require the linked guest and placement without overrides')
    if args.head_strip and not (development or args.scout or (args.produce and args.link)):
        parser.error('head strip selection needs a scout or a linked replan')
    if (args.link or args.ring_issue or args.q4s_backing or (args.sd_profile and not development)
            or args.issue_model) and not args.produce:
        parser.error('link, issue, SD and Q4S overrides require a new solve')
    if args.scout and (args.check or args.produce or args.scout.exists()):
        parser.error('scout requires a bundle and a fresh output path')
    if args.credit_bundles and args.scout and os.environ.get('T64_SCOUT_PAGES'):
        parser.error('credit scout uses the linked queue envelope; T64_SCOUT_PAGES is incompatible')
    if args.credit_bundles and args.scout and os.environ.get('T64_SCOUT_OUTPUT') == '1':
        parser.error('credit scout uses the selected output layout; T64_SCOUT_OUTPUT is incompatible')
    if args.final_map and (args.scout or args.check or not selected):
        parser.error('a final map requires a selected bundle and an SDK link')
    if bool(args.produce) != bool(args.plan_out):
        parser.error('use --produce and --plan-out together')
    if development:
        # An old bundle is evidence for the recorded build. A code change can
        # move the code-page backing, secondary landing and KV history together.
        return subprocess.call(development_command(args))
    checking_seed = args.check and not (selected or args.produce)
    sys.path[:0] = [str(HERE), str(CORE), str(REPO)]
    try:
        if args.retention_bundles:
            bundle, summary, flags = select_retention_bundle(args.retention_bundles)
        elif args.credit_bundles:
            bundle, summary, flags = select_credit_bundle(args.credit_bundles, sizing=bool(args.scout))
        elif args.measured_bundles:
            from plan_measurements import select_linked_bundle
            bundle, measured = select_linked_bundle(args.measured_bundles, objective=args.objective or 'decode')
            if args.ordinary_fallback:
                if measured.get("schema") != "whole-run-v1":
                    raise ValueError("ordinary fallback requires a whole-run measurement")
                base = json.loads(args.ordinary_fallback.read_text())
                if base.get("workload_info") != json.loads(bundle.read_text()).get("workload_info"):
                    raise ValueError("ordinary fallback belongs to a different workload")
        elif args.produce:
            bundle = produce(args.produce, args.plan_out, link=args.link,
                             ring_issue=args.ring_issue, q4s_backing=args.q4s_backing, head_strip=args.head_strip,
                             sd_profile=args.sd_profile, observe=args.observe, issue_model=args.issue_model,
                             route_cpu=args.route_cpu, split_cache=args.planned_split_cache,
                             workload=args.workload, binding=args.binding)
        else:
            bundle = (args.bundle or DEFAULT).resolve()
        if not (args.credit_bundles or args.retention_bundles):
            summary, flags = options(bundle, route_cpu=args.route_cpu, workload=args.workload, binding=args.binding,
                                     sizing=checking_seed or bool(args.scout),
                                     warm_sizing=bool(args.produce and args.check and not args.link))
        if args.measured_bundles:
            summary['measured_bundle'] = dict(measured, bundle=str(bundle))
            if measured.get("schema") == "whole-run-v1":
                from whole_run_link import recipe_flags
                flags += recipe_flags(measured)
        if args.fallback_reason:
            summary["fallback_reason"] = args.fallback_reason
        if args.b10_exec_offset is not None:
            if "text_placement" in summary:
                raise ValueError("conflicting text placements")
            summary["b10_exec_offset"] = args.b10_exec_offset
            flags += ["--b10-exec-offset", str(args.b10_exec_offset)]
        if args.section_slot:
            from whole_run_link import section_slot
            if "text_placement" in summary:
                raise ValueError("conflicting text placements")
            slot = section_slot(json.loads(args.section_slot.read_text()))
            summary["section_slot"] = slot
            flags += ["--section-slot", json.dumps(slot)]
        if checking_seed:
            summary['scope'] = 'sizing inputs only'
            summary['proposed_router'] = proposed_router(args)
        document = json.loads(bundle.read_text())
        if args.data_slot:
            from whole_run_link import data_slot
            if "text_placement" in summary or document.get("unpriced_collection"):
                raise ValueError("data slots require a standalone unpriced experiment")
            slot = data_slot(json.loads(args.data_slot.read_text()))
            summary.update(data_slot=slot, status_scope="unpriced CPU BSS experiment", q6_down_price_basis=None)
            flags += ["--data-slot", json.dumps(slot)]
        if (not args.measured_bundles and not args.scout and not summary.get('route_cpu')
                and args.b10_exec_offset is None and not args.section_slot and not args.data_slot
                and document.get("reference_rom")):
            flags.extend(["--reference-rom", document["reference_rom"]])
        observe = document.get("observe", False) if args.observe is None else args.observe
        if "--observe-transition" in flags and (not observe or os.environ.get("T64_OBSERVE_TRANSITION") != "1"):
            raise ValueError("overlap calibration requires the explicit transition observation mode")
        if observe:
            if not {'--split-schedule', '--lifecycle'} <= set(flags):
                raise ValueError('observations require split transfers and a bound lifecycle')
            flags.append('--observe')
        if args.controller_costs:
            args.operator_costs = True
            flags.append('--controller-costs')
        if args.sd_exposure:
            if not observe or args.operator_costs:
                raise ValueError('SD exposure requires a separate observed session')
            flags.append('--sd-exposure')
        if args.operator_costs:
            if not observe or '--imem-plan' not in flags:
                raise ValueError('operator costs require observations and an IMEM plan')
            flags.append('--operator-costs')
        if args.planned_split_cache:
            if '--split-schedule' not in flags:
                raise ValueError('cache actions require split transfers')
            flags.append('--planned-split-cache')
        if args.scout:
            if (not args.credit_bundles and observe and summary.get("route_cpu") == "paired"
                    and "matrix_handoffs" not in summary and "--kernel-choices" not in flags):
                flags.append("--scout-handoffs")
            if os.environ.get("T64_SCOUT_OUTPUT") == "1":
                flags.append("--scout-output")
            if os.environ.get("T64_SCOUT_PAGES"):
                flags += ["--scout-pages",os.environ["T64_SCOUT_PAGES"]]
            strip = document.get('scout_head_strip') if args.head_strip == 'auto' else args.head_strip
            if strip:
                flags += ['--scout-head-strip', strip]
            flags += ['--mixed-link-scout', '--scout-map', str(args.scout.resolve())]
        if args.final_map:
            flags += ['--final-map', str(args.final_map.resolve())]
    except (KeyError, TypeError, OSError, ValueError) as error:
        if args.measured_bundles:
            parser.error(str(error))
        parser.error(f'{error}. Set T64_PLAN to the development bundle')
    if not args.check and "measured_bundle" in summary:
        # The selection precedes final symbol verification. Only the SDK outcome is publishable.
        summary["stage"] = "proposal"
    print(json.dumps(summary, sort_keys=True), flush=True)
    if not args.check:
        from datetime import datetime
        output = args.output or (Path('/Volumes/NVM/T64-build') /
                                 datetime.now().strftime('tinybrain-planned-%Y%m%d-%H%M%S-%f'))
        env = os.environ.copy()
        if args.credit_bundles or args.retention_bundles:
            env.pop('T64_Q6D_PAIR', None)
            if args.credit_bundles and summary['credit_selection']['guest_mode'] == 'q6-down-pair':
                env['T64_Q6D_PAIR'] = '1'
        if args.measured_bundles:
            env.pop('T64_Q6D_PAIR', None)
            if measured.get('guest_mode') == 'q6-down-pair':
                env['T64_Q6D_PAIR'] = '1'
        env['PYTHONPATH'] = os.pathsep.join([str(REPO), str(CORE), str(HERE),
                                             env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
        return link_guest(bundle, summary, flags, output, env, ordinary_fallback=args.ordinary_fallback)
    return 0


if __name__ == '__main__':
    # Both make and build_stream can start under a bare system interpreter.
    # Use the existing solver environment for the entire invocation when needed.
    from importlib.util import find_spec
    runtime = REPO.parent / 'codesign/l1-20261211/lead/stack-20261219/.venv-n1/bin/python'
    solver_flags = {'--produce', '--credit-bundles', '--retention-bundles', '--measured-bundles'}
    deps = (('jsonschema', 'cloudpickle', 'ortools')
            if any(a.partition('=')[0] in solver_flags for a in sys.argv[1:]) or
            sys.argv[1:2] in (["n1-host"], ["prefix-plan"]) else ('jsonschema',))
    if (runtime.is_file() and Path(sys.prefix) != runtime.parents[1]
            and any(find_spec(dep) is None for dep in deps)):
        os.execv(runtime, [str(runtime), '-B', *sys.argv])
    raise SystemExit(main())

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
