// Independent dense PI reads and three disjoint SD writes, one list POST.
// The software master reads the PI pins only. No internal SD event can
// schedule a poll or release a dense transfer.
localparam int MX_BAND = 104448;
localparam int MX_PAGE = 131072;
localparam int MX_BASE = 'h0008_0000;
localparam int MX_STRIDE = 'h0014_0000;
int mx_pre [0:63], mx_start [0:63], mx_work [0:63], mx_probe [0:63];
int mx_second [0:63], mx_join [0:63], mx_ack [0:63];
int mx_drain, mx_chunks, mx_hits, mx_busy;

task mx_to(input int target);
    int delay_ticks;
    delay_ticks = target-cyc;
    if (delay_ticks > 0) #(10*delay_ticks);
endtask

task mx_fragment(input int band, input int order, input int off, input int len);
    int tick, cart;
    cart = MX_BASE + band*MX_BAND + off;
    if (len <= 0 || len%128 || off < 0 || off+len > MX_BAND || cart%MX_PAGE+len > MX_PAGE)
        $fatal(1, "invalid dense PI request");
    tick = cyc;
    fburst(32'h1000_0000+cart, len/2, 27.83, 40, 0);
    if (nbad) $fatal(1, "incorrect AD data on band %0d part %0d", band, order);
    $display("MIX_PI,%0d,%0d,%0d,%0d,%0d,%0d", band, order, off, len, tick-gw_origin, cyc-gw_origin);
    mx_chunks++;
endtask

task mx_dense;
    int tick, first, split, off, compute_lo, compute_hi, checkpoint, after_first, join_at;
    bit hit;
    mx_chunks = 0;
    mx_hits = 0;
    mx_busy = 0;
    tick = cyc;
    for (int i = 0; i < 64; i++) begin
        split = MX_PAGE-(i*MX_BAND)%MX_PAGE;
        if (split > MX_BAND) split = MX_BAND;
        first = split < MX_BAND-split ? MX_BAND-split : split;
        off = first == split ? 0 : split;
        if ((first < MX_BAND) != (mx_probe[i] > 0)) $fatal(1, "invalid probe geometry");
        mx_to(cyc+mx_pre[i]);
        // One outstanding DMA. CPU work for i-1 starts after the LEN write.
        // Its endpoint is independent of bus completion. Only the eventual
        // join waits. A missed checkpoint cannot launch early retroactively.
        compute_lo = cyc + mx_start[i];
        compute_hi = compute_lo + mx_work[i];
        checkpoint = compute_lo + mx_probe[i];
        join_at = compute_hi + mx_join[i];
        mx_fragment(i, 0, off, first);
        after_first = cyc;
        hit = 0;
        if (first < MX_BAND) begin
            hit = after_first <= checkpoint;
            if (hit) begin
                mx_hits++;
                mx_to(checkpoint+mx_second[i]);
            end else begin
                mx_busy++;
                mx_to(join_at);
                mx_to(cyc+mx_second[i]);
            end
            mx_fragment(i, 1, off ? 0 : split, MX_BAND-first);
        end
        mx_to(join_at);
        mx_to(cyc+mx_ack[i]);
        $display("MIX_JOIN,%0d,%0d,%0d,%0d,%0d,%0d,%0d", i, compute_lo-gw_origin,
                 compute_hi-gw_origin, checkpoint-gw_origin, after_first-gw_origin, hit, cyc-gw_origin);
    end
    mx_to(cyc+mx_drain);
    if (mx_chunks != 114 || mx_hits+mx_busy != 50 || nread != 64*MX_BAND/2)
        $fatal(1, "incomplete mixed PI period");
    $display("MIX_DENSE,%0d,%0d,%0d,%0d,%0d", tick-gw_origin, cyc-gw_origin, mx_chunks, mx_hits, mx_busy);
endtask

task mx_drain_list;
    while (gw_observed < 33) begin
        gw_poll(0);
        if (gw_polls > 5000) $fatal(1, "stuck mixed list");
        if (gw_observed < 33) mx_to(cyc+5000);
    end
endtask

task mixed_suite(input string file_name);
    int f, n, total, mismatches, id, latency, a, b, c, d, e, g0, h, posted, finished;
    bit parallel_head;
    parallel_head = !$test$plusargs("SERIAL");
    rt_shared = 1;
    rt_pi = 1;
    rt_done = 0;
    minfill = 99;
    nread = 0;
    nbad = 0;
    gw_polls = 0;
    gw_poll_extra = 140;
    gw_sent = 33;
    gw_observed = 0;
    card.lat = 17508;
    card.ncr = 5;
    card.gap = 4;
    GAPNS = 450;
    void'($value$plusargs("PI_GAP=%d", GAPNS));
    if (GAPNS < 0 || GAPNS > 2000) $fatal(1, "invalid PI delay");
    f = $fopen(file_name, "r");
    if (!f) $fatal(1, "missing mixed service file");
    for (int i = 0; i < 33; i++) begin
        n = $fscanf(f, "%d %d", id, latency);
        if (n != 2 || id != i || latency < 1 || latency > 100000) $fatal(1, "invalid SD cost");
        card.service[i] = latency;
        $display("MIX_LAT,%0d,%0d", i, latency);
    end
    card.use_service = 1;
    for (int i = 0; i < 64; i++) begin
        n = $fscanf(f, "%d %d %d %d %d %d %d %d", id, a, b, c, d, e, g0, h);
        if (n != 8 || id != i || a < 0 || b < 0 || c < 0 || d < 0 || e < 0 || g0 < 0 ||
            h < 0 || d > c || (i && c == 0) || (i == 0 && (b || c || d || e || g0)))
            $fatal(1, "bad dense cost row %0d", i);
        mx_pre[i] = a;
        mx_start[i] = b;
        mx_work[i] = c;
        mx_probe[i] = d;
        mx_second[i] = e;
        mx_join[i] = g0;
        mx_ack[i] = h;
    end
    n = $fscanf(f, "%d", mx_drain);
    if (n != 1 || mx_drain <= 0) $fatal(1, "invalid final drain");
    $fclose(f);
    rset(6, 0); rset(16, 3); n64_reset = 1; #5000; unlock();
    for (int i = 0; i < 64*MX_BAND/2; i++) ram.mem[MX_BASE/2+i] = 16'(i*17+(i>>15));
    arm(6);
    pw32(32'h1FFF_0050, 32'h5353);
    total = 0;
    for (int i = 0; i < 33; i++) begin
        cnt_[i] = (i%11 == 0) ? 102 : (i%11 < 9) ? 256 : (i%11 == 9) ? 230 : 68;
        lba_[i] = 7000 + total%4896;
        job(i, GW_CART+(i/11)*MX_STRIDE+(total%2448)*512);
        total += cnt_[i];
    end
    $display("SDPLAN,%0d,%0d,%0d,%0d,33,%0d,%0d", card.busy_clocks, card.lat, card.gap, GAPNS, total, card.ncr);
    $display("SDSCALE,32");
    pwr(32'h1FFF_001C, 16'h540b);
    pwr(32'h1FFF_001E, 16'h6201);
    rt_active = 1;
    gw_origin = cyc;
    pw32(32'h1FFF_0054, 33);
    posted = cyc;
    if (!parallel_head) mx_drain_list();
    mx_dense();
    if (parallel_head) mx_drain_list();
    finished = cyc;
    rt_active = 0;
    $display("MIX_CASE,%0d,%0d,%0d,%0d,%0d", parallel_head, gw_origin, posted-gw_origin,
             gw_polls, finished-gw_origin);
    read_sd_trace();
    prd32(32'h1FFF_0050, ls);
    mismatches = 0;
    for (int w = 0; w < 3; w++)
        for (int i = 0; i < GW_BYTES; i++)
            if (ram8(GW_CART+w*MX_STRIDE+i) !== card.data(lba_[11*w]+i/512, i%512)) mismatches++;
    for (int i = 0; i < 64*MX_BAND/2; i++)
        if (ram.mem[MX_BASE/2+i] !== 16'(i*17+(i>>15))) mismatches++;
    $display("SDCHECK,1,1,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d", rt_done, mismatches, nread,
             nbad, minfill, card.cmds, card.stops, ram.viol, ls);
    if (ls != 32'h80210021 || mismatches || nbad || rt_done != 33 || card.illegal || card.crcerr ||
        card.stops != 33 || ram.viol || dut.collect_pending || dut.sd_dma_scb.busy ||
        dut.sd_scb.dat_busy || fails) $fatal(1, "undrained mixed suite");
    pw32(32'h1FFF_0050, 0);
    arm(0);
    $display("SDTAIL_DONE,33,%0d", cyc);
endtask
