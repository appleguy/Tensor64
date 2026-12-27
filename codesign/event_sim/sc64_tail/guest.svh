// Event-driven PI master for the Image C single-slot guest.
// Only PI pin reads observe list progress. RSP and CPU consume their input
// profile in elapsed 100 MHz ticks while the cartridge runs independently.
localparam int GW_BYTES = 2448*512;
localparam int GW_CART = 'h0200_0000;
int gw_compute [0:111], gw_prep [0:111];
bit gw_full_profile;
int gw_partition, gw_width, gw_first6;
int gw_sent, gw_observed, gw_origin, gw_ack, gw_reads, gw_looks, gw_polls;
int gw_delay, gw_wait, gw_end, gw_idle, gw_poll_extra, gw_overhead;
int gw_work, gw_mid_tile, gw_windows, gw_retired [0:3];
bit gw_look, gw_bridge, gw_barrier, gw_slow_trace;

function automatic int gw_size(input int band);
    return (band % 28 < 16) ? 52224 : 34816;
endfunction

function automatic int gw_fence(input int bundle, input int last_byte);
    int accum;
    accum = 0;
    for (int i = gw_width*bundle; i < gw_width*(bundle+1); i++) begin
        accum += cnt_[i]*512;
        if (accum >= last_byte) return i+1;
    end
    return -1;
endfunction

task gw_publish(input int count, input int band);
    int start, rel, dest, window, ack;
    start = cyc;
    window = gw_sent / gw_width;
    ack = window ? gw_retired[window-1] : 0;
    for (int i = gw_sent; i < gw_sent+count; i++) begin
        rel = (lba_[i] - lba_[window*gw_width])*512;
        if (i/gw_width != window || (window && rel+cnt_[i]*512 > ack))
            $fatal(1, "overwriting an unretired range");
        dest = GW_CART + rel;
        job(i, dest);
    end
    pw32(32'h1FFF_0054, gw_sent+count);
    $display("GW_PUB,%0d,%0d,%0d,%0d,%0d,%0d,%0d", gw_sent, count, band,
             gw_observed, ack, start-gw_origin, cyc-gw_origin);
    gw_sent += count;
endtask

task gw_poll(input int kind);
    int begin_tick, next_head;
    logic [31:0] observed_word;
    if (gw_observed < gw_sent) begin
        begin_tick = cyc;
        prd32(32'h1FFF_0050, observed_word);
        next_head = observed_word[21:16];
        if (observed_word[31:28] != 8 || observed_word[5:0] != gw_sent ||
            next_head < gw_observed || next_head > gw_sent)
            $fatal(1, "invalid guest list status %h", observed_word);
        if (gw_poll_extra > 0) #(10*gw_poll_extra);
        $display("GW_POLL,%0d,%0d,%0d,%0d,%0d,%0d", kind, begin_tick-gw_origin,
                 cyc-gw_origin, gw_observed, next_head, gw_sent);
        gw_observed = next_head;
        gw_polls++;
    end
endtask

// The reference is the card's data function, independent of SDRAM.
// A wrong descriptor or a premature overwrite must fail on the PI pins.
task gw_transfer(input int index, input int offset, input int nbytes, input bit nested);
    int cart, source, x, begin_tick;
    logic [15:0] expected;
    cart = GW_CART + offset;
    source = lba_[gw_width*(index/28)];
    if (nbytes <= 0 || (nbytes & 127) || (cart % 131072) + nbytes > 131072 ||
        offset+nbytes > GW_BYTES || gw_observed < gw_fence(index/28, offset+nbytes))
        $fatal(1, "invalid page or release");
    x = 32'h1000_0000 + cart;
    begin_tick = cyc;
    // Same ALE and RD profile as the bench's 27.83 ns fburst, with
    // independently selected pauses between groups of 64 halfwords.
    aleh = 1; alel = 1; add = x[31:16]; adoe = 1; pc(4);
    aleh = 0; add = x[15:0]; pc(4); alel = 0; #16 adoe = 0; pc(40);
    for (int i = 0; i < nbytes; i += 2) begin
        expected = {card.data(source + (offset+i)/512, (offset+i)%512),
                    card.data(source + (offset+i)/512, (offset+i)%512+1)};
        rd = 0;
        #26.83;
        if (ad !== expected) $fatal(1, "guest data mismatch %0d %0d %h %h", index, offset+i, ad, expected);
        nread++;
        #1 rd = 1;
        #4.1745;
        if (GAPNS > 0 && i%128 == 126) #(GAPNS);
    end
    pc(2); aleh = 1; pc(4);
    $display("GW_PI,%0d,%0d,%0d,%0d,%0d,%0d", index, offset, nbytes, nested,
             begin_tick-gw_origin, cyc-gw_origin);
    gw_reads++;
endtask

task gw_run;
    int band, offset, finish, nbytes, current_index, consume_start, deadline, stop_tick;
    bit launch, across;
    int carried, probe, next_window;
    carried = 0;
    gw_sent = 0;
    gw_observed = 0;
    gw_reads = 0;
    gw_looks = 0;
    gw_polls = 0;
    gw_ack = 0;
    gw_origin = cyc;
    gw_publish(gw_width, 0);
    for (int bundle = 0; bundle < gw_windows; bundle++) begin
        gw_retired[bundle] = 0;
        band = 0;
        offset = carried;
        finish = gw_size(0);
        while (band < 28) begin
            current_index = bundle*28+band;
            if (gw_overhead > 0) #(10*gw_overhead);
            next_window = gw_sent / gw_width;
            gw_retired[bundle] = offset;
            if (next_window < gw_windows) begin
                gw_ack = gw_retired[next_window-1];
                if (gw_barrier && next_window == 2) begin
                    if (bundle == 2) gw_publish(gw_width, current_index);
                end else begin
                    if (gw_sent%gw_width == 0 && gw_observed >= gw_width*next_window-2 && gw_ack >= gw_first6*512)
                        gw_publish(6, current_index);
                    if (gw_sent%gw_width == 6 && gw_ack == GW_BYTES && cyc-gw_origin >= gw_delay)
                        gw_publish(gw_width-6, current_index);
                end
            end
            if (gw_observed < gw_fence(bundle, finish)) begin
                if (gw_observed == gw_sent && gw_sent != gw_width+6) $fatal(1, "no reachable next job");
                gw_wait = gw_idle;
                if (gw_observed == gw_sent && gw_delay-(cyc-gw_origin) < gw_wait)
                    gw_wait = gw_delay-(cyc-gw_origin);
                if (gw_wait > 0) #(10*gw_wait);
                gw_poll(0);
                continue;
            end
            if (gw_work > 0) #(10*gw_work);
            if (offset != finish) begin
                nbytes = 131072 - (offset % 131072);
                if (nbytes > finish-offset) nbytes = finish-offset;
                gw_transfer(current_index, offset, nbytes, 0);
                offset += nbytes;
                if (!bundle) gw_ack = offset;
                gw_poll(1);
                if (offset != finish) continue;
            end
            band++;
            if (band < 28) finish += gw_size(band);
            launch = gw_look && band < 28 && gw_observed >= gw_fence(bundle, finish);
            across = gw_bridge && current_index == 27 && gw_observed >= 12;
            if (across && (gw_ack != GW_BYTES || offset != GW_BYTES || gw_sent < 17))
                $fatal(1, "unreleased cross-bundle transfer");
            launch = launch || across;
            // Advance CPU time concurrently with the pin transaction. No HEAD
            // read occurs before the join. Exposed PI is the unfinished part.
            consume_start = cyc;
            deadline = consume_start + gw_compute[current_index];
            // A missed launch into B band 6 permits one extra status read.
            // Advance the card through the first tiles, stop the CPU profile
            // for the poll, and overlap PI only with the remaining tiles.
            if (gw_mid_tile && current_index == 33 && !launch) begin
                if (gw_sent < 15 || gw_observed >= 15) $fatal(1, "unexpected probe");
                #(10*((gw_compute[current_index]*gw_mid_tile)/24));
                probe = cyc;
                gw_poll(4);
                deadline += cyc-probe;
                launch = gw_observed >= gw_fence(bundle, finish);
            end
            if (across) begin
                gw_transfer(28, 0, gw_size(0), 1);
                gw_looks++;
            end else if (launch) begin
                nbytes = 131072 - (offset % 131072);
                if (nbytes > finish-offset) nbytes = finish-offset;
                gw_transfer(current_index+1, offset, nbytes, 1);
                gw_looks++;
            end
            if (cyc < deadline) begin
                gw_wait = deadline-cyc;
                #(10*gw_wait);
            end
            stop_tick = cyc;
            if (across) begin
                carried = gw_size(0);
            end else if (launch) begin
                offset += nbytes;
                if (!bundle) gw_ack = offset;
            end
            $display("GW_CONSUME,%0d,%0d,%0d,%0d,%0d,%0d", current_index, consume_start-gw_origin,
                     deadline-gw_origin, stop_tick-gw_origin, launch, gw_observed);
            gw_end = deadline - gw_origin;
            gw_poll(launch ? 3 : 2);
            if (gw_prep[current_index] > 0) #(10*gw_prep[current_index]);
        end
        if (offset != GW_BYTES) $fatal(1, "short guest window");
        gw_retired[bundle] = offset;
    end
    if (gw_reads != 37*gw_windows || nread != GW_BYTES*(gw_windows/2) ||
        gw_observed != gw_width*gw_windows || gw_sent != gw_width*gw_windows)
        $fatal(1, "incomplete guest transfer");
    $display("GW_DONE,%0d,%0d,%0d,%0d,%0d,%0d", gw_end, gw_polls, gw_reads, gw_looks, nread, gw_origin);
endtask

// One run per invocation. The 56- or 112-row profile contains CPU and gate service
// in 100 MHz ticks only. It supplies no HEAD, publication, PI or release time.
task guest_suite(input string file_name);
    int f, n, total, mismatches, id, work_ticks, prep_ticks;
    string service_name;
    rt_shared = 1;
    rt_pi = 1;
    rt_done = 0;
    minfill = 99;
    nread = 0;
    nbad = 0;
    gw_idle = 5000;
    gw_poll_extra = 140;
    gw_overhead = 300;
    gw_work = 0;
    gw_look = !$test$plusargs("SERIAL");
    gw_windows = $test$plusargs("QUAD") ? 4 : 2;
    gw_full_profile = $test$plusargs("FULL_PROFILE");
    if (gw_full_profile && gw_windows != 4) $fatal(1, "full profile requires four windows");
    gw_partition = 0;
    void'($value$plusargs("PARTITION=%d", gw_partition));
    if (gw_partition < 0 || (gw_partition > 2 && gw_partition < 144) ||
        gw_partition > 256 || (gw_partition && !gw_full_profile))
        $fatal(1, "a non-hybrid partition requires a full four-window profile");
    gw_width = gw_partition ? 10 : 11;
    if (gw_partition) $display("GUEST_PARTITION,%0d", gw_partition);
    gw_slow_trace = $test$plusargs("SLOW_TRACE");
    if (gw_slow_trace && gw_windows != 4) $fatal(1, "slow trace requires four windows");
    gw_barrier = $test$plusargs("BARRIER");
    gw_bridge = $test$plusargs("BRIDGE");
    if (gw_bridge && !gw_look) $fatal(1, "bridge requires lookahead");
    gw_mid_tile = 0;
    void'($value$plusargs("MID_TILE=%d", gw_mid_tile));
    if (gw_mid_tile < 0 || gw_mid_tile >= 24 || (gw_mid_tile && !gw_bridge))
        $fatal(1, "invalid mid-band poll");
    gw_delay = 0;
    card.lat = 17508;
    card.ncr = 5;
    card.gap = 4;
    GAPNS = 450;
    void'($value$plusargs("PI_GAP=%d", GAPNS));
    void'($value$plusargs("TAIL_AT=%d", gw_delay));
    void'($value$plusargs("TURN=%d", gw_overhead));
    void'($value$plusargs("WORK=%d", gw_work));
    void'($value$plusargs("POLL=%d", gw_poll_extra));
    void'($value$plusargs("CARD_LAT=%d", card.lat));
    if ((gw_barrier && gw_windows != 4) ||
        (gw_windows == 4 && (gw_bridge || !gw_look || gw_delay)))
        $fatal(1, "incompatible four-window options");
    if (gw_delay < 0 || gw_delay > 12000000 || gw_overhead < 0 || gw_work < 0 || gw_poll_extra < 0 ||
        card.lat < 1 || card.lat > 100000 || GAPNS < 0) $fatal(1, "invalid guest setting");
    f = $fopen(file_name, "r");
    if (!f) $fatal(1, "no cost input");
    for (int i = 0; i < (gw_full_profile ? 112 : 56); i++) begin
        n = $fscanf(f, "%d %d %d", id, work_ticks, prep_ticks);
        if (n != 3 || id != i || work_ticks <= 0 || work_ticks > 2000000 || prep_ticks < 0 ||
            (i%28 != 15 && prep_ticks != 0)) $fatal(1, "invalid band service at %0d", i);
        gw_compute[i] = work_ticks;
        gw_prep[i] = prep_ticks;
        if (!gw_full_profile) begin
            gw_compute[i+56] = work_ticks;
            gw_prep[i+56] = prep_ticks;
        end
    end
    $fclose(f);
    if ($value$plusargs("SERVICE=%s", service_name)) begin
        f = $fopen(service_name, "r");
        if (!f) $fatal(1, "no service input");
        for (int i = 0; i < (gw_full_profile ? 4*gw_width : 22); i++) begin
            n = $fscanf(f, "%d %d", id, work_ticks);
            if (n != 2 || id != i || work_ticks <= 0 || work_ticks > 100000)
                $fatal(1, "invalid service at %0d", i);
            card.service[i] = work_ticks;
            if (!gw_full_profile) card.service[i+22] = work_ticks;
            $display("GUEST_LAT,%0d,%0d", i, work_ticks);
        end
        $fclose(f);
        card.use_service = 1;
    end
    if (gw_work) $display("GUEST_WORK,%0d", gw_work);
    if (gw_bridge) $display("GUEST_BRIDGE,1");
    if (gw_mid_tile) $display("GUEST_MID_TILE,%0d", gw_mid_tile);
    rset(6, 0); rset(16, 3); n64_reset = 1; #5000; unlock();
    total = 0;
    if (gw_windows == 4) $display("GUEST_QUAD,%0d", gw_barrier);
    for (int i = 0; i < gw_width*gw_windows; i++) begin
        case (gw_partition)
          1: cnt_[i] = (i%10 == 0) ? 144 : 256;
          2: cnt_[i] = (i%10 == 0 || i%10 == 9) ? 204 : 255;
          0: cnt_[i] = (i%11 == 0) ? 102 : (i%11 < 9) ? 256 : (i%11 == 9) ? 230 : 68;
          default: cnt_[i] = (i%10 == 0) ? gw_partition : (i%10 == 9) ? 400-gw_partition : 256;
        endcase
        lba_[i] = 7000 + total%4896;
        total += cnt_[i];
        if (i == 5) gw_first6 = total;
        if ((i+1)%gw_width == 0 && total != 2448*((i+1)/gw_width))
            $fatal(1, "wrong window length");
    end
    $display("SDPLAN,%0d,%0d,%0d,%0d,%0d,%0d,%0d", card.busy_clocks, card.lat, card.gap, GAPNS,
             gw_width*gw_windows, total, card.ncr);
    $display("GW_PLAN,%0d,%0d,%0d,%0d,%0d", gw_look, gw_idle, gw_poll_extra, gw_overhead, gw_delay);
    arm(6);
    pw32(32'h1FFF_0050, 32'h5353);
    // Slow mode prescales elapsed ticks only. State capture remains at 100 MHz.
    if (gw_windows == 2 || gw_slow_trace) begin
        if (gw_slow_trace) $display("SDSCALE,32");
        pwr(32'h1FFF_001C, gw_slow_trace ? 16'h540b : 16'h5409);
        pwr(32'h1FFF_001E, 16'h6201);
    end
    rt_active = 1;
    gw_run();
    rt_active = 0;
    prd32(32'h1FFF_0050, ls);
    if (gw_windows == 2 || gw_slow_trace) read_sd_trace();
    mismatches = 0;
    for (int i = 0; i < GW_BYTES; i++)
        if (ram8(GW_CART+i) !== card.data(lba_[gw_width*(gw_windows-1)]+i/512, i%512)) mismatches++;
    $display("SDCHECK,1,1,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d", rt_done, mismatches, nread,
             nbad, minfill, card.cmds, card.stops, ram.viol, ls);
    if (ls != (32'h80000000 | ((gw_width*gw_windows)<<16) | (gw_width*gw_windows)) ||
        mismatches || nbad || rt_done != gw_width*gw_windows || card.illegal ||
        card.crcerr || card.stops != gw_width*gw_windows || ram.viol || dut.collect_pending ||
        dut.sd_dma_scb.busy || dut.sd_scb.dat_busy || fails) $fatal(1, "undrained guest");
    pw32(32'h1FFF_0050, 0);
    arm(0);
    $display("SDTAIL_DONE,%0d,%0d", gw_width*gw_windows, cyc);
endtask
