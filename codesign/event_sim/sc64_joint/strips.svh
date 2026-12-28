// First signed-strip readout and one-time 111-sector fills. This task
// drives the stock PI and card pins. All issue times are 100 MHz clocks.
int sf_cart[0:159], sf_source[0:159];

task automatic strip_suite;
    string fname;
    int f,phase,count,rows,wall,checks,stamp,tail_ticks,slip,extra;
    int kind,which,planned,budget,span,started,finished,level;
    int sent,groups,reads,observed,bytes,readback,read_pieces,service_ticks;
    int before_tick,position,remaining,part,edge_count;
    int offset,n;
    if (!$value$plusargs("STRIPS=%s",fname) || follow_mode || card.paid)
        $fatal(1,"missing stock strip input");
    f=$fopen(fname,"r");
    if (!f || $fscanf(f,"%d %d %d %d %d",phase,count,rows,wall,checks)!=5 ||
        phase<0 || phase>=64 || count<0 || count>144 || rows<308 || rows>350 ||
        wall<1 || wall>100000000 || checks<0)
        $fatal(1,"invalid signed strip header");
    // Initialize only the pre-existing decode data, before any simulated PI.
    if ($value$plusargs("HANDOFF=%s",fname)) begin
        handoff_file=$fopen(fname,"r");
        if (!handoff_file) $fatal(1,"missing decode data");
        frame_load(handoff_file);
        handoff_phase=phase;
    end
    // CMD17s place the empty queue at the inherited cursor without changing
    // the CMD18 stop index, resident signed head or stable213 destinations.
    card.lat=500; card.gap=4; card.ncr=5; GAPNS=450;
    rset(6,0); rset(16,3); n64_reset=1; #5000; unlock(); arm(6);
    stamp=cyc;
    pw32(32'h1fff_0050,32'h5353);
    tail_ticks=cyc-stamp;
    if (phase) begin
        for (int j=0;j<phase;j++) begin
            lba_[j]=800000+2*j; cnt_[j]=1;
            job(j,32'h03f0_0000+512*j);
        end
        pw32(32'h1fff_0054,phase);
        lwait(20000);
        if (ls[30:28] || ls[15] || ls[21:16]!=phase || ls[5:0]!=phase ||
            card.cmds!=phase || card.stops) $fatal(1,"bad initial strip phase");
    end
    for (int i=0;i<count;i++) begin
        n=$fscanf(f,"%d %d %d",sf_cart[i],sf_source[i],service_ticks);
        if (n!=3 || sf_cart[i]<'h2530000 || sf_cart[i]+'hde00>'h3700000 ||
            sf_cart[i]%512 || sf_source[i]<0 || service_ticks<1 || service_ticks>100000)
            $fatal(1,"bad empty home");
        card.service[i]=service_ticks;
        for (int k=0;k<56832;k+=2)
            ram.mem[(sf_cart[i]+k)/2]=~rp_pattern(sf_source[i]*512+k);
    end
    for (int i=0;i<308;i++) begin
        n=$fscanf(f,"%d %d",rp_addr[i],rp_bytes[i]);
        if (n!=2 || rp_addr[i]!='h100000+(i/2)*131072+(i%2)*65520 ||
            rp_bytes[i]!=(i==307 ? 45360 : 65520))
            $fatal(1,"wrong signed head shape");
        rp_src[i]=rp_addr[i];
        for (int k=0;k<rp_bytes[i];k+=2)
            ram.mem[(rp_addr[i]+k)/2]=rp_pattern(rp_src[i]+k);
    end
    frame_reset();
    rp_n=0; rp_ring_origin=phase; rr_job=-1; ld_primed=phase;
    sent=0; observed=0; groups=0; reads=0; slip=0; bytes=0;
    nread=0; nbad=0; minfill=99;
    card.use_service=1;
    if (!handoff_file) rp_trace_begin(11);
    else if ($value$plusargs("CAPTURE=%d",handoff_mode)) begin
        if (!(handoff_mode inside {0,11,203,235})) $fatal(1,"invalid readout capture");
        frame_arm(handoff_mode);
    end
    rp_origin=cyc; rp_live=1; frame_mode=1;
    $display("SSTART,%0d,%0d,%0d,%0d,%0d",rp_origin,phase,count,wall,checks);
    for (ld_action=0;ld_action<rows;ld_action++) begin
        n=$fscanf(f,"%d %d %d %d %d",kind,which,planned,budget,span);
        if (n!=5 || kind<0 || kind>2 || planned<0 || budget<=planned ||
            planned+slip<cyc-rp_origin || budget>wall)
            $fatal(1,"invalid PI or list order %0d",ld_action);
        ld_until(planned+slip);
        started=cyc-rp_origin;
        case(kind)
        0: begin
            if (which!=sent || observed!=sent || span<1 || span>8 || sent+span>count ||
                reads!=1+groups*16 || rp_last_hw!=rp_n || rp_byte || rp_streak ||
                rp_ac_byte || rp_rx_byte || rp_tx!=rp_n || rp_rx_job!=rp_n ||
                rp_ac_job!=rp_n || dut.sd_list_inst.head!=((phase+sent)&63) ||
                card.stops!=sent || dut.collect_pending || rp_in)
                $fatal(1,"publication before drain");
            rp_n=span; rp_ring_origin=(phase+sent)&63;
            rp_seen=0; rp_last_hw=0; rp_tx=0; rp_ac_job=0; rp_rx_job=0;
            ld_sent=span;
            for (int i=0;i<span;i++) begin
                cnt_[i]=111; rp_base[i]=sf_cart[sent+i]; lba_[i]=sf_source[sent+i];
                job(i,rp_base[i]);
            end
            ld_until(budget+slip-tail_ticks);
            pw32(32'h1fff_0054,(phase+sent+span)&63);
            finished=cyc-rp_origin;
            $display("SPOST,%0d,%0d,%0d,%0d,%0d,%0d",groups,sent,span,
                     rp_ring_origin,started,finished);
            sent+=span;
            groups++;
        end
        1: begin
            if (which!=observed || sent!=observed+span || span!=rp_n ||
                reads!=1+groups*16 || rp_in) $fatal(1,"unexpected observation");
            ld_poll(1,budget-planned);
            finished=cyc-rp_origin;
            if (rp_seen!=span || rp_last_hw!=span || dut.collect_pending ||
                rp_tx!=span || rp_rx_job!=span || rp_ac_job!=span || card.stops!=sent)
                $fatal(1,"signed strip observation is pending, defer publication");
            for (int i=0;i<span;i++)
                $display("SSD,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                    observed+i,(rp_ring_origin+i)&63,rp_base[i],lba_[i],rp_rx_first[i],
                    rp_first[i],rp_rx[i],rp_ack[i],rp_end[i],rp_post[i],rp_visible[i]);
            observed=sent;
        end
        2: begin
            if (which!=reads || reads>=308 || span!=rp_bytes[reads])
                $fatal(1,"wrong signed strip index");
            rp_slot=reads; rp_floor=99; rp_in=1;
            fburst(32'h1000_0000+rp_addr[reads],span/2,27.83,40,0);
            rp_in=0; finished=cyc-rp_origin;
            $display("SPIECE,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                     reads,rp_addr[reads],span,started,rp_first_tick,finished,rp_floor,observed);
            bytes+=span;
            reads++;
        end
        endcase
        extra=finished-budget-slip;
        if (extra>0) slip+=extra;
    end
    $fclose(f);
    ld_until(wall+slip);
    rp_live=0; frame_mode=0;
    $display("SDONE,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
        cyc-rp_origin,slip,groups,sent,observed,reads,bytes,rp_visits,rp_under,
        rp_polls,rp_stopped,rp_refresh,card.cmds-phase,card.stops);
    if (observed!=count || sent!=count || reads!=308 || bytes!=20160000 ||
        nread*2!=bytes || rp_visits!=count*3552 || rp_polls!=groups || rp_early ||
        rp_dq_bad || rp_badaddr || rp_badgroup || rp_underflow || rp_oe || rp_wrong ||
        nbad || ram.viol || fails || card.cmds-phase!=2*count || card.stops!=count ||
        card.illegal || card.crcerr || dut.sd_list_inst.error || dut.collect_pending ||
        dut.sd_dma_scb.busy || dut.sd_scb.dat_busy || dut.sd_scb.clock_stop ||
        dut.sd_list_inst.head!=((phase+count)&63))
        $fatal(1,"incomplete strip transaction");
    if (handoff_file) begin
        // No recorder, verification sweep, reset or rearming between stages.
        frame_jobs=count;
        handoff_tail=tail_ticks;
        ledger_suite();
        $display("HANDOFF_OK");
        return;
    end
    rp_trace_finish(11);
    // Read all filled bytes after the timed interval and capture are over.
    // Split exactly at each 128 KiB page edge. No extra TAIL or reset.
    readback=0; read_pieces=0; edge_count=0; level=99; nread=0;
    for (int i=0;i<count;i++) begin
        remaining=56832; position=sf_cart[i]; offset=0;
        while (remaining>0) begin
            part=131072-(position%131072);
            if (part>remaining) part=remaining;
            if (part<remaining) edge_count++;
            rp_slot=0; rp_src[0]=sf_source[i]*512+offset; rp_floor=99; rp_in=1;
            before_tick=cyc-rp_origin;
            fburst(32'h1000_0000+position,part/2,27.83,40,0);
            rp_in=0;
            if (rp_floor<level) level=rp_floor;
            $display("SVERIFY,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                     i,offset,position,part,before_tick,cyc-rp_origin,rp_floor);
            remaining-=part; position+=part; offset+=part; read_pieces++; readback+=part;
        end
    end
    $display("SFINAL,%0d,%0d,%0d,%0d,%0d,%0d",readback,read_pieces,edge_count,level,
             dut.sd_list_inst.head,card.stops);
    if (nread*2!=readback || readback!=count*56832 || nbad || rp_underflow || rp_oe ||
        rp_wrong || ram.viol || fails || card.stops!=count || card.cmds-phase!=2*count ||
        dut.sd_list_inst.head!=((phase+count)&63)) $fatal(1,"bad permanent prefix");
    pw32(32'h1fff_0050,0);
    arm(0);
    $display("STRIPS_OK");
endtask
