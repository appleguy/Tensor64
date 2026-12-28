    // A single 512 x 16 simple dual-port RAM. The firmware serializes
    // buffer transfers with MEM_SCR busy. Also retain independent SPI
    // traffic to other words during an active transfer.
    wire [8:0] spi_word = {address, mem_word_select};
    wire dma_get = mem_busy && !mem_bus.request && mem_bus.write;
    wire dma_put = mem_busy && mem_bus.ack && !mem_bus.write;

    // The last read owner sees the synchronous RAM output. Save it for
    // that owner when switching ports. SPI wins on simultaneous reads.
    logic [15:0] stage_q, other_q;
    logic last_spi;
    wire [8:0] stage_raddr = mem_read ? spi_word : mem_counter;
    always_ff @(posedge clk) begin
        if (!reset && (mem_read || dma_get)) begin
            stage_q <= mem_buffer[stage_raddr];
            if (last_spi != mem_read) other_q <= stage_q;
            last_spi <= mem_read;
        end
    end
    assign mem_rdata = last_spi ? stage_q : other_q;
    assign mem_bus.wdata = last_spi ? other_q : stage_q;

    // Bus ACK cannot be stalled. On a simultaneous write to a different
    // word, use the free cycle following ACK for SPI. The address may have
    // incremented, but the two received bytes stay valid until the next
    // SPI byte. A duplicate destination keeps the bus write as before.
    logic deferred;
    logic [8:0] saved_word;
    always_ff @(posedge clk) begin
        deferred <= !reset && dma_put && mem_write && (mem_counter != spi_word);
        saved_word <= spi_word;
    end
    wire [8:0] stage_waddr = dma_put ? mem_counter : (deferred ? saved_word : spi_word);
    wire [15:0] stage_wdata = dma_put ? mem_bus.rdata : mem_wdata;
    always_ff @(posedge clk) begin
        if (!reset && (dma_put || mem_write || deferred))
            mem_buffer[stage_waddr] <= stage_wdata;
    end
