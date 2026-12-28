// Delay only the card's DATA drive (including busy and output enable).
// The existing model still receives host commands at the same instant.
// Base model drives at SD clock rising +8 ns. Extra delay is in ps.
int delay_ps = 0, skew_ps = 0, delay_events = 0, delay_faults = 0;
wire [4:0] raw_drive = {doe,d};
logic [4:0] late_drive = 5'h0f;
wire [4:0] at_host = delay_ps ? late_drive : raw_drive;
assign dat = at_host[4] ? at_host[3:0] : 4'hZ;
realtime due_at;
always @(raw_drive) begin
    if (delay_ps) begin
        // The adverse test places alternate data classes on opposite
        // sides of the sampling clock. No physical skew is inferred.
        due_at = $realtime + (delay_ps + (raw_drive[0] ? skew_ps : 0))*0.001;
        late_drive <= #((delay_ps + (raw_drive[0] ? skew_ps : 0))*0.001) raw_drive;
    end
end
always @(late_drive) begin
    if (delay_ps) begin
        delay_events++;
        if ($realtime < due_at-0.0005 || $realtime > due_at+0.0005) delay_faults++;
    end
end
