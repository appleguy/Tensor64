# t64-codesign diagnosis (not part of the freeze): where does A2 fast-PI time go in the SIM?
from codesign.event_sim.calibration import calibrate
from codesign.event_sim.resim import TokenSim
from codesign.event_sim.freeze_pifast import scaled
from codesign.event_sim.freeze_c import P1, CROOT
from codesign.event_sim.freeze_shape import BROOT, BSESSIONS
R=0.7640554533489015
def sums(r):
    tot={}
    for kind,s,e,_ in r.operation_spans:
        for t in (1,2):
            d=max(0,min(e,r.token_starts[t+1])-max(s,r.token_starts[t]))
            tot[kind]=tot.get(kind,0)+d/2
    return {k:round(v/46875,1) for k,v in sorted(tot.items())}
for name,root,sess in (("A2 P1G",CROOT,P1),("CDB3 B",BROOT,BSESSIONS)):
    c=calibrate("p5_sd8_hold_steady",capture_root=root,sessions=sess)
    for rr in (1.0,R):
        r=TokenSim(scaled(c,rr) if rr!=1 else c,"hold",stage_check=False).run()
        print(name,rr,round(r.ms(),1),sums(r))
