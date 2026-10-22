from .policy import SDState, decide_sd_service


def test_stage_gate_matches_c_contract():
    s = SDState(True, True, False)
    assert decide_sd_service("sched", "stage_begin", s).action == "service"
    assert decide_sd_service("sched", "stage_end", s).action == "none"
    assert decide_sd_service("hold", "stage_begin", s).action == "none"
    assert decide_sd_service("sched", "stage_begin",
                             SDState(True, True, True)).action == "none"
    assert decide_sd_service("sched", "stage_begin",
                             SDState(True, False, False)).action == "none"
    assert decide_sd_service("sched", "stage_begin",
                             SDState(False, True, False)).action == "none"
    assert decide_sd_service("sched", "stage_begin",
                             SDState(True, True, False, True)).action == "none"


def test_last_chance_pass_one_forces_wait_if_pi_in_flight():
    assert decide_sd_service("hold", "pass1_deadline",
                             SDState(True, True, True)).action == "force_wait"
    assert decide_sd_service("sched", "pass1_deadline",
                             SDState(True, True, False)).action == "service"


def test_fence_vs_rsp_policy_gates():
    state = SDState(True, True, False)
    assert decide_sd_service("hold", "fence_poll", state).action == "service"
    assert decide_sd_service("hold", "rsp_wait_end", state).action == "none"
    assert decide_sd_service("sched", "rsp_wait_end", state).action == "service"
