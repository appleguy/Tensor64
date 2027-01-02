#include "detail.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace t64::detail {
namespace {
constexpr std::array agents{"cpu", "rsp", "pi", "vi", "cartridge", "refresh"};
constexpr auto never = std::numeric_limits<Ps>::max();

Ps mul_div(Ps a, Ps b, Ps denominator, bool up = false) {
    if (!denominator) throw std::invalid_argument("zero time denominator");
    using Wide = unsigned __int128;
    const auto answer = (Wide(a)*b + (up ? denominator-1 : 0)) / denominator;
    if (answer >= never) throw std::overflow_error("time or address partition overflow");
    return static_cast<Ps>(answer);
}
Ps add(Ps a, Ps b) {
    if (b >= never-a) throw std::overflow_error("time overflow");
    return a+b;
}
Ps setting(const Json& j, const char* key) {
    const auto& parameter = j.at(key);
    const auto v = parameter.at("value").get<Ps>();
    if (v < parameter.at("low").get<Ps>() || v > parameter.at("high").get<Ps>() ||
        parameter.at("source").get<std::string>().empty())
        throw std::invalid_argument(std::string("price or parameter outside sourced range: ") + key);
    return v;
}
Agent agent(const Json& value) {
    const auto label = value.get<std::string>();
    auto it = std::find(agents.begin(), agents.end(), label);
    if (it == agents.end()) throw std::invalid_argument("unknown requester: "+label);
    return static_cast<Agent>(it-agents.begin());
}
Ps ns(Ps ps) { return ps/1000 + (ps%1000 >= 500); }

std::optional<std::size_t> cpu_access(const Request& request) {
    if (request.requester!=Agent::cpu) return {};
    if (request.bytes==16) return request.direction==Direction::read ? 0 : 1;
    if (request.bytes==4 && request.direction==Direction::read) return 2;
    return {};
}

Json request_json(const Request& r) {
    return {{"id",r.id},{"space",r.address_space},{"requester",name(r.requester)},
            {"address",r.address},{"bytes",r.bytes},{"direction",r.direction==Direction::read ? "read" : "write"}};
}
Request request_from(const Json& j) {
    const auto dir = j.at("direction").get<std::string>();
    if (dir != "read" && dir != "write") throw std::invalid_argument("unknown request direction");
    return {j.at("id"), j.at("space"), agent(j.at("requester")), dir=="read" ? Direction::read : Direction::write,
            j.at("address"), j.at("bytes")};
}
Json job_json(const Job& job) {
    return {{"id",job.id},{"price",job.price},{"after",job.after},{"at",job.at},
            {"clock",job.clock ? Json(name(*job.clock)) : Json()},
            {"request",job.request ? request_json(*job.request) : Json()},
            {"basis",{job.basis_begin,job.basis_end,job.basis_size}},
            {"signal",job.signal},{"retry_ps",job.retry_ps},
            {"observe_flag",job.observe_flag},{"latch_flag",job.latch_flag},
            {"unless_flag",job.unless_flag},{"reservation",job.reservation},{"io_address",job.io_address},
            {"private_ps",job.private_ps ? Json(*job.private_ps) : Json()},
            {"refresh_cycles",job.refresh_cycles},{"close_banks",job.close_banks}};
}
Job job_from(const Json& j) {
    Job job;
    job.id = j.at("id");
    job.price = j.value("price", "");
    job.after = j.value("after", std::vector<std::string>{});
    job.at = j.value("at", Ps{0});
    if (j.contains("clock") && !j["clock"].is_null()) job.clock = agent(j["clock"]);
    if (j.contains("request") && !j["request"].is_null()) job.request = request_from(j["request"]);
    if (j.contains("basis")) {
        job.basis_begin = j["basis"].at(0);
        job.basis_end = j["basis"].at(1);
        job.basis_size = j["basis"].at(2);
    }
    job.signal = j.value("signal", "");
    job.retry_ps = j.value("retry_ps", Ps{0});
    job.observe_flag = j.value("observe_flag", "");
    job.latch_flag = j.value("latch_flag", "");
    job.unless_flag = j.value("unless_flag", "");
    job.reservation = j.value("reservation", "");
    job.io_address = j.value("io_address", Ps{0});
    if (j.contains("private_ps") && !j["private_ps"].is_null()) job.private_ps = j["private_ps"];
    job.refresh_cycles = j.value("refresh_cycles", Ps{0});
    job.close_banks = j.value("close_banks", std::vector<std::size_t>{});
    return job;
}
Json event_json(const Event& e) {
    return {{"lo",e.lo},{"hi",e.hi},{"kind",e.kind},{"cause",e.cause},{"resource",e.resource},
            {"job",e.job},{"after",e.after},{"request",e.request ? request_json(*e.request) : Json()}};
}
} // namespace

const char* name(Agent a) { return agents.at(static_cast<std::size_t>(a)); }

Ps Clock::edge(Ps at) const {
    if (!period_numerator || !period_denominator)
        throw std::invalid_argument("invalid clock period");
    if (at <= phase) return phase;
    // Find the first integer-ps rounded-up native clock edge at or after at.
    const auto index = add(mul_div(at-phase-1, period_denominator, period_numerator), 1);
    return add(phase,mul_div(index,period_numerator,period_denominator,true));
}

Board::Board(sc_core::sc_module_name name) : sc_module(name) {
    SC_METHOD(step);
    sensitive << wake_;
    dont_initialize();
    cache.register_nb_transport_fw(this,&Board::ingress);
    cartridge.register_nb_transport_fw(this,&Board::ingress);
}

void Board::load(const Input& input) {
    changed_.cancel();
    input_ = input;
    const auto& m = input_.machine;
    const auto& machine_detail = m.contains("detail") ? m.at("detail") : m;
    for (std::size_t i=0; i<clocks_.size(); ++i) {
        const auto& c = machine_detail.at("clocks").at(agents[i]);
        clocks_[i] = {c.at("numerator_ps"),c.at("denominator"),c.at("phase_ps")};
        if (!clocks_[i].period_numerator || !clocks_[i].period_denominator)
            throw std::invalid_argument("invalid clock");
    }
    const auto& b = machine_detail.at("rdram");
    bank_shift_ = setting(b,"bank_shift");
    bank_mask_ = setting(b,"bank_mask");
    row_shift_ = setting(b,"row_shift");
    bus_clock_ = {setting(b,"cycle_ps"),1,setting(b,"phase_ps")};
    bytes_per_cycle_ = setting(b,"bytes_per_cycle");
    command_bytes_ = setting(b,"command_bytes");
    access_cycles_ = {{{setting(b,"read_miss_cycles"),setting(b,"read_hit_cycles")},
                       {setting(b,"write_miss_cycles"),setting(b,"write_hit_cycles")}}};
    rsp_access_cycles_ = access_cycles_;
    rsp_admission_ps_ = 0;
    if (b.contains("rsp_timing")) {
        const auto& timing = b.at("rsp_timing");
        rsp_access_cycles_ = {{{setting(timing,"read_miss_cycles"),setting(timing,"read_hit_cycles")},
                               {setting(timing,"write_miss_cycles"),setting(timing,"write_hit_cycles")}}};
        rsp_admission_ps_ = mul_div(setting(timing,"admission_cycles"),bus_clock_.period_numerator,1);
    }
    cpu_sp_recovery_ = {};
    cpu_sp_reopen_ = {};
    if (b.contains("cpu_sp_reopen")) {
        const auto& reopen = b.at("cpu_sp_reopen");
        constexpr std::array types{"refill","writeback","uncached"};
        for (std::size_t i=0; i<types.size(); ++i) {
            const auto& row = reopen.at(types[i]);
            cpu_sp_reopen_[i] = {setting(row,"cpu_cycles"),setting(row,"rsp_cycles")};
        }
    }
    recovery_min_cpu_bytes_ = 0;
    yield_to_cpu_write_bytes_ = b.contains("yield_to_cpu_write_bytes") ?
                                setting(b,"yield_to_cpu_write_bytes") : 0;
    recovery_same_bank_ = false;
    if (b.contains("cpu_sp_recovery")) {
        const auto& recovery = b.at("cpu_sp_recovery");
        cpu_sp_recovery_ = {setting(recovery,"read_ps"),setting(recovery,"write_ps")};
        recovery_min_cpu_bytes_ = recovery.value("min_cpu_bytes",Ps{0});
        recovery_same_bank_ = recovery.at("same_bank");
    }
    bus_available_ = 0;
    arbitration_ = b.at("arbitration").at("value");
    const auto& possible = b.at("arbitration").at("allowed");
    if (std::find(possible.begin(), possible.end(), Json(arbitration_)) == possible.end() ||
        (arbitration_!="fifo" && arbitration_!="row_hit" && arbitration_!="pi_first") ||
        row_shift_>=63 || bank_shift_>=63 || bank_mask_>255 ||
        !bus_clock_.period_numerator || !bytes_per_cycle_ ||
        !command_bytes_ || command_bytes_%bytes_per_cycle_)
        throw std::invalid_argument("unsupported RDRAM scenario");
    banks_.assign(bank_mask_+1, {});
    slots_.clear(); flags_.clear(); pending_signals_.clear(); active_.reset(); previous_grant_.reset();
    events_.clear(); prices_.clear();
    job_ids_.clear();
    clear_index();
    epoch_kernel_ = sc_core::sc_time_stamp().value();
    epoch_logical_ = 0;
    for (const auto& [id, row] : m.at("prices").items()) {
        const auto detail_row = row.contains("detail") ? row.at("detail") : row;
        if (detail_row.contains("duration_ps"))
            prices_.emplace(id, Price{setting(detail_row,"duration_ps"), detail_row.at("memory"),
                detail_row.contains("wire_cycles") ? setting(detail_row,"wire_cycles") : 0});
    }
    const auto& work = input_.workload.contains("detail") ? input_.workload.at("detail") : input_.workload;
    std::map<std::string, Json> homes;
    if (input_.layout.contains("homes")) {
        const auto& entries = input_.layout.at("homes");
        if (entries.is_array()) {
            for (const auto& home : entries) {
                auto id = home.value("id",home.at("object").get<std::string>());
                if (!homes.emplace(id,home).second)
                    throw std::invalid_argument("ambiguous linked home: "+id);
            }
        } else {
            for (const auto& [id, home] : entries.items()) homes.emplace(id,home);
        }
    }
    loading_ = true;
    for (auto row : work.at("jobs")) {
        if (row.contains("request") && row["request"].contains("object")) {
            auto& req = row["request"];
            const auto& home = homes.at(req.at("object").get<std::string>());
            const Ps offset = req.value("offset", Ps{0}), width = req.at("bytes");
            const Ps capacity = home.at("bytes");
            if (offset > capacity || width > capacity-offset)
                throw std::invalid_argument("request exceeds its linked object");
            req["address"] = add(home.at("address"), offset);
            req["space"] = home.at("space")=="ram" ? Json("rdram") : home.at("space");
        }
        offer(job_from(row),0);
    }
    loading_ = false;
    arm();
}

Ps Board::now() const { return add(epoch_logical_,sc_core::sc_time_stamp().value()-epoch_kernel_); }

std::pair<std::size_t,std::uint64_t> Board::decode(std::uint64_t address) const {
    return {(address >> bank_shift_) & bank_mask_, address >> row_shift_};
}

void Board::offer(Job job, Ps when) {
    if (when < now() || job.id.empty() || flags_.count(job.id) || !job.basis_size || job.basis_begin > job.basis_end ||
        job.basis_end > job.basis_size || (!job.signal.empty() && !job.retry_ps) ||
        (job.observe_flag.empty()!=job.latch_flag.empty()) ||
        (job.request && (!job.observe_flag.empty() || job.io_address)) || job.clock==Agent::refresh ||
        ((job.request && job.request->requester==Agent::refresh) != (job.refresh_cycles!=0)) ||
        (!job.refresh_cycles && !job.close_banks.empty()) ||
        std::any_of(job.close_banks.begin(),job.close_banks.end(),[&](auto bank){return bank>=banks_.size();}))
        throw std::invalid_argument("invalid offered work: "+job.id);
    if (!job.price.empty() && prices_.find(job.price)==prices_.end())
        throw std::invalid_argument("unpriced: "+job.price);
    if (job_ids_.count(job.id))
        throw std::invalid_argument("duplicate job: "+job.id);
    job.at = std::max(when,job.at);
    if (job.request) {
        const auto& r = *job.request;
        if (!r.bytes || r.address_space!="rdram" || !job.signal.empty() ||
            job.price.empty() || !prices_.at(job.price).memory)
            throw std::invalid_argument("invalid RDRAM request: "+job.id);
        const Ps end = add(r.address,r.bytes);
        if (decode(r.address)!=decode(end-1)) {
            if (job.private_ps || job.refresh_cycles || job.basis_end-job.basis_begin != r.bytes)
                throw std::invalid_argument("cross-row request must be priced by byte");
            const auto group = job.id;
            std::string previous;
            for (Ps start=r.address; start<end;) {
                const auto cut = std::min({end, ((start >> row_shift_)+1)<<row_shift_,
                                                ((start >> bank_shift_)+1)<<bank_shift_});
                auto split = job;
                split.id = group+"/row"+std::to_string(start-r.address);
                if (!previous.empty()) split.after = {previous};
                split.request->address = start;
                split.request->bytes = cut-start;
                split.basis_begin = job.basis_begin+start-r.address;
                split.basis_end = job.basis_begin+cut-r.address;
                previous = split.id;
                offer(std::move(split),when);
                start = cut;
            }
            job.price.clear();
            job.clock.reset();
            job.request.reset();
            job.after = {previous};
        }
    }
    job_ids_.insert(job.id);
    slots_.push_back(Slot{std::move(job),Status::pending,when,0,0,0,{}});
    index(slots_.size()-1);
    if (!loading_) arm();
}

void Board::signal(std::string key, Ps when) {
    if (when < now()) throw std::invalid_argument("flag timestamp is in the past");
    if (job_ids_.count(key) ||
        !flags_.emplace(key,when).second) throw std::invalid_argument("duplicate signal");
    release_dependency(key,when);
    pending_signals_.emplace(std::move(key),when);
    arm();
}
bool Board::poll(const std::string& key) const {
    auto it = flags_.find(key);
    return it!=flags_.end() && it->second<=now();
}

void Board::clear_index() {
    dependents_.clear(); runnable_.clear(); working_.clear(); queued_.clear();
}

void Board::index(std::size_t i) {
    auto& slot = slots_[i];
    if (slot.status==Status::private_work) working_.insert(i);
    if (slot.status==Status::queued) queued_.insert(i);
    if (slot.status!=Status::pending) return;
    slot.missing = 0;
    for (const auto& key : slot.job.after) {
        const auto found = flags_.find(key);
        if (found==flags_.end()) {
            dependents_[key].push_back(i);
            ++slot.missing;
        } else slot.ready = std::max(slot.ready,found->second);
    }
    if (!slot.missing) runnable_.insert(i);
}

void Board::release_dependency(const std::string& key, Ps time) {
    const auto found = dependents_.find(key);
    if (found==dependents_.end()) return;
    for (const auto i : found->second) {
        auto& slot = slots_[i];
        slot.ready = std::max(slot.ready,time);
        if (!--slot.missing) runnable_.insert(i);
    }
    dependents_.erase(found);
}

void Board::enqueue(std::size_t i, Ps at) {
    auto& slot = slots_[i];
    slot.status = Status::queued;
    slot.queued_at = at;
    slot.deadline = at;
    slot.blocker = active_ ? slots_[*active_].job.id : "";
    queued_.insert(i);
    emit(slot,"request","awaiting_grant",at,at);
}

void Board::emit(const Slot& slot, const char* kind, const std::string& cause, Ps lo, Ps hi) {
    const auto& j = slot.job;
    const std::string k(kind);
    const bool on_bus = k=="request" || k=="grant" || k=="release" || k=="bus_wait" ||
                        k=="channel_recovery";
    const bool mmio = k=="work" && j.io_address;
    auto after = j.after;
    if (k=="bus_wait") after = {slot.blocker.empty() ? "unknown" : slot.blocker};
    if (k=="poll") after = {j.signal};
    if (k=="sample") after = {j.observe_flag};
    auto access = on_bus ? j.request : std::nullopt;
    if (mmio) access = Request{j.id,"rcp",Agent::cpu,Direction::read,j.io_address,4};
    events_.push_back({lo,hi,mmio ? "mmio_read" : k,cause,on_bus ? "rdram" : j.request ? t64::detail::name(j.request->requester) :
                       j.clock ? t64::detail::name(*j.clock) : "wall",
                       j.id,std::move(after),std::move(access)});
}

void Board::complete(Slot& s, Ps at, bool sample) {
    if (sample && !s.job.observe_flag.empty()) {
        const bool seen = poll(s.job.observe_flag);
        emit(s,"sample",seen ? "flag_visible" : "flag_clear",at,at);
        if (seen && flags_.try_emplace(s.job.latch_flag,at).second) {
            events_.push_back({at,at,"latch","flag_visible","cpu",s.job.latch_flag,{s.job.id},std::nullopt});
            release_dependency(s.job.latch_flag,at);
        }
    }
    s.status = Status::done;
    if (!flags_.emplace(s.job.id, at).second) throw std::logic_error("job signal already exists");
    release_dependency(s.job.id,at);
    emit(s,"finish","signal",at,at);
    changed_.notify(sc_core::SC_ZERO_TIME);
}

void Board::grant(Ps at) {
    std::optional<std::size_t> pick;
    bool preferred = false;
    std::string reservation;
    bool rsp_continues = false;
    if (previous_grant_ && bus_available_==at) {
        const auto& prior = slots_[*previous_grant_];
        if (prior.deadline==at) reservation = prior.job.reservation;
        if (rsp_admission_ps_ && prior.deadline==at && prior.job.request->requester==Agent::rsp) {
            rsp_continues = std::any_of(queued_.begin(),queued_.end(),[&](auto i) {
                const auto& next = slots_[i].job;
                return next.request->requester==Agent::rsp &&
                       decode(next.request->address)==decode(prior.job.request->address) &&
                       std::find(next.after.begin(),next.after.end(),prior.job.id)!=next.after.end();
            });
        }
    }
    if (!reservation.empty() && yield_to_cpu_write_bytes_ &&
        std::any_of(queued_.begin(),queued_.end(),[&](const auto i) {
        const auto& s = slots_[i];
        return s.job.request->requester==Agent::cpu &&
               s.job.request->direction==Direction::write &&
               s.job.request->bytes==yield_to_cpu_write_bytes_;
    })) reservation.clear();
    for (const auto i : queued_) {
        const auto& s = slots_[i];
        // The next SP command can commit while the current command's data
        // is still on the wire. A CPU read that missed that decision waits
        // for the next turn. Posted writes retain ordinary FIFO priority.
        if (rsp_continues && s.job.request->requester==Agent::cpu &&
            s.job.request->direction==Direction::read && at-s.queued_at < rsp_admission_ps_)
            continue;
        const auto [bank,row] = decode(s.job.request->address);
        const bool priority = s.job.refresh_cycles || (arbitration_=="row_hit" && banks_[bank].row==row) ||
                              (arbitration_=="pi_first" && s.job.request->requester==Agent::pi) ||
                              (!reservation.empty() && reservation==s.job.reservation);
        const auto order = std::tuple(!s.job.refresh_cycles,!priority,s.queued_at,i);
        if (!pick || order < std::tuple(!slots_[*pick].job.refresh_cycles,!preferred,slots_[*pick].queued_at,*pick)) {
            pick = i;
            preferred = priority;
        }
    }
    if (!pick) return;
    auto& s = slots_[*pick];
    queued_.erase(*pick);
    const auto [bank,row] = decode(s.job.request->address);
    const bool hit = banks_[bank].row == row;
    const bool conflict = banks_[bank].row && !hit;
    const auto direction = s.job.request->direction==Direction::write ? 1 : 0;
    const auto& access = s.job.request->requester==Agent::rsp ? rsp_access_cycles_ : access_cycles_;
    const auto beats = mul_div(s.job.request->bytes,1,bytes_per_cycle_,true);
    // One arbitration grant may reserve several consecutive wire commands.
    // offer() splits by row, so only the first command can open a row.
    const auto commands = mul_div(s.job.request->bytes,1,command_bytes_,true);
    const auto later_access = mul_div(commands-1,access[direction][true],1);
    Ps reopen = 0;
    if (conflict && banks_[bank].last) {
        const auto& prior = *slots_[*banks_[bank].last].job.request;
        if (prior.requester==Agent::rsp) {
            if (const auto access=cpu_access(*s.job.request)) reopen=cpu_sp_reopen_[*access][0];
        } else if (s.job.request->requester==Agent::rsp) {
            if (const auto access=cpu_access(prior)) reopen=cpu_sp_reopen_[*access][1];
        }
    }
    const auto cycles = s.job.refresh_cycles ? s.job.refresh_cycles :
        add(reopen,add(prices_.at(s.job.price).wire_cycles,add(beats,add(access[direction][hit],later_access))));
    const auto end = add(at,mul_div(cycles,bus_clock_.period_numerator,1));
    bus_available_ = end;
    if (s.job.request->requester==Agent::cpu && s.job.request->bytes>=recovery_min_cpu_bytes_ &&
        cpu_sp_recovery_[direction] &&
        std::any_of(queued_.begin(),queued_.end(),[&](const auto i) {
            const auto& contender = slots_[i];
            return contender.job.request->requester==Agent::rsp &&
                   (!recovery_same_bank_ || decode(contender.job.request->address).first==bank);
        })) {
        // The CPU's response has arrived. The alternate rule leaves a channel
        // recovery interval before another master can get a grant.
        bus_available_ = bus_clock_.edge(add(end,cpu_sp_recovery_[direction]));
        emit(s,"channel_recovery","cpu_sp_turnaround",end,bus_available_);
    }
    if (s.deadline < at)
        emit(s,"bus_wait","grant_clock_edge",s.deadline,at);
    if (s.job.refresh_cycles) {
        for (const auto closed : s.job.close_banks) banks_[closed] = {};
    } else {
        banks_[bank] = {row,pick};
    }
    emit(s,"grant",s.job.refresh_cycles ? "refresh" : hit ? "row_hit" : conflict ? "row_conflict" : "row_closed",at,end);
    changed_.notify(sc_core::SC_ZERO_TIME);
    s.status = Status::granted;
    s.deadline = end;
    active_ = pick;
    for (const auto i : queued_) slots_[i].blocker = s.job.id;
}

std::optional<Ps> Board::next_event() const {
    Ps best = never;
    const auto at = now();
    for (const auto& [_, time] : pending_signals_) best = std::min(best,time);
    if (active_) best = std::min(best,slots_[*active_].deadline);
    else if (!queued_.empty()) best = std::min(best,bus_clock_.edge(std::max(at,bus_available_)));
    for (const auto i : working_) best = std::min(best,slots_[i].deadline);
    for (const auto i : runnable_) {
        const auto& slot = slots_[i];
        Ps ready = std::max(slot.ready,slot.job.at);
        if (slot.job.clock) ready = clocks_.at(static_cast<unsigned>(*slot.job.clock)).edge(ready);
        best = std::min(best,std::max(at,ready));
    }
    return best==never ? std::nullopt : std::optional<Ps>{best};
}

void Board::arm() {
    wake_.cancel();
    if (auto next = next_event())
        wake_.notify(sc_core::sc_time::from_value(*next-now()));
}

void Board::step() {
    const Ps at = now();
    for (auto it = pending_signals_.begin(); it != pending_signals_.end();) {
        if (it->second == at) {
            events_.push_back({at,at,"signal","external_flag","irq",it->first,{},std::nullopt});
            changed_.notify(sc_core::SC_ZERO_TIME);
            it = pending_signals_.erase(it);
        } else {
            ++it;
        }
    }
    if (active_ && slots_[*active_].deadline==at) {
        auto& s = slots_[*active_];
        for (const auto i : queued_) {
            auto& waiter = slots_[i];
            if (waiter.deadline<at) {
                waiter.blocker = s.job.id;
                emit(waiter,"bus_wait","arbitration",waiter.deadline,at);
                waiter.deadline = at;
            }
        }
        emit(s,"release","rdram_done",at,at);
        complete(s,at);
        previous_grant_ = active_;
        active_.reset();
    }
    for (auto it=working_.begin(); it!=working_.end();) {
        const auto i = *it;
        auto& s = slots_[i];
        if (s.deadline != at) { ++it; continue; }
        it = working_.erase(it);
        if (!s.job.request) {
            complete(s,at);
        } else {
            enqueue(i,at);
        }
    }
    // Drain zero-length fences and same-time releases before choosing a grant.
    bool again;
    do {
        again = false;
        // Submission order still breaks simultaneous ties. Newly ready jobs
        // earlier in that order run on the next same-time pass.
        for (auto it=runnable_.begin(); it!=runnable_.end();) {
            const auto i = *it;
            auto& s = slots_[i];
            auto& job = s.job;
            Ps ready = std::max(s.ready,job.at);
            if (job.clock) ready = clocks_.at(static_cast<unsigned>(*job.clock)).edge(ready);
            if (ready > at) { ++it; continue; }
            if (!job.unless_flag.empty() && poll(job.unless_flag)) {
                runnable_.erase(it);
                emit(s,"skip","branch",at,at);
                complete(s,at,false);
                again = true;
                it = runnable_.upper_bound(i);
                continue;
            }
            Ps span = job.private_ps.value_or(0);
            if (!job.private_ps && !job.price.empty()) {
                const auto price = prices_.at(job.price).ps;
                span = mul_div(price,job.basis_end,job.basis_size) -
                       mul_div(price,job.basis_begin,job.basis_size);
            }
            if (!job.signal.empty()) {
                const bool seen = poll(job.signal);
                emit(s,"poll",seen ? "flag_visible" : "waiting_for_flag",at,add(at,span));
                if (!seen) {
                    s.ready = add(add(at,span),job.retry_ps);
                    ++it;
                    continue;
                }
            }
            s.issue_at = at;
            emit(s,"start","issue",at,at);
            changed_.notify(sc_core::SC_ZERO_TIME);
            runnable_.erase(it);
            if (span) {
                s.status = Status::private_work;
                s.deadline = add(at,span);
                working_.insert(i);
                emit(s,"work",job.request ? "requester_private" : "priced_work",at,s.deadline);
            } else if (job.request) {
                s.deadline = at;
                enqueue(i,at);
            } else {
                complete(s,at);
                again = true;
            }
            it = runnable_.upper_bound(i);
        }
    } while (again);
    if (!active_ && at>=bus_available_ && at==bus_clock_.edge(at)) grant(at);
    arm();
}

void Board::advance(Ps to) {
    if (to < now()) throw std::invalid_argument("advance must move time forward");
    sc_core::sc_start(sc_core::sc_time::from_value(to-now()),sc_core::SC_RUN_TO_TIME);
    // SystemC stops just before dispatch at the endpoint of a timed run.
    if (next_event()==to) sc_core::sc_start(sc_core::SC_ZERO_TIME);
}

tlm::tlm_sync_enum Board::ingress(tlm::tlm_generic_payload& payload, tlm::tlm_phase& phase,
                                  sc_core::sc_time& delay) {
    const auto* ext = payload.get_extension<RequestExtension>();
    if (phase != tlm::BEGIN_REQ || !ext || delay != sc_core::SC_ZERO_TIME ||
        (!payload.is_read() && !payload.is_write()) ||
        !payload.get_data_length()) {
        payload.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
        return tlm::TLM_COMPLETED;
    }
    Job job = ext->job;
    const Agent requester = job.request ? job.request->requester : job.clock.value_or(Agent::cartridge);
    job.request = Request{job.id,"rdram",requester,
                          payload.is_read() ? Direction::read : Direction::write,
                          payload.get_address(),payload.get_data_length()};
    offer(std::move(job),now());
    // This TLM transaction is the admission message. No borrowed payload or
    // callback survives the call. Poll the job flag for actual memory release.
    payload.set_response_status(tlm::TLM_OK_RESPONSE);
    return tlm::TLM_COMPLETED;
}

bool Board::drained() const {
    return pending_signals_.empty() && std::all_of(slots_.begin(),slots_.end(),
        [](const auto& slot){ return slot.status==Status::done; });
}

Json Board::save() const {
    Json slots = Json::array(), banks = Json::array(), events = Json::array();
    for (const auto& s : slots_) {
        slots.push_back({{"job",job_json(s.job)},{"status",static_cast<int>(s.status)},
                         {"ready",s.ready},{"queued",s.queued_at},{"deadline",s.deadline},
                         {"issued",s.issue_at},{"blocker",s.blocker}});
    }
    for (const auto& b : banks_) banks.push_back({{"row",b.row ? Json(*b.row) : Json()},
                                                 {"last",b.last ? Json(*b.last) : Json()}});
    for (const auto& e : events_) events.push_back(event_json(e));
    return {{"version",3},{"now",now()},{"bus_available",bus_available_},{"inputs",{{"workload",input_.workload},
            {"layout",input_.layout},{"machine",input_.machine}}},{"banks",banks},{"slots",slots},{"flags",flags_},
            {"active",active_ ? Json(*active_) : Json()},
            {"previous_grant",previous_grant_ ? Json(*previous_grant_) : Json()},
            {"events",events},{"pending_signals",pending_signals_}};
}

void Board::restore(const Json& snapshot) {
    if (snapshot.at("version") != 3) throw std::invalid_argument("unknown checkpoint version");
    const auto& files = snapshot.at("inputs");
    load({files.at("workload"),files.at("layout"),files.at("machine")});
    epoch_logical_ = snapshot.at("now");
    bus_available_ = snapshot.at("bus_available");
    slots_.clear();
    job_ids_.clear();
    for (const auto& j : snapshot.at("slots")) {
        slots_.push_back({job_from(j.at("job")),static_cast<Status>(j.at("status").get<int>()),
                         j.at("ready"),j.at("queued"),j.at("deadline"),j.at("issued"),
                         j.at("blocker")});
        job_ids_.insert(slots_.back().job.id);
    }
    const auto& banks = snapshot.at("banks");
    for (std::size_t i=0;i<banks_.size();++i) {
        const auto& row = banks.at(i);
        if (row.is_object()) {
            if (!row.at("row").is_null()) banks_[i].row = row.at("row").get<Ps>();
            if (!row.at("last").is_null()) banks_[i].last = row.at("last").get<std::size_t>();
        } else if (!row.is_null()) {
            banks_[i].row = row.get<Ps>();
        }
    }
    flags_ = snapshot.at("flags").get<decltype(flags_)>();
    pending_signals_ = snapshot.at("pending_signals").get<decltype(pending_signals_)>();
    if (!snapshot.at("active").is_null()) active_ = snapshot.at("active").get<std::size_t>();
    if (snapshot.contains("previous_grant") && !snapshot.at("previous_grant").is_null())
        previous_grant_ = snapshot.at("previous_grant").get<std::size_t>();
    for (const auto& e : snapshot.at("events")) {
        events_.push_back({e.at("lo"),e.at("hi"),e.at("kind"),e.at("cause"),e.at("resource"),
                           e.at("job"),e.at("after"),
                           e.at("request").is_null() ? std::nullopt :
                           std::optional<Request>{request_from(e.at("request"))}});
    }
    clear_index();
    for (std::size_t i=0;i<slots_.size();++i) index(i);
    arm();
}

Json Board::observation(const std::string& run) const {
    Json rows = Json::array();
    for (const auto& e : events_) {
        const auto& r = e.request;
        auto access = r ? request_json(*r) : Json();
        if (r) {
            const auto [bank,row] = decode(r->address);
            access["bank"] = bank;
            access["row"] = row;
            access["map_status"] = "scenario";
        }
        const std::string kind = e.kind=="bus_wait" || (e.kind=="poll" && e.cause=="waiting_for_flag") ? "wait" :
                                 e.kind=="grant" || e.kind=="release" || e.kind=="request" ? "service" : "work";
        rows.push_back({{"resource",e.resource},{"kind",kind},{"cause",e.cause},
                        {"phase",input_.workload.value("phase","unknown")},{"window",run},{"job",e.job},
                        {"after",e.after},{"token",nullptr},{"object",r ? Json(r->id) : Json()},
                        {"bytes",r ? Json(r->bytes) : Json()},{"start_ns",ns(e.lo)},{"end_ns",ns(e.hi)},
                        {"raw_start_tick",e.lo},{"raw_end_tick",e.hi},{"source",e.kind},
                        {"clock_error_ns",nullptr},{"access",std::move(access)}});
    }
    return {{"schema","ground.observation.v1"},{"run",run},
            {"source",{{"kind","simulation"},{"path","codesign/detail"},{"exporter","Board::observation"}}},
            {"clock",{{"domain","simulation_ps"},{"origin","workload_release"},{"tick_hz",1'000'000'000'000ULL}}},
            {"events",std::move(rows)},{"counters",Json::array()},
            {"warnings",{"RDRAM scenario parameters are hypotheses unless explicitly marked measured."}}};
}
} // namespace t64::detail
