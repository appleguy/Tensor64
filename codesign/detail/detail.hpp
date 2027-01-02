#pragma once

#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>
#include <nlohmann/json.hpp>
#include <array>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace t64::detail {
using Ps = std::uint64_t;
using Json = nlohmann::json;

struct Clock {
    Ps period_numerator, period_denominator, phase;
    Ps edge(Ps at) const;
};

enum class Agent { cpu, rsp, pi, vi, cartridge, refresh };
enum class Direction { read, write };
const char* name(Agent agent);

struct Request {
    std::string id, address_space;
    Agent requester;
    Direction direction;
    std::uint64_t address, bytes;
};
struct Job {
    std::string id, price;
    std::vector<std::string> after;
    std::optional<Request> request;
    std::optional<Agent> clock;
    std::uint64_t basis_begin = 0, basis_end = 1, basis_size = 1;
    Ps at = 0;
    std::string signal;
    Ps retry_ps = 0;
    std::string observe_flag, latch_flag, unless_flag, reservation;
    Ps io_address = 0;
    std::optional<Ps> private_ps;
    Ps refresh_cycles = 0;
    std::vector<std::size_t> close_banks;
};

struct Event {
    Ps lo, hi;
    std::string kind, cause, resource, job;
    std::vector<std::string> after;
    std::optional<Request> request;
};

struct Input { Json workload, layout, machine; };

struct Part {
    virtual ~Part() = default;
    virtual void load(const Input&) = 0;
    virtual void offer(Job, Ps now) = 0;
    virtual std::optional<Ps> next_event() const = 0;
    virtual void advance(Ps to) = 0;
    virtual void signal(std::string name, Ps now) = 0;
    virtual bool poll(const std::string& name) const = 0;
    virtual Json save() const = 0;
    virtual void restore(const Json&) = 0;
};

// Nonblocking admission copies the request. Completion is observable by ID.
// This extension carries the timing class, dependency IDs and logical ID.
struct RequestExtension : tlm::tlm_extension<RequestExtension> {
    Job job;
    tlm_extension_base* clone() const override { return new RequestExtension(*this); }
    void copy_from(const tlm_extension_base& rhs) override {
        *this = static_cast<const RequestExtension&>(rhs);
    }
};

class Board : public sc_core::sc_module, public Part {
public:
    tlm_utils::simple_target_socket_optional<Board> cache{"cache"};
    tlm_utils::simple_target_socket_optional<Board> cartridge{"cartridge"};
    explicit Board(sc_core::sc_module_name);
    void load(const Input&) override;
    void offer(Job, Ps now) override;
    std::optional<Ps> next_event() const override;
    void advance(Ps to) override;
    void signal(std::string name, Ps now) override;
    bool poll(const std::string& name) const override;
    Json save() const override;
    void restore(const Json&) override;
    Json observation(const std::string& run) const;
    bool drained() const;
    const sc_core::sc_event& changed() const { return changed_; }
    const std::vector<Event>& events() const { return events_; }

private:
    enum class Status { pending, private_work, queued, granted, done };
    struct Slot {
        Job job;
        Status status = Status::pending;
        Ps ready = 0, queued_at = 0, deadline = 0, issue_at = 0;
        std::string blocker;
        std::size_t missing = 0;
    };
    struct Bank { std::optional<std::uint64_t> row; std::optional<std::size_t> last; };
    struct Price { Ps ps; bool memory; Ps wire_cycles; };
    Input input_;
    std::array<Clock, 5> clocks_{};
    std::vector<Bank> banks_;
    std::map<std::string, Price> prices_;
    std::vector<Slot> slots_;
    std::unordered_map<std::string, Ps> flags_;
    std::map<std::string, Ps> pending_signals_;
    std::unordered_set<std::string> job_ids_;
    std::unordered_map<std::string, std::vector<std::size_t>> dependents_;
    std::set<std::size_t> runnable_, working_, queued_;
    bool loading_ = false;
    std::vector<Event> events_;
    std::optional<std::size_t> active_, previous_grant_;
    std::uint64_t bank_shift_ = 0, bank_mask_ = 0, row_shift_ = 0;
    Clock bus_clock_{};
    Ps bytes_per_cycle_ = 0, command_bytes_ = 0;
    std::array<std::array<Ps, 2>, 2> access_cycles_{};
    std::array<std::array<Ps, 2>, 2> rsp_access_cycles_{};
    Ps rsp_admission_ps_ = 0;
    std::array<Ps, 2> cpu_sp_recovery_{};
    std::array<std::array<Ps, 2>, 3> cpu_sp_reopen_{};
    Ps recovery_min_cpu_bytes_ = 0;
    Ps yield_to_cpu_write_bytes_ = 0;
    Ps bus_available_ = 0;
    bool recovery_same_bank_ = false;
    std::string arbitration_;
    Ps epoch_kernel_ = 0, epoch_logical_ = 0;
    sc_core::sc_event wake_, changed_;

    Ps now() const;
    void step();
    void arm();
    void clear_index();
    void index(std::size_t);
    void release_dependency(const std::string&, Ps);
    void enqueue(std::size_t, Ps);
    void complete(Slot&, Ps, bool sample = true);
    void emit(const Slot&, const char* kind, const std::string& cause, Ps lo, Ps hi);
    void grant(Ps);
    std::pair<std::size_t, std::uint64_t> decode(std::uint64_t address) const;
    tlm::tlm_sync_enum ingress(tlm::tlm_generic_payload&, tlm::tlm_phase&, sc_core::sc_time&);
};
} // namespace t64::detail
