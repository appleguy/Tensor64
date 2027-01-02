#include "detail.hpp"

#include <algorithm>
#include <deque>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace t64::detail;

namespace {
Ps number(const Json& row, const char* key, Ps fallback = 0) {
    if (!row.contains(key)) return fallback;
    const auto& value = row.at(key);
    if (!value.is_number_unsigned() && (!value.is_number_integer() || value.get<std::int64_t>()<0))
        throw std::invalid_argument(std::string("expected nonnegative integer: ")+key);
    return value.get<Ps>();
}

Ps sum(Ps a, Ps b) {
    if (b > std::numeric_limits<Ps>::max()-a) throw std::overflow_error("memory input sum");
    return a+b;
}

Ps product(Ps a, Ps b) {
    if (a && b > std::numeric_limits<Ps>::max()/a) throw std::overflow_error("memory input product");
    return a*b;
}

struct Line {
    Ps address = 0;
    bool valid = false, dirty = false;
};

struct Access {
    std::optional<std::pair<Ps,Ps>> refill, victim;
    std::string cache_op;
};

class Cache {
public:
    Access access(const Json& event) {
        const auto op = event.at("op").get<std::string>();
        const auto opcode = number(event,"opcode");
        const auto address = number(event,"address");
        if (!event.contains("address")) throw std::invalid_argument("cache address is required");
        const auto index = number(event,"index_address",address);
        if ((address^index)&4095) throw std::invalid_argument("cache aliases must retain the page offset");
        if (op!="cache" && op!="fetch" && op!="read" && op!="write")
            throw std::invalid_argument("unknown CPU access: "+op);
        const bool code = op=="fetch" || (op=="cache" && !(opcode&1));
        const Ps width = code ? 32 : 16;
        const auto aligned = address/width*width;
        const auto bytes = number(event,"bytes",1);
        if (op!="cache" && (!bytes || bytes>width-address%width))
            throw std::invalid_argument("split the access at its cache-line boundary");
        auto& line = (code ? instruction_ : data_)[index/width%512];
        const bool hit = line.valid && line.address==aligned;
        Access result;
        auto writeback = [&] { result.victim = {{line.address,width}}; };
        if (op!="cache") {
            if (!hit) {
                if (line.dirty) writeback();
                result.refill = {{aligned,width}};
                line = {aligned,true,false};
            }
            line.dirty |= op=="write";
            return result;
        }

        switch (opcode) {
        case 0x00:  // Index Invalidate I
        case 0x01:  // Index Writeback Invalidate D
            if (line.dirty) writeback();
            line = {};
            result.cache_op = "index";
            break;
        case 0x04:  // Index Load Tag I/D: tag value is outside this timing model.
        case 0x05:
            result.cache_op = "index";
            break;
        case 0x08:  // Index Store Tag I/D
        case 0x09: {
            const auto tag = number(event,"taglo");
            if (!event.contains("taglo")) throw std::invalid_argument("index store tag needs TagLo");
            const auto state = (tag>>6)&3;
            line = {((tag>>8)&0xfffff)*4096+aligned%4096,(state&2)!=0,!code && state==3};
            result.cache_op = "index";
            break;
        }
        case 0x0d:  // Create Dirty Exclusive D, including a dirty victim on a miss.
            if (!hit && line.dirty) writeback();
            line = {aligned,true,true};
            result.cache_op = result.victim ? "create_dirty_victim" : "create";
            break;
        case 0x10:  // Hit Invalidate I/D
        case 0x11:
            if (hit) line = {};
            result.cache_op = hit ? "invalidate_hit" : "cache_miss";
            break;
        case 0x14:  // Fill I
            result.refill = {{aligned,width}};
            line = {aligned,true,false};
            result.cache_op = "index";
            break;
        case 0x18:  // Hit Writeback I
        case 0x15:  // Hit Writeback Invalidate D
        case 0x19:  // Hit Writeback D
            if (hit && (line.dirty || opcode==0x18)) writeback();
            result.cache_op = !hit ? "cache_miss" : result.victim ? "writeback" : "writeback_clean";
            if (hit && opcode==0x15) line = {};
            if (hit && opcode==0x19) line.dirty = false;
            break;
        default:
            throw std::invalid_argument("unsupported CACHE opcode");
        }
        return result;
    }
private:
    std::array<Line,512> instruction_{}, data_{};
};

std::string prefix(std::size_t i) { return std::to_string(i)+"/"; }

// Cache tags depend on the ordered CPU accesses (VR4300 has no DMA snooping).
// Lower that fixed order to causal events. The board resolves all event times.
class Replay {
public:
    Replay(Board& board, const Json& machine, const Json& work)
        : board_(board), costs_(machine.at("cache")),
          rows_(Ps{1} << (machine.contains("detail") ? machine.at("detail") : machine)
                       .at("rdram").at("row_shift").at("value").get<unsigned>()),
          buffer_lines_(number(costs_,"write_buffer_lines")) {
        for (const auto& event : work.value("prepare",Json::array())) cache_.access(event);
    }

    void cpu(const Json& job) {
        Ps elapsed = 0;
        const auto total = number(job,"in_cache_ps");
        if (job.contains("lines")) return lines(job.at("lines"),total);
        for (const auto& event : job.at("events")) {
            const auto before = number(event,"before_ps");
            elapsed = sum(elapsed,before);
            if (elapsed>total) throw std::invalid_argument("CPU event gaps exceed in_cache_ps");
            const auto access = cache_.access(event);
            private_ps_ = sum(private_ps_,before);
            if (!access.refill && !access.victim && access.cache_op.empty()) continue;
            const auto operation = private_work(sum(private_ps_,access.cache_op.empty() ? 0 :
                                                        number(costs_,access.cache_op.c_str())), {tail_});
            private_ps_ = 0;
            tail_ = operation;
            if (access.refill) {
                const auto [address,bytes] = *access.refill;
                std::vector<std::string> deps{tail_};
                if (auto prior = pending_.find(address); prior!=pending_.end()) deps.push_back(prior->second);
                tail_ = request(Agent::cpu,Direction::read,address,bytes,std::move(deps),bytes==32 ? "i_refill" : "d_refill");
            }
            if (access.victim) post(*access.victim);
            if (access.refill)
                private_ps_ = number(costs_,event.at("op")=="write" ? "store_return" : "read_return");
        }
        tail_ = private_work(sum(private_ps_,total-elapsed),{tail_});
        private_ps_ = 0;
    }

    // Cache-line traffic known by count, not by access: misses evenly apart, each on the next line of a
    // range, and the written lines spread among them. Tags are not used.
    void lines(const Json& work, Ps total) {
        const Ps misses = number(work,"refills"), written = number(work,"writebacks");
        const Ps base = number(work,"address")/16*16, span = std::max<Ps>(number(work,"span",16)/16,1);
        if (written>misses) throw std::invalid_argument("more written lines than misses");
        private_ps_ = 0;
        for (Ps i=0; i<misses; ++i) {
            const auto before = total/(misses+1) + (i<total%(misses+1) ? 1 : 0);
            tail_ = private_work(sum(private_ps_,before),{tail_});
            const auto line = product((lines_+i)%span,16);
            tail_ = request(Agent::cpu,Direction::read,base+line,16,{tail_},"d_refill");
            if ((i+1)*written/misses > i*written/misses) post({base+product(span,16)+line,16});
            private_ps_ = number(costs_,"read_return");
        }
        lines_ += misses;
        tail_ = private_work(sum(private_ps_,total/(misses+1)),{tail_});
        private_ps_ = 0;
    }

    void dma(const Json& job, Agent agent) {
        const Ps burst = number(job,"burst_bytes");
        const Ps slots = number(job,"staging_bursts",1);
        const Ps source_ps = number(job,"source_ps_per_byte");
        if (!burst || !slots) throw std::invalid_argument("DMA burst and staging size must be positive");
        std::deque<std::string> landed;
        std::string source = tail_;
        const bool paced = source_ps!=0;
        const Ps buffers = number(job,"buffers",1);
        if (!buffers) throw std::invalid_argument("a DMA job needs a buffer");
        std::string worked;                          // end of the newest work_ps
        std::deque<std::string> full;                // work that frees each buffer
        for (const auto& transfer : job.at("transfers")) {
            const auto dir = transfer.at("direction").get<std::string>();
            if (dir!="read" && dir!="write") throw std::invalid_argument("unknown DMA direction");
            const auto direction = dir=="read" ? Direction::read : Direction::write;
            const Ps base = number(transfer,"address"), bytes = number(transfer,"bytes");
            if (!transfer.contains("address") || !bytes) throw std::invalid_argument("empty DMA transfer");
            sum(base,bytes);
            const auto gap = number(transfer,"before_ps");
            if (gap) source = tail_ = private_work(gap,{tail_});
            if (full.size()==buffers) {
                tail_ = private_work(0,{tail_,full.front()});
                full.pop_front();
            }
            for (Ps offset=0; offset<bytes;) {
                const auto address = base+offset;
                const auto width = std::min({burst,bytes-offset,rows_-address%rows_});
                std::vector<std::string> ready{tail_};
                if (paced) {
                    std::vector<std::string> feed{source};
                    if (landed.size()==slots) {
                        feed.push_back(landed.front());
                        landed.pop_front();
                    }
                    source = private_work(product(width,source_ps),std::move(feed));
                    ready.push_back(source);
                }
                tail_ = request(agent,direction,address,width,std::move(ready),"dma");
                if (paced) landed.push_back(tail_);
                offset += width;
            }
            if (transfer.contains("work_ps")) {
                std::vector<std::string> needs{tail_};
                if (!worked.empty()) needs.push_back(worked);
                worked = private_work(number(transfer,"work_ps"),std::move(needs));
                full.push_back(worked);
            }
        }
        if (!worked.empty()) tail_ = private_work(0,{tail_,worked});
    }

    void refresh(const Json& job) {
        Job event;
        event.id = child("refresh");
        event.after = {tail_};
        event.request = Request{event.id,"rdram",Agent::refresh,Direction::read,0,1};
        event.price = "refresh";
        event.refresh_cycles = number(job,"cycles");
        event.close_banks = job.at("close_banks").get<std::vector<std::size_t>>();
        tail_ = event.id;
        board_.offer(std::move(event),0);
    }

    void lower(const Json& job, std::size_t i, std::vector<std::string> after) {
        prefix_ = prefix(i);
        serial_ = 0;
        const auto agent = job.at("agent").get<std::string>();
        std::vector<std::string> own;
        if (agent=="cpu" || agent=="rsp") own = {agent};
        if (agent=="pi" || agent=="cartridge") own = {"pi"};
        const auto lanes = job.value("lanes",own);
        for (const auto& lane : lanes)
            if (auto last = lane_tail_.find(lane); last!=lane_tail_.end()) after.push_back(last->second);
        fence("start",number(job,"release_ps"),std::move(after));
        tail_ = prefix_+"start";
        if (agent=="cpu") {
            cpu(job);
        } else if (agent=="rsp") {
            dma(job,Agent::rsp);
        } else if (agent=="pi" || agent=="cartridge") {
            dma(job,agent=="pi" ? Agent::pi : Agent::cartridge);
        } else if (agent=="wait") {
            tail_ = private_work(number(job,"ps"),{tail_});
        } else if (agent=="refresh") {
            refresh(job);
        } else {
            throw std::invalid_argument("unknown job agent: "+agent);
        }
        fence("end",0,{tail_});
        for (const auto& lane : lanes) lane_tail_[lane] = prefix_+"end";
        std::vector<std::string> drains{prefix_+"end"};
        if (agent=="cpu" && !posted_.empty()) drains.push_back(posted_.back());
        fence("drain",0,std::move(drains));
    }

private:
    Board& board_;
    const Json& costs_;
    Ps rows_, buffer_lines_, private_ps_ = 0;
    std::size_t serial_ = 0;
    Cache cache_;
    Ps lines_ = 0;
    std::string prefix_, tail_;
    std::map<std::string,std::string> lane_tail_;       // the last job of each lane: cpu, rsp, pi or any other name
    std::deque<std::string> posted_;
    std::map<Ps,std::string> pending_;

    std::string child(const std::string& kind) {
        return prefix_+kind+"/"+std::to_string(serial_++);
    }

    void fence(const std::string& edge, Ps at, std::vector<std::string> after) {
        Job job;
        job.id = prefix_+edge;
        job.at = at;
        job.after = std::move(after);
        board_.offer(std::move(job),0);
    }

    std::string private_work(Ps ps, std::vector<std::string> after, const char* kind = "work") {
        Job job;
        job.id = child(kind);
        job.after = std::move(after);
        job.private_ps = ps;
        auto id = job.id;
        board_.offer(std::move(job),0);
        return id;
    }

    std::string request(Agent agent, Direction direction, Ps address, Ps bytes,
                        std::vector<std::string> after, const std::string& kind) {
        Job job;
        job.id = child(kind);
        job.request = Request{job.id,"rdram",agent,direction,address,bytes};
        job.price = kind;
        job.basis_end = job.basis_size = bytes;
        job.after = std::move(after);
        auto id = job.id;
        board_.offer(std::move(job),0);
        return id;
    }

    void post(std::pair<Ps,Ps> line) {
        const auto [address,bytes] = line;
        if (buffer_lines_ && posted_.size()==buffer_lines_) {
            tail_ = private_work(0,{tail_,posted_.front()},"buffer");
            posted_.pop_front();
        }
        std::vector<std::string> after{tail_};
        if (!posted_.empty()) after.push_back(posted_.back());
        const auto write = request(Agent::cpu,Direction::write,address,bytes,std::move(after),"writeback");
        if (buffer_lines_) posted_.push_back(write);
        else tail_ = write;
        pending_[address] = write;
    }
};

Json simulate(Board& board, const Json& work, const Json& machine) {
    board.load({{{"jobs",Json::array()}},Json::object(),machine});
    Replay replay(board,machine,work);
    const auto& jobs = work.at("jobs");
    std::map<std::string,std::size_t> ids;
    for (std::size_t i=0; i<jobs.size(); ++i) {
        const auto id = jobs[i].at("id").get<std::string>();
        if (id.empty() || !ids.emplace(id,i).second) throw std::invalid_argument("duplicate or empty job ID");
    }
    Json result = Json::object();
    for (std::size_t i=0; i<jobs.size(); ++i) {
        const auto& job = jobs[i];
        std::vector<std::string> after;
        for (const auto& id : job.value("after",std::vector<std::string>{}))
            after.push_back(prefix(ids.at(id))+"end");
        for (const auto& id : job.value("after_drain",std::vector<std::string>{}))
            after.push_back(prefix(ids.at(id))+"drain");
        for (const auto& id : job.value("after_start",std::vector<std::string>{}))
            after.push_back(prefix(ids.at(id))+"start");
        replay.lower(job,i,std::move(after));
        result[job.at("id").get<std::string>()] = {
            {"start_ps",nullptr},{"end_ps",nullptr},{"drain_ps",nullptr},{"release_ps",number(job,"release_ps")},
            {"queue_wait_ps",0},{"bus_wait_ps",0},{"bus_service_ps",0},{"buffer_wait_ps",0},
            {"i_refills",0},{"d_refills",0},{"writebacks",0}
        };
    }
    sc_core::sc_start();
    if (!board.drained()) throw std::invalid_argument("unresolved memory job dependencies");
    std::unordered_map<std::string,Ps> finished;
    for (const auto& event : board.events()) {
        if (event.kind=="finish") finished[event.job] = event.hi;
        const auto split = event.job.find('/');
        auto& row = result.at(jobs[std::stoul(event.job.substr(0,split))].at("id").get<std::string>());
        const auto child = event.job.substr(split+1);
        if (event.kind=="start" && child=="start") {
            row["start_ps"] = event.lo;
            row["queue_wait_ps"] = event.lo-row.at("release_ps").get<Ps>();
        }
        if (event.kind=="finish" && child=="end") row["end_ps"] = event.hi;
        if (event.kind=="finish" && child=="drain") row["drain_ps"] = event.hi;
        if (event.kind=="start" && child.compare(0,7,"buffer/")==0)
            row["buffer_wait_ps"] = row["buffer_wait_ps"].get<Ps>()+event.lo-finished.at(event.after.front());
        if (event.kind=="bus_wait" || event.kind=="grant") {
            const auto key = event.kind=="bus_wait" ? "bus_wait_ps" : "bus_service_ps";
            row[key] = row[key].get<Ps>()+event.hi-event.lo;
            if (event.kind=="grant") {
                const auto kind = child.substr(0,child.find('/'));
                const auto count = kind=="i_refill" ? "i_refills" : kind=="d_refill" ? "d_refills" :
                                   kind=="writeback" ? "writebacks" : nullptr;
                if (count) row[count] = row[count].get<Ps>()+1;
                row["last_grant_end_ps"] = event.hi;
            }
        }
    }
    return result;
}
} // namespace

int sc_main(int, char**) {
    try {
        sc_core::sc_set_time_resolution(1,sc_core::SC_PS);
        Board board("n64");
        std::string line;
        while (std::getline(std::cin,line)) {
            const auto input = Json::parse(line);
            std::cout << simulate(board,input.at("work"),input.at("machine")).dump() << std::endl;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
