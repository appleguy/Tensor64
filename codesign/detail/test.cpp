#include "detail.hpp"
#include <iostream>
#include <tlm_utils/simple_initiator_socket.h>

using namespace t64::detail;
using namespace sc_core;

namespace {
void require(bool condition, const char* reason) {
    if (!condition) throw std::logic_error(reason);
}

Json point(Ps value) {
    return {{"value",value},{"low",value},{"high",value},{"source","synthetic regression fixture"}};
}

Json machine(Ps quantum, Ps row_shift = 11, Ps penalty = 0) {
    Json clocks;
    for (auto a : {"cpu","rsp","pi","vi","cartridge"})
        clocks[a]={{"numerator_ps",quantum},{"denominator",1},{"phase_ps",0}};
    return {{"clocks",clocks},{"rdram",{{"bank_shift",point(20)},{"bank_mask",point(7)},
            {"row_shift",point(row_shift)},{"cycle_ps",point(1)},{"phase_ps",point(0)},
            {"bytes_per_cycle",point(8)},{"command_bytes",point(128)},{"read_hit_cycles",point(98)},
            {"read_miss_cycles",point(98+penalty)},{"write_hit_cycles",point(99)},
            {"write_miss_cycles",point(99+penalty)},
            {"arbitration",{{"value","fifo"},{"allowed",{"fifo","row_hit"}}}}}},
            {"prices",Json::object()}};
}

Json request(const char* id, const char* price, const char* agent, Ps address,
             Ps bytes, Ps at = 0, std::vector<std::string> deps = {}) {
    return {{"id",id},{"price",price},{"clock",agent},{"at",at},{"after",deps},
            {"request",{{"id",id},{"space","rdram"},{"requester",agent},{"direction","read"},
                        {"address",address},{"bytes",bytes}}}};
}

Ps stamp(const Board& board,const char* id,const char* kind) {
    for (const auto& row : board.events())
        if (row.job==id && row.kind==kind) return row.lo;
    throw std::logic_error(std::string("missing event ")+id);
}

struct CartWindow : sc_module {
    const Board& board;
    Ps sd_start = 0, sd_end = 0;
    CartWindow(sc_module_name id, const Board& owner) : sc_module(id), board(owner) {
        SC_THREAD(card);
    }
    void card() {
        // Frozen Task 17 SD fixture. The supplied PI busy interval is external
        // to this fixture's RDRAM path. It is not a continuous RDRAM grant.
        constexpr Ps command=330'000'000, payload=2'379'170'016;
        constexpr Ps idle=11015, loaded=15071;
        wait(sc_time::from_value(command));
        sd_start = sc_time_stamp().value();
        Ps remaining = payload*loaded;
        std::size_t seen = 0;
        bool pi_active = false;
        while (remaining) {
            const auto& events = board.events();
            while (seen < events.size()) {
                const auto& e = events[seen++];
                if (e.job=="pi" && e.kind=="start") pi_active=true;
                if (e.job=="pi" && e.kind=="finish") pi_active=false;
            }
            const Ps rate = pi_active ? idle : loaded;
            const Ps at=sc_time_stamp().value();
            wait(sc_time::from_value((remaining+rate-1)/rate),board.changed());
            remaining -= std::min<Ps>(remaining,(sc_time_stamp().value()-at)*rate);
        }
        sd_end = sc_time_stamp().value();
    }
};

void packet() {
    Board board("board");
    CartWindow cart("cart_window",board);
    auto m=machine(1,20);
    m["prices"]={{"setup",{{"duration_ps",point(159'477'333)},{"memory",false}}},
                 {"projection",{{"duration_ps",point(342'457'667)},{"memory",false}}},
                 {"pi",{{"duration_ps",point(557'751'969)},{"memory",false}}}};
    Json pi={{"id","pi"},{"price","pi"},{"clock","pi"},{"at",489'477'333}};
    Json jobs=Json::array({{{"id","cpu"},{"price","setup"},{"clock","cpu"}},
        pi, {{"id","rsp"},{"price","projection"},{"clock","rsp"},{"after",{"cpu","pi"}}}});
    board.load({{{"jobs",jobs},{"phase","expert"}},Json::object(),m});
    sc_start();
    const std::array<Ps,7> expected{159477333,1047229302,1389686969,489477333,
                                   1047229302,330000000,2859275649};
    auto actual = std::array<Ps,7>{stamp(board,"cpu","finish"),stamp(board,"rsp","start"),
        stamp(board,"rsp","finish"),stamp(board,"pi","start"),stamp(board,"pi","finish"),
        cart.sd_start,cart.sd_end};
    require(actual==expected,"Task 17 hand edges changed");
}

struct Producer : sc_module {
    tlm_utils::simple_initiator_socket<Producer> cache{"cache"}, cart{"cart"};
    explicit Producer(sc_module_name id):sc_module(id) {}
    void offer(bool is_cache) {
        tlm::tlm_generic_payload msg;
        RequestExtension ext;
        ext.job.id = is_cache ? "cpu-miss" : "cart-data";
        ext.job.price = "lease";
        ext.job.clock = is_cache ? Agent::cpu : Agent::cartridge;
        msg.set_extension(&ext);
        msg.set_address(is_cache ? 0x100 : 0x900);
        msg.set_command(is_cache ? tlm::TLM_READ_COMMAND : tlm::TLM_WRITE_COMMAND);
        msg.set_data_length(16);
        auto phase=tlm::tlm_phase(tlm::BEGIN_REQ);
        auto delay=SC_ZERO_TIME;
        auto result = is_cache ? cache->nb_transport_fw(msg,phase,delay) :
                                 cart->nb_transport_fw(msg,phase,delay);
        msg.clear_extension(&ext);
        require(result==tlm::TLM_COMPLETED && msg.is_response_ok(),"socket admission failed");
    }
};

void checkpoint() {
    Board board("board");
    Producer sockets("producer");
    sockets.cache.bind(board.cache);
    sockets.cart.bind(board.cartridge);
    auto m=machine(1,11,5);
    m["clocks"]["vi"]["phase_ps"]=17;
    m["clocks"]["vi"]["numerator_ps"]=20;
    m["prices"]["lease"]={{"duration_ps",point(0)},{"memory",true}};
    m["prices"]["poll"]={{"duration_ps",point(2)},{"memory",false}};
    auto cross=request("copy","lease","rsp",0x7f0,32,10);
    cross["basis"]=Json::array({0,32,32});
    Json jobs=Json::array({request("scan","lease","vi",0x200,16,11),cross,
                           request("pi","lease","pi",0x410,16,8),
                           {{"id","guest-poll"},{"clock","cpu"},{"price","poll"},
                            {"at",7},{"retry_ps",19},{"signal","flag"}}});
    Input input{{{"jobs",jobs}},Json::object(),m};
    board.load(input);
    sockets.offer(true);
    sockets.offer(false);
    board.signal("flag",350);
    sc_start();
    const auto uninterrupted=board.observation("checkpoint");
    require(board.poll("guest-poll"),"poll failed to observe flag");
    require(stamp(board,"scan","start")==17,"VI clock phase lost");
    require(stamp(board,"cpu-miss","release")-stamp(board,"cpu-miss","grant")==105,
            "cold read duration lost access or data cycles");
    require(stamp(board,"cart-data","release")-stamp(board,"cart-data","grant")==106,
            "cold write duration lost access or data cycles");
    require(stamp(board,"copy/row16","request")>stamp(board,"copy/row0","release")-1,
            "cross-row DMA did not preserve byte order");

    board.load(input);
    sockets.offer(true);
    sockets.offer(false);
    board.signal("flag",350);
    board.advance(133);
    auto cut = Json::parse(board.save().dump());
    require(cut.at("now")==133 && !cut.at("active").is_null(),"cut missed an active grant");
    sc_start();
    require(board.observation("checkpoint")==uninterrupted,"pause changed events");
    board.restore(cut);
    sc_start();
    require(board.observation("checkpoint")==uninterrupted,"restore changed events");
}

void observer() {
    Board board("board");
    auto m = machine(1);
    m["rdram"]["cpu_sp_recovery"] = {{"read_ps",point(17)},{"write_ps",point(0)},
                                     {"same_bank",true}};
    m["prices"]["grant"] = {{"duration_ps",point(0)},{"memory",true}};
    m["prices"]["status"] = {{"duration_ps",point(2)},{"memory",false}};
    Json jobs = Json::array({request("cpu-read","grant","cpu",0x100,16),
                             request("sp-halt","grant","rsp",0x200,16)});
    for (const auto at : {50, 220, 230}) {
        jobs.push_back({{"id","status-"+std::to_string(at)},{"clock","cpu"},
                        {"at",at},{"price","status"},{"io_address",0x04040010},
                        {"observe_flag","sp-halt"},{"latch_flag","sp-seen"},
                        {"unless_flag","sp-seen"}});
    }
    board.load({{{"jobs",jobs}},Json::object(),m});
    board.advance(110);
    auto cut = Json::parse(board.save().dump());
    require(cut.at("active").is_null() && cut.at("bus_available")==117,
            "checkpoint missed the channel recovery interval");
    sc_start();
    require(stamp(board,"cpu-read","release")==100,"channel recovery extended CPU latency");
    require(stamp(board,"sp-halt","grant")==117,"SP did not wait for channel recovery");
    require(stamp(board,"status-50","mmio_read")==50,"first status read did not issue");
    require(stamp(board,"sp-seen","latch")==222,"SP halt was not latched by the second read");
    require(stamp(board,"status-230","skip")==230,"latched SP halt did not skip the next read");
    const auto uninterrupted = board.observation("observer");
    board.restore(cut);
    sc_start();
    require(board.observation("observer")==uninterrupted,"observer events changed after restore");
}

void reservation() {
    Board board("board");
    auto m = machine(1);
    m["rdram"]["yield_to_cpu_write_bytes"] = point(16);
    m["prices"]["grant"] = {{"duration_ps",point(0)},{"memory",true}};
    m["prices"]["wire"] = {{"duration_ps",point(0)},{"memory",true},{"wire_cycles",point(2)}};
    auto first = request("first","wire","rsp",0x200,128);
    auto next = request("next","wire","rsp",0x280,128,0,{"first"});
    first["reservation"] = next["reservation"] = "sp-burst";
    auto cpu = request("cpu","grant","cpu",0x100,16,10);
    board.load({{{"jobs",Json::array({first,next,cpu})}},Json::object(),m});
    sc_start();
    require(stamp(board,"first","release")==116,"wire price did not occupy the channel");
    require(stamp(board,"next","grant")==116,"normal contention split the reservation");
    cpu["request"]["direction"] = "write";
    board.load({{{"jobs",Json::array({first,next,cpu})}},Json::object(),m});
    sc_start();
    require(stamp(board,"cpu","grant")==116,"queued write-back could not interrupt the reservation");
    require(stamp(board,"next","grant")==217,"next command did not wait for write-back");

    // Once the next command is committed, a late read misses this edge.
    // A read that was already waiting at commit time still goes first.
    m["rdram"]["rsp_timing"] = {{"read_hit_cycles",point(3)},{"read_miss_cycles",point(3)},
        {"write_hit_cycles",point(2)},{"write_miss_cycles",point(2)},{"admission_cycles",point(6)}};
    first.erase("reservation");
    next.erase("reservation");
    cpu["request"]["direction"] = "read";
    cpu["at"] = 16;
    board.load({{{"jobs",Json::array({first,next,cpu})}},Json::object(),m});
    sc_start();
    require(stamp(board,"next","grant")==21,"late read took an already committed SP turn");
    require(stamp(board,"cpu","grant")==42,"late read did not use the next free edge");
    cpu["at"] = 15;
    board.load({{{"jobs",Json::array({first,next,cpu})}},Json::object(),m});
    sc_start();
    require(stamp(board,"cpu","grant")==21,"early read missed an open SP turn");
}
void reopening() {
    Board board("board");
    auto m = machine(1);
    m["prices"]["grant"] = {{"duration_ps",point(0)},{"memory",true}};
    for (const auto type : {"refill","writeback","uncached"})
        m["rdram"]["cpu_sp_reopen"][type] = {{"cpu_cycles",point(7)},{"rsp_cycles",point(11)}};
    auto cpu = request("cpu-reopen","grant","cpu",0x900,16,0,{"sp-first"});
    auto first = request("sp-first","grant","rsp",0x100,16);
    auto again = request("sp-reopen","grant","rsp",0x110,16,0,{"cpu-reopen"});
    auto hit = request("cpu-hit","grant","cpu",0x120,16,0,{"sp-reopen"});
    auto split = request("cpu-split","grant","cpu",0x100900,16,0,{"cpu-hit"});
    board.load({{{"jobs",Json::array({cpu,first,again,hit,split})}},Json::object(),m});
    board.advance(105);
    const auto cut = board.save();
    sc_start();
    require(stamp(board,"cpu-reopen","release")==207,"SP to CPU did not reopen the row");
    require(stamp(board,"sp-reopen","release")==318,"CPU to SP did not reopen the row");
    require(stamp(board,"cpu-hit","release")==418,"open row incurred a reopening charge");
    require(stamp(board,"cpu-split","release")==518,"other bank incurred a reopening charge");
    const auto uninterrupted = board.observation("reopen");
    board.restore(cut);
    sc_start();
    require(board.observation("reopen")==uninterrupted,"row owner changed after restore");
}
} // namespace

int sc_main(int argc,char** argv) {
    if (argc!=2) return 2;
    sc_set_time_resolution(1,SC_PS);
    try {
        if (std::string(argv[1])=="packet") packet();
        else if (std::string(argv[1])=="checkpoint") checkpoint();
        else if (std::string(argv[1])=="observer") observer();
        else if (std::string(argv[1])=="reservation") reservation();
        else if (std::string(argv[1])=="reopening") reopening();
        else return 2;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
