#include "detail.hpp"
#include <fstream>
#include <iostream>
#include <memory>

using namespace t64::detail;
namespace {
struct WindowEnd : sc_core::sc_module {
    const Board& board;
    std::string endpoint;
    WindowEnd(sc_core::sc_module_name name, const Board& owner, std::string end)
        : sc_module(name), board(owner), endpoint(std::move(end)) {
        SC_METHOD(check);
        sensitive << board.changed();
        dont_initialize();
    }
    void check() {
        if (board.poll(endpoint)) sc_core::sc_pause();
    }
};
Json read(const char* path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("cannot read ")+path);
    return Json::parse(f);
}
}
int sc_main(int argc, char** argv) {
    try {
        if ((argc!=4 && argc!=5) ||
            (argc==5 && std::string(argv[4])!="--summary" && std::string(argv[4])!="--edges")) {
            std::cerr << "usage: detail_run WORKLOAD LAYOUT MACHINE [--summary|--edges]\n";
            return 2;
        }
        sc_core::sc_set_time_resolution(1,sc_core::SC_PS);
        Board board("n64");
        auto work = read(argv[1]);
        const auto endpoint=work.value("stop_after",std::string());
        std::unique_ptr<WindowEnd> window;
        if (!endpoint.empty()) window=std::make_unique<WindowEnd>("window",board,endpoint);
        board.load({work,read(argv[2]),read(argv[3])});
        sc_core::sc_start();
        if (endpoint.empty() ? !board.drained() : !board.poll(endpoint))
            throw std::logic_error("unresolved job dependencies at quiescence");
        Json elapsed = Json::object();
        std::map<std::string,std::pair<std::optional<Ps>,std::optional<Ps>>> edges;
        for (const auto& event : board.events()) {
            if (event.kind=="start") edges[event.job].first=event.lo;
            if (event.kind=="finish" || event.kind=="latch") edges[event.job].second=event.hi;
        }
        for (const auto& scope : work.value("scopes",Json::array())) {
            const auto start=edges.at(scope.at("start").get<std::string>()).first;
            const auto end=edges.at(scope.at("end").get<std::string>()).second;
            if (!start || !end || *end<*start) throw std::logic_error("scope failed to close");
            elapsed[scope.at("id").get<std::string>()]=*end-*start;
        }
        for (const auto& counter : work.value("window_counts",Json::array())) {
            const auto start=edges.at(counter.at("start").get<std::string>()).first.value();
            const auto end=edges.at(counter.at("end").get<std::string>()).second.value();
            const auto kind=counter.at("kind").get<std::string>();
            const auto prefix=counter.value("prefix",std::string());
            const auto suffix=counter.value("suffix",std::string());
            const auto requester=counter.value("requester",std::string());
            const auto source=counter.value("amount",std::string("events"));
            Ps count=0;
            for (const auto& e : board.events()) {
                if (e.kind!=kind || e.lo<start || e.lo>=end ||
                    e.job.compare(0,prefix.size(),prefix) ||
                    e.job.size()<suffix.size() ||
                    e.job.compare(e.job.size()-suffix.size(),suffix.size(),suffix) ||
                    (!requester.empty() && (!e.request || name(e.request->requester)!=requester)))
                    continue;
                count+=source=="bytes" ? e.request.value().bytes : 1;
            }
            elapsed[counter.at("id").get<std::string>()]=count;
        }
        if (argc==5 && std::string(argv[4])=="--summary") {
            std::cout << elapsed.dump() << '\n';
        } else if (argc==5 && std::string(argv[4])=="--edges") {
            Json chosen = Json::object();
            for (const auto& id : work.at("report_edges")) {
                const auto& [lo,hi] = edges.at(id.get<std::string>());
                if (!lo || !hi) throw std::logic_error("timing edge did not close");
                chosen[id.get<std::string>()] = Json::array({*lo,*hi});
            }
            std::cout << Json{{"spans_ps",elapsed},{"edges_ps",chosen}}.dump() << '\n';
        } else {
            auto receipt = board.observation(work.value("id","detail"));
            for (const auto& [key, value] : elapsed.items()) {
                receipt["counters"].push_back({{"resource","wall"},{"phase",work.value("phase","unknown")},
                                                {"name",key},{"unit","ps"},{"value",value},{"source","explicit_scope"}});
            }
            std::cout << receipt.dump() << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
