#include "detail.hpp"
#include <fstream>
#include <iostream>

using namespace t64::detail;
namespace {
Json read(const char* path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("cannot read ")+path);
    return Json::parse(f);
}
}
int sc_main(int argc, char** argv) {
    try {
        if (argc!=4 && argc!=5) {
            std::cerr << "usage: detail_run WORKLOAD LAYOUT MACHINE [--summary]\n";
            return 2;
        }
        sc_core::sc_set_time_resolution(1,sc_core::SC_PS);
        Board board("n64");
        auto work = read(argv[1]);
        board.load({work,read(argv[2]),read(argv[3])});
        sc_core::sc_start();
        if (!board.drained()) throw std::logic_error("unresolved job dependencies at quiescence");
        Json elapsed = Json::object();
        for (const auto& scope : work.value("scopes",Json::array())) {
            std::optional<Ps> start, end;
            for (const auto& e : board.events()) {
                if (e.job==scope.at("start") && e.kind=="start") start=e.lo;
                if (e.job==scope.at("end") && e.kind=="finish") end=e.hi;
            }
            if (!start || !end || *end<*start) throw std::logic_error("scope failed to close");
            elapsed[scope.at("id").get<std::string>()]=*end-*start;
        }
        if (argc==5 && std::string(argv[4])=="--summary") {
            std::cout << elapsed.dump() << '\n';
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
