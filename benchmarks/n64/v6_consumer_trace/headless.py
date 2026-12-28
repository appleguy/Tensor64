"""Stream a deterministic headless frontend against the isolated Ares core."""
from pathlib import Path
import json
import shlex
import subprocess

SRC = r'''
#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <cstdio>
#include <string>

struct TraceHost : ares::Platform {
  std::shared_ptr<mia::Pak> firmware, game;
  std::string line;
  bool done = false, failed = false;

  auto pak(ares::Node::Object node) -> std::shared_ptr<vfs::directory> override {
    return node->name() == "Nintendo 64" ? firmware->pak : game->pak;
  }
  auto log(ares::Node::Debugger::Tracer::Tracer node, string_view message) -> void override {
    if(node->name() != "ISViewer") return;
    for(char ch : message) {
      if(ch == '\n') {
        std::puts(line.c_str());
        std::fflush(stdout);
        done |= line == "V6S,END,cases=20,errors=0";
        failed |= line.starts_with("V6S,FAIL,");
        line.clear();
      } else if(line.size() < 1024) {
        line.push_back(ch);
      }
    }
  }
};

int main(int argc, char** argv) {
  if(argc != 2) return 2;
  using namespace ares::Nintendo64;
  TraceHost host;
  ares::platform = &host;
  host.firmware = mia::System::create("Nintendo 64");
  host.game = mia::Medium::create("Nintendo 64");
  if(host.firmware->load() != successful || host.game->load(argv[1]) != successful) return 3;
  option("Enable GPU acceleration", false);
  option("Homebrew Mode", true);
  option("Deterministic Entropy", true);
  ares::Node::System root;
  if(!load(root,"[Nintendo] Nintendo 64 (NTSC)")) return 4;
  option("Expansion Pak", true);
  auto slot = root->find<ares::Node::Port>("Cartridge Slot");
  if(!slot) return 5;
  slot->allocate();
  slot->connect();
  root->power(false);
  cartridge.isviewer.tracer->setTerminal(true);
  for(unsigned frame=0; frame<600 && !host.done && !host.failed; ++frame) root->run();
  root->unload();
  return host.done && !host.failed ? 0 : 6;
}
'''

db = json.loads(Path("compile_commands.json").read_text())
unit, = (x for x in db if x["file"].endswith("/n64/cpu/cpu.cpp"))
cmd = shlex.split(unit["command"])
i = cmd.index("-o")
del cmd[i:i+2]
cmd.remove("-c")
cmd.remove(unit["file"])
root = Path(unit["file"]).parents[3]
subprocess.run(cmd + ["-DMIA_LIBRARY", f"-I{root}", "-x","c++","-","-c","-o","headless.o"],
               input=SRC, text=True, check=True)
lines = subprocess.check_output(["ninja","-t","commands","desktop-ui"],text=True).splitlines()
link, = (s for s in lines if " -o desktop-ui/ares.app/Contents/MacOS/ares " in s)
arguments = shlex.split(link.replace(": && ","",1).split(" && ")[0])
begin = arguments.index("nall/nall/CMakeFiles/nall.dir/main.cpp.o")
end = arguments.index("-o")
libraries = [x for x in arguments[end+2:] if x not in ("hiro/libhiro.a","ruby/libruby.a")]
nall = [x for x in arguments[begin:end] if x.startswith("nall/") and not x.endswith("/main.cpp.o")]
subprocess.run(arguments[:begin] + ["headless.o"] + nall + libraries + [
    f"-Wl,-rpath,{root}/.deps/ares-deps-macos-universal/lib", "-o","v6s-headless"], check=True)
