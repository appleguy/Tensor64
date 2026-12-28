"""Stream the .24.6 fixture and unchanged support through a new guest target."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "9c5c6bfc56e4152b3b6effd525565f8f086c9d67"


def pinned(name):
    return subprocess.check_output(["git", "cat-file", "blob",
                                    f"{BASE}:benchmarks/n64/v6_consumer_v1/{name}"],
                                   cwd=HERE, text=True)


def guest():
    src = pinned("consumer.c").split("typedef struct { unsigned in, launch,", 1)[0]
    src = "\n".join(line for line in src.splitlines() if not line.startswith('#include "sdk/'))
    src = src.replace('{"gup4",64,3,2,false}', '{"gate4",64,3,1,false}')
    src = src.replace(', {"head6",128,3,1,true}', '')
    assert '{"head6"' not in src and '{"gate4"' in src
    # The host oracle is also built independently under the original target.
    src = src.replace("shapes=4,raw=1536,logits=384", "shapes=3,raw=768,logits=192")
    return src + "\n" + (HERE / "layout.h").read_text() + (HERE / "guest.inc").read_text()


name = sys.argv[1]
if name == "guest":
    result = guest()
elif name == "test":
    result = "#include <stdbool.h>\n" + (HERE / "layout.h").read_text() + (HERE / "test.inc").read_text()
elif name == "driver":
    result = pinned("build.sh").replace("v6-consumer-v1-20261227", "v6-consumer-stream-20261227")
    result = result.replace("v6_consumer_v1", "v6_consumer_stream")
    result = result.replace('rules=$(<Makefile)', 'rules=$(python3 -B emit.py rules)')
    result = result.replace('build host <consumer.c', 'python3 -B emit.py guest | build host\n'
                            'python3 -B emit.py test | build geometry')
    result = result.replace('sed \'/^#include "sdk\\//d\' consumer.c', 'python3 -B emit.py guest')
    result = result.replace("build embed <embed.S", "python3 -B emit.py embed.S | build embed")
    assert "consumer.c" not in result
elif name == "rules":
    result = pinned("Makefile").replace("v6_consumer_v1", "v6_consumer_stream").replace(
        "T64 V6 Consumer", "T64 V6 Stream")
    result += """
geometry:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -x c - -o obj/geometry_host
	obj/geometry_host
"""
else:
    result = pinned(name)
sys.stdout.write(result)
