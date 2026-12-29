"""Frozen V8 ARC32 on the existing Flux CPU GGUF route."""
import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from active_experts import BLOB, MODEL
from weight_mix import LAYOUTS, mixed_models
from weight_pair import Q4, execute

CPP = r"""
#include <cctype>
#include <iomanip>
#include <stdexcept>

static std::string unhex(const std::string &s) {
    std::string out;
    for (size_t i=0; i<s.size(); i+=2)
        out += char(std::stoi(s.substr(i,2), nullptr, 16));
    return out;
}

static void hex(const std::string &s) {
    for (unsigned char ch : s) std::printf("%02x", unsigned(ch));
}

static IDs tokenize(const llama_vocab *dict, const std::string &s) {
    IDs ids(cap);
    int n = llama_tokenize(dict, s.data(), s.size(), ids.data(), cap, false, false);
    if (n <= 0 || n >= cap) throw std::runtime_error("prompt does not fit c128");
    ids.resize(n);
    return ids;
}

static IDs tail(const IDs &prefix, const IDs &full) {
    if (full.size() <= prefix.size() || !std::equal(prefix.begin(),prefix.end(),full.begin()))
        throw std::runtime_error("literal choice changes the prompt token boundary");
    return IDs(full.begin()+prefix.size(),full.end());
}

static double logp(const float *logits, int id) {
    const double maximum = logits[top(logits)];
    double denom = 0;
    for (int i=0; i<vocab; ++i) denom += std::exp(double(logits[i])-maximum);
    return double(logits[id])-maximum-std::log(denom);
}

static bool visible(const std::string &s) {
    return std::any_of(s.begin(),s.end(),[](unsigned char c){return !std::isspace(c);});
}

struct Line {
    IDs ids;
    std::string text;
    const char *end = "cap";
};

template<class Net>
static Line first_line(Net &model, IDs prompt) {
    Line result;
    while (prompt.size()+result.ids.size()<cap) {
        int id = top(model.step(prompt,result.ids));
        result.ids.push_back(id);
        if (stop(id)) {
            result.end = "eos";
            break;
        }
        const std::string part = model.piece(id);
        for (char c : part) {
            if (c == '\n' && visible(result.text)) {
                result.end = "lf";
                return result;
            }
            result.text += c;
        }
    }
    return result;
}

static void ids(const IDs &values) {
    for (size_t i=0; i<values.size(); ++i) std::printf("%s%d",i?",":"",values[i]);
}

static void line(const char *kind, const IDs &prompt, const Line &reply) {
    std::printf("%s\t%s\t",kind,reply.end);
    ids(prompt);
    std::putchar('\t');
    ids(reply.ids);
    std::putchar('\t');
    hex(reply.text);
    std::putchar('\n');
}

static int self_test() {
    struct Fake {
        std::vector<float> logits = std::vector<float>(vocab,-100);
        int sequence[4] = {2,3,4,7};
        const float *step(IDs &, IDs &past) {
            std::fill(logits.begin(),logits.end(),-100);
            logits[sequence[past.size()]]=0;
            return logits.data();
        }
        std::string piece(int id) {
            return id==2?" \n":id==3?"Yes":"\nignored";
        }
    } model;
    assert(tail({5},{5,6,8}) == IDs({6,8}));
    try { tail({5},{6,8}); std::abort(); } catch (const std::runtime_error &) {}
    auto full = first_line(model,IDs(cap-3,8));
    assert(full.ids == IDs({2,3,4}) && full.text == " \nYes" && !std::strcmp(full.end,"lf"));
    auto limited = first_line(model,IDs(cap-2,8));
    assert(limited.ids == IDs({2,3}) && !std::strcmp(limited.end,"cap"));
    model.sequence[0]=7;
    auto eos = first_line(model,IDs(cap-1,8));
    assert(eos.ids == IDs({7}) && eos.text.empty() && !std::strcmp(eos.end,"eos"));
    std::fill(model.logits.begin(),model.logits.end(),1000);
    assert(std::abs(logp(model.logits.data(),42)+std::log(vocab))<1e-12);
    std::puts("V8 ARC synthetic checks passed");
    return 0;
}

int main(int argc, char **argv) {
    if (argc==2 && !std::strcmp(argv[1],"--self-test")) return self_test();
    const bool preflight = argc==3 && !std::strcmp(argv[1],"--preflight");
    if (argc!=2 && !preflight) return 2;
    llama_backend_init();
    if (preflight) {
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.vocab_only = true;
        auto model = llama_model_load_from_file(argv[2],params);
        if (!model) return 4;
        const auto dict = llama_model_get_vocab(model);
        std::string key, encoded;
        int gold, count;
        int prompts=0, options=0, max_prompt=0, max_explanation=0;
        while (std::cin >> key >> gold >> count >> encoded) try {
            const auto base = "Question: "+unhex(encoded)+"\nAnswer:";
            auto prompt = tokenize(dict,base);
            ++prompts;
            max_prompt = std::max(max_prompt,int(prompt.size()));
            for (int i=0; i<count; ++i) {
                if (!(std::cin >> encoded)) throw std::runtime_error("missing option");
                const auto full = base+" "+unhex(encoded);
                tail(prompt,tokenize(dict,full));
                auto explanation = tokenize(dict,full+"\nExplanation:");
                max_explanation = std::max(max_explanation,int(explanation.size()));
                ++options;
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr,"%s: %s\n",key.c_str(),e.what());
            llama_model_free(model);
            return 3;
        }
        llama_model_free(model);
        llama_backend_free();
        if (prompts!=32) return 5;
        std::printf("prompts=%d options=%d max_prompt=%d max_explanation_prompt=%d\n",
                    prompts,options,max_prompt,max_explanation);
        return 0;
    }
    {
        Model model(argv[1]);
        std::string key, encoded;
        int gold, count;
        while (std::cin >> key >> gold >> count >> encoded) try {
            const auto base = "Question: "+unhex(encoded)+"\nAnswer:";
            auto prompt = tokenize(model.dictionary,base);
            std::vector<IDs> tails, explanation;
            for (int i=0; i<count; ++i) {
                if (!(std::cin >> encoded)) throw std::runtime_error("missing option");
                const auto full = base+" "+unhex(encoded);
                tails.push_back(tail(prompt,tokenize(model.dictionary,full)));
                explanation.push_back(tokenize(model.dictionary,full+"\nExplanation:"));
            }
            std::vector<double> scores;
            std::printf("case\t%s\n",key.c_str());
            for (const auto &choice : tails) {
                IDs forced;
                double total = 0;
                for (int id : choice) {
                    total += logp(model.step(prompt,forced),id);
                    forced.push_back(id);
                }
                if (!std::isfinite(total)) throw std::runtime_error("nonfinite option score");
                scores.push_back(total);
                std::printf("option\t%.17g\t",total);
                ids(choice);
                std::putchar('\n');
            }
            const int selected = int(std::max_element(scores.begin(),scores.end())-scores.begin());
            std::printf("selected\t%d\n",selected);
            line("free",prompt,first_line(model,prompt));
            line("selected_explanation",explanation[selected],first_line(model,explanation[selected]));
            if (selected!=gold) line("gold_explanation",explanation[gold],first_line(model,explanation[gold]));
        } catch (const std::exception &e) {
            std::fprintf(stderr,"%s: %s\n",key.c_str(),e.what());
            return 3;
        }
    }
    llama_backend_free();
}
"""


def make_wire(panel):
    if not isinstance(panel, list) or len(panel) != 32:
        raise ValueError("Expected 32 ARC rows")
    seen = set()
    data = []
    for index, row in enumerate(panel):
        key, question, choices, gold = (row[k] for k in ("id", "question", "choices", "gold"))
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Invalid or repeated ID at {index}")
        seen.add(key)
        if not isinstance(choices, list) or len(choices) < 2:
            raise ValueError(f"{key}: expected literal choices")
        if type(gold) is not int or not 0 <= gold < len(choices):
            raise ValueError(f"{key}: gold must index a choice")
        if any(not isinstance(s, str) or not s.strip() or s != s.strip()
               or any(c in s for c in "\x00\r\n") for s in [question, *choices]):
            raise ValueError(f"{key}: invalid question or choice text")
        if len(set(choices)) != len(choices):
            raise ValueError(f"{key}: duplicate choices")
        strings = [s.encode().hex() for s in [question, *choices]]
        data.append(" ".join(map(str, [index, gold, len(choices), *strings])))
    return "\n".join(data)+"\n"


def parse_output(raw, panel):
    def token_ids(text):
        return list(map(int, text.split(","))) if text else []

    cases = []
    for record in raw.splitlines():
        kind, *fields = record.split("\t")
        if kind == "case":
            if int(fields[0]) != len(cases):
                raise ValueError("Missing or out-of-order ARC case")
            row = panel[len(cases)]
            cases.append(dict(id=row["id"], gold=row["gold"], options=[]))
        elif kind == "selected":
            cases[-1][kind] = int(fields[0])
        elif kind == "option":
            cases[-1]["options"].append(dict(logp=float(fields[0]), ids=token_ids(fields[1])))
        else:
            reason, prompt, reply, body = fields
            cases[-1][kind] = dict(stop=reason, prompt_ids=token_ids(prompt),
                                  generated_ids=token_ids(reply),
                                  text=bytes.fromhex(body).decode("utf-8", errors="replace"),
                                  text_hex=body)
    if len(cases) != len(panel):
        raise ValueError("Incomplete ARC run")
    for row, item in zip(panel, cases):
        if len(item["options"]) != len(row["choices"]) or not {"free","selected_explanation"} <= item.keys():
            raise ValueError(f"Incomplete ARC row {item['id']}")
        if ("gold_explanation" in item) != (item["selected"] != item["gold"]):
            raise ValueError(f"Gold explanation mismatch for {item['id']}")
    return cases


def run(source, raw_panel, flux_panel, self_test, preflight):
    if self_test:
        print(execute(source, ["--self-test"], "", 1), end="")
        return
    if raw_panel is None:
        raw_panel = Path(flux_panel).read_bytes()
    panel = json.loads(raw_panel)
    wire = make_wire(panel)
    weights = {"Q8": MODEL, "Q4": MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))}
    observed = {k: subprocess.check_output(["zhash", p], text=True).split()[0]
                for k, p in weights.items()}
    if observed != {"Q8": BLOB, "Q4": Q4}:
        raise ValueError(f"Frozen weight mismatch: {observed}")
    if preflight:
        print(execute(source, ["--preflight", str(weights["Q4"])], wire, 1), end="")
        return
    models, layouts, handles = mixed_models(weights, ["V8"])
    try:
        layout = layouts["V8"]
        if set(layout["swaps"]) != {f"blk.{i}.attn_v.weight" for i in range(12)}:
            raise ValueError("Unexpected V8 tensor replacement")
        raw = execute(source, [str(models["V8"])], wire, 1, handles)
    finally:
        for fd in handles:
            os.close(fd)
    llama = subprocess.check_output(
        ["git", "-C", Path.home()/"llama.cpp", "rev-parse", "HEAD"], text=True).strip()
    digest = subprocess.check_output(["zhash", "-"], input=raw_panel).decode().split()[0]
    print(json.dumps(dict(model="V8", expert_count=4, kv="F16", context=128,
                          weights=observed, layout=layout, llama_revision=llama,
                          panel_zhash=digest, cases=parse_output(raw,panel)), ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--panel", type=Path, help="ARC32 JSON path on Studio")
    mode.add_argument("--flux-panel", type=Path, help="ARC32 JSON path on Flux")
    mode.add_argument("--self-test", action="store_true", help="synthetic CPU checks only")
    parser.add_argument("--preflight", action="store_true", help="check real panel using vocabulary only")
    args = parser.parse_args()
    if args.preflight and args.self_test:
        parser.error("--preflight requires a panel")
    cpp = "#define T64_WEIGHT_MODEL_ONLY\n"+Path(__file__).with_name("weight_pair.cpp").read_text()+CPP
    local_panel = args.panel.read_bytes() if args.panel else None
    if local_panel is not None:
        make_wire(json.loads(local_panel))
    flux_panel = str(args.flux_panel) if args.flux_panel else None
    imports = ("import json,os,struct,subprocess,sys\nfrom pathlib import Path\n"
               f"MODEL=Path({str(MODEL)!r})\nBLOB={BLOB!r}\nQ4={Q4!r}\nLAYOUTS={LAYOUTS!r}\n")
    payload = imports+"\n".join(inspect.getsource(f) for f in
        (mixed_models,execute,make_wire,parse_output,run))
    payload += f"\nrun({cpp!r},{local_panel!r},{flux_panel!r},{args.self_test!r},{args.preflight!r})\n"
    subprocess.run(["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],
                   input=payload.encode(),check=True)


if __name__ == "__main__":
    main()
