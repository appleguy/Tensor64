// Gather only practice-time routed input moments. No generated tokens or held rows.
#ifdef NDEBUG
#error "The routed-input diagnostic requires tensor, slot and coverage assertions"
#endif
#define T64_WEIGHT_MODEL_ONLY
#include "weight_pair.cpp"
#include <array>
#include <map>
#include <set>
#include <unistd.h>

struct ExpertInputs {
    std::array<int,24> count{};
    std::vector<float> sums;
    int width = 0;

    void add(const ggml_tensor *x, const ggml_tensor *which, const int32_t *top4, int tokens) {
        assert(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
        assert(which->type == GGML_TYPE_I32 && which->nb[0] == sizeof(int32_t));
        assert(x->ne[2] == tokens && which->ne[0] == 4 && which->ne[1] == tokens);
        assert(ggml_backend_buffer_is_host(x->buffer) && ggml_backend_buffer_is_host(which->buffer));
        if (sums.empty()) {
            width = int(x->ne[0]);
            sums.resize(24*width);
        }
        assert(x->ne[0] == width && (x->ne[1] == 1 || x->ne[1] == 4));
        // Same slot indexing as llama.cpp tools/imatrix. Down has four distinct
        // post-gate inputs; the gate and up projections broadcast one vector.
        for (int i=0; i<tokens; ++i) {
            const auto *ids = (const int32_t *)((const char *)which->data + i*which->nb[1]);
            for (int s=0; s<4; ++s) {
                int e = ids[s];
                assert(e >= 0 && e < 24 && e == top4[i*48+s]);
                const auto *v = (const float *)((const char *)x->data + i*x->nb[2]
                                                + (s % x->ne[1])*x->nb[1]);
                float *sum = sums.data() + e*width;
                ++count[e];
                for (int j=0; j<width; ++j) sum[j] += v[j]*v[j];
            }
        }
    }
};

struct Importance : Routes {
    std::map<std::string,ExpertInputs> inputs;
    std::set<std::string> seen;

    static bool eval(ggml_tensor *t, bool ask, void *opaque) {
        if (t->op != GGML_OP_MUL_MAT_ID) return Routes::collect(t,ask,opaque);
        if (ask) return true;
        auto &self = *static_cast<Importance *>(static_cast<Routes *>(opaque));
        const auto *w=t->src[0], *x=t->src[1], *which=t->src[2];
        int layer=-1;
        if (std::sscanf(w->name,"blk.%d.",&layer)!=1 || layer<0 || layer>=12)
            std::abort();
        assert(w->type==GGML_TYPE_F16 && w->ne[0]==x->ne[0] && w->ne[2]==24);
        if (!self.seen.insert(w->name).second) std::abort();
        self.inputs[w->name].add(x,which,self.ids.data()+layer*4,int(self.ids.size()/48));
        return true;
    }

    void finish(int fd, int tokens) const {
        assert(inputs.size()==36);
        off_t offset=0;
        for (const auto &[name, a] : inputs) {
            int n=0;
            std::printf("INPUT\t%s\t%d\t%ld",name.c_str(),a.width,long(offset));
            for (int count : a.count) {
                n+=count;
                std::printf("\t%d",count);
            }
            assert(n==4*tokens);
            std::putchar('\n');
            const auto bytes=a.sums.size()*sizeof(float);
            if (pwrite(fd,a.sums.data(),bytes,offset)!=ssize_t(bytes)) std::abort();
            offset+=bytes;
        }
    }
};

int main(int argc, char **argv) {
    assert(argc==4);
    llama_backend_init();
    {
        Importance state;
        Model model(argv[1],&state,Importance::eval);
        const int limit=std::stoi(argv[3]);
        int used=0, tokens=0, skipped=0, longest=0;
        std::string question;
        while (used<limit && std::getline(std::cin,question)) {
            assert(!question.empty());
            const auto text=chat_prompt(question);
            IDs input(cap), past;
            const int n=llama_tokenize(model.dictionary,text.data(),int(text.size()),input.data(),
                                       cap,false,true);
            if (n<1 || n>=cap) {
                std::printf("SKIP\t%d\n",used+skipped);
                ++skipped;
                continue;
            }
            input.resize(n);
            state.seen.clear();
            model.step(input,past);
            assert(state.seen.size()==36);
            ++used;
            longest=std::max(n,longest);
            tokens+=n;
        }
        if (used!=limit) return 5;
        state.finish(std::stoi(argv[2]),tokens);
        std::printf("CAL\t%d\t%d\t%d\t%d\n",used,tokens,skipped,longest);
    }
    llama_backend_free();
}
// tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
