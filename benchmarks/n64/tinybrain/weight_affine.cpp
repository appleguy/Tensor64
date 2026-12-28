// PC-only V8 diagnostic. Compile with -ffp-contract=off, no fast math.
#define T64_WEIGHT_MODEL_ONLY
#include "weight_pair.cpp"
#include "ggml-quants.h"
#include "gguf.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <immintrin.h>
#include <map>
#include <set>

// Each AVX2 intermediate pair is bounded by 2*15*128, so maddubs never saturates.
static int dot32(const uint8_t *packed, bool high, const int8_t *codes) {
    __m256i w = _mm256_loadu_si256((const __m256i *)packed);
    if (high) w = _mm256_srli_epi16(w, 4);
    w = _mm256_and_si256(w, _mm256_set1_epi8(15));
    const __m256i x = _mm256_loadu_si256((const __m256i *)codes);
    const __m256i z = _mm256_madd_epi16(_mm256_maddubs_epi16(w,x), _mm256_set1_epi16(1));
    __m128i s = _mm_add_epi32(_mm256_extracti128_si256(z,1), _mm256_castsi256_si128(z));
    s = _mm_hadd_epi32(s,s);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(s,s));
}

struct Terms { int32_t p, n; };
static Terms affine_terms(const block_q4_K &w, const block_q8_K &x) {
    const auto *s = w.scales;
    Terms out{};
    for (int g=0; g<8; ++g) {
        const int scale = g<4 ? (s[g]&63) : (s[g+4]&15) | (s[g-4]>>6)<<4;
        const int minimum = g<4 ? (s[g+4]&63) : (s[g+4]>>4) | (s[g]>>6)<<4;
        out.p += scale*dot32(w.qs + (g/2)*32, g%2, x.qs + 32*g);
        out.n += minimum*(x.bsums[2*g] + x.bsums[2*g+1]);
    }
    return out;
}

static float project(const block_q4_K *w, const block_q8_K *x, int blocks) {
    float sum = 0;
    for (int k=0; k<blocks; ++k) {
        const auto z = affine_terms(w[k], x[k]);
        const float pos = ggml_fp16_to_fp32(w[k].d) * float(z.p);
        const float neg = ggml_fp16_to_fp32(w[k].dmin) * float(z.n);
        sum += x[k].d * (pos-neg);
    }
    return sum;
}

// Original GGUF row order is authoritative even if the CPU backend repacks a tensor.
struct Weights {
    const uint8_t *ptr;
    size_t length;
    gguf_context *file;
    std::map<std::string,const block_q4_K *> rows;
    explicit Weights(const char *path) {
        file = gguf_init_from_file(path, {true,nullptr});
        int fd = open(path,O_RDONLY);
        struct stat st;
        assert(file && fd>=0 && fstat(fd,&st)==0);
        length = st.st_size;
        ptr = (const uint8_t *) mmap(nullptr,length,PROT_READ,MAP_PRIVATE,fd,0);
        assert(ptr!=MAP_FAILED);
        close(fd);
        for (int i=0;i<12;i++) for (auto name : {"gate","up","down"}) {
            std::string key="blk."+std::to_string(i)+".ffn_"+name+"_exps.weight";
            auto id=gguf_find_tensor(file,key.c_str());
            assert(id>=0);
            const bool four = std::strcmp(name,"down") || (i<9 && i%3!=0);
            assert(gguf_get_tensor_type(file,id)==(four ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K));
            if (!four) continue;
            const auto off = gguf_get_data_offset(file)+gguf_get_tensor_offset(file,id);
            const auto size = gguf_get_tensor_size(file,id);
            assert(size==24*768*512/256*sizeof(block_q4_K) && off+size<=length);
            rows[key] = (const block_q4_K *)(ptr+off);
        }
        assert(rows.size()==30);
    }
    ~Weights() { munmap((void*)ptr,length); gguf_free(file); }
};

struct Compare : Routes {
    Weights weights;
    bool observe;
    int calls=0, q6=0;
    std::set<std::string> seen;
    uint64_t outputs=0, changed=0, vectors=0;
    double squared=0, maximum=0;
    Compare(const char *path, bool check) : weights(path), observe(check) {}

    static bool eval(ggml_tensor *t, bool ask, void *opaque) {
        auto *self = static_cast<Compare *>(static_cast<Routes *>(opaque));
        if (t->op!=GGML_OP_MUL_MAT_ID) return Routes::collect(t,ask,opaque);
        if (ask) return true;
        self->project_experts(t);
        return true;
    }

    void project_experts(ggml_tensor *out) {
        const auto *w=out->src[0], *x=out->src[1], *which=out->src[2];
        if (observe && !outputs) std::fprintf(stderr,"AFFINE %s %s %s %ld %ld %ld\n",out->name,w->name,
                                   ggml_backend_buffer_name(w->buffer),w->ne[0],w->ne[1],w->ne[2]);
        if (w->type==GGML_TYPE_Q6_K) { ++q6; return; }
        const auto it=weights.rows.find(w->name);
        assert(w->type==GGML_TYPE_Q4_K && it!=weights.rows.end());
        int layer=-1;
        assert(std::sscanf(w->name,"blk.%d.",&layer)==1 && layer>=0 && layer<12);
        if (!seen.insert(w->name).second) std::abort();
        ++calls;
        const int n=w->ne[0], m=w->ne[1], experts=which->ne[0], tokens=which->ne[1];
        assert(((n==768 && m==512) || (n==512 && m==768)) && w->ne[2]==24);
        assert(x->type==GGML_TYPE_F32 && out->type==GGML_TYPE_F32 && which->type==GGML_TYPE_I32);
        assert(experts==4 && x->ne[0]==n && (x->ne[1]==1 || x->ne[1]==4) && x->ne[2]==tokens);
        assert(out->ne[0]==m && out->ne[1]==4 && out->ne[2]==tokens);
        assert(x->nb[0]==4 && out->nb[0]==4 && which->nb[0]==4);
        assert(ggml_backend_buffer_is_host(x->buffer) && ggml_backend_buffer_is_host(out->buffer)
               && ggml_backend_buffer_is_host(which->buffer));
        for (int i=0; i<tokens; ++i) {
            block_q8_K quant[4][3]{};
            for (int k=0; k<x->ne[1]; ++k) {
                const auto *input=(const float *)((char *)x->data + x->nb[2]*i + x->nb[1]*k);
                quantize_row_q8_K_ref(input,quant[k],n);
                vectors += n/256;
            }
            for (int j=0; j<experts; ++j) {
                const int e=((int32_t *)((char *)which->data + which->nb[1]*i))[j];
                assert(e>=0 && e<24 && e==ids[i*48+4*layer+j]);
                const auto *row=it->second+size_t(e)*m*(n/256);
                auto *dst=(float *)((char *)out->data+out->nb[2]*i+out->nb[1]*j);
                for (int r=0;r<m;++r) {
                    const float value=project(row+r*(n/256),quant[j%x->ne[1]],n/256);
                    const double err=std::abs(double(value)-dst[r]);
                    assert(std::isfinite(err));
                    ++outputs;
                    changed += value!=dst[r];
                    squared += err*err;
                    maximum=std::max(maximum,err);
                    if (!observe) dst[r]=value;
                }
            }
        }
    }
    void check() {
        assert(calls==30 && q6==6 && seen.size()==30);
        assert(std::find(ids.begin(),ids.end(),-1)==ids.end());
        calls=q6=0;
        seen.clear();
    }
};

static void test_terms() {
    for (int i=0; i<256; ++i) {
        block_q4_K w{};
        block_q8_K x{};
        int pos=0,neg=0;
        for(int g=0;g<8;++g) {
            int s=(i+17*g)%64, m=(i*5+13*g)%64;
            if (g<4) { w.scales[g]=s; w.scales[g+4]=m; }
            else {
                w.scales[g-4] |= (s>>4)<<6;
                w.scales[g] |= (m>>4)<<6;
                w.scales[g+4] = (s&15) | ((m&15)<<4);
            }
            for(int j=0;j<32;++j) {
                int k=g*32+j, code=(i+11*k)%256-128, nibble=(i+5*j+7*g)%16;
                w.qs[g/2*32+j] |= nibble<<(4*(g%2));
                x.qs[k]=code;
                x.bsums[k/16]+=code;
                pos+=s*nibble*code;
                neg+=m*code;
            }
        }
        auto terms=affine_terms(w,x);
        assert(terms.p==pos && terms.n==neg);
    }
    float input[256]={};
    block_q8_K x{};
    quantize_row_q8_K_ref(input,&x,256);
    assert(x.d==0 && x.qs[0]==0);
    input[0]=127; input[1]=-127; input[2]=0.5f; input[3]=-1.5f;
    quantize_row_q8_K_ref(input,&x,256);
    assert(x.d==-1 && x.qs[0]==-127 && x.qs[1]==127 && x.qs[2]==0 && x.qs[3]==2);
    std::swap(input[0],input[1]);
    quantize_row_q8_K_ref(input,&x,256);
    assert(x.d==1 && x.qs[0]==-127 && x.qs[1]==127);
}

int main(int argc,char **argv) {
    assert(argc==3);
    const bool probe=std::string(argv[2])=="probe";
    const bool direct=std::string(argv[2])=="direct";
    const bool routed=std::string(argv[2])=="request-routes";
    const bool requests=direct || routed || std::string(argv[2])=="requests";
    llama_backend_init();
    test_terms();
    {
        Compare state(argv[1],probe || std::string(argv[2])=="observe" || std::string(argv[2])=="check");
        Model model(argv[1],&state,Compare::eval);
        constexpr int think=13;
        if (direct && model.piece(think)!="<think>") return 5;
        std::string id;
        while(std::cin>>id) {
            int n, m=0;
            IDs prompt, fixed;
            if (requests) {
                std::string question;
                if (std::cin.get()!='\t' || !std::getline(std::cin,question) || question.empty()) return 3;
                const auto text=chat_prompt(question);
                prompt.resize(cap);
                n=llama_tokenize(model.dictionary,text.data(),int(text.size()),prompt.data(),cap,false,true);
                if (n<1 || n>=cap) return 4;
                prompt.resize(n);
                std::printf("PROMPT\t%s\t",id.c_str());
                for (int j=0;j<n;++j) std::printf("%s%d",j?",":"",prompt[j]);
                std::putchar('\n');
            } else {
                if (!(std::cin>>n>>m) || n<1 || n>=cap || m<0 || m>cap-n) return 3;
                prompt.resize(n);
                fixed.resize(m);
                for(auto *v : {&prompt,&fixed}) for (auto &i:*v) {
                    if (!(std::cin>>i) || i<0 || i>=vocab) return 3;
                }
            }
            IDs past;
            const int count=probe ? 1 : (m ? m : cap-n);
            for(int i=0;i<count;++i) {
                const float *logits=model.step(prompt,past);
                int predicted=top(logits);
                if (direct && i==0) {
                    // Replay only affected prompts. No change to any later logits or to KV.
                    if (predicted!=think) return 6;
                    predicted=0;
                    for (int j=1;j<vocab;++j)
                        if (j!=think && logits[j]>logits[predicted]) predicted=j;
                }
                state.check();
                if (routed || (!requests && id[0]=='R') || probe) {
                    std::printf("STEP\t%s\t%d\t%d\t",id.c_str(),i,predicted);
                    for(size_t j=0;j<state.ids.size();++j) std::printf("%s%d",j?",":"",state.ids[j]);
                    std::putchar('\n');
                }
                past.push_back(m ? fixed[i] : predicted);
                if (stop(past.back())) break;
            }
            std::printf("OUT\t%s\t",id.c_str());
            for (size_t j=0;j<past.size();++j) std::printf("%s%d",j?",":"",past[j]);
            std::putchar('\t');
            model.render(past); std::putchar('\n');
            if (requests) {
                std::printf("BYTES\t%s",id.c_str());
                for (auto token:past) std::printf("\t%zu",stop(token) ? size_t(0) : model.piece(token).size());
                std::putchar('\n');
            }
        }
        std::printf("STAT\t%lu\t%lu\t%lu\t%.17g\t%.17g\n",state.vectors,state.outputs,
                    state.changed,state.squared,state.maximum);
    }
    llama_backend_free();
}
// tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.45.21.8
