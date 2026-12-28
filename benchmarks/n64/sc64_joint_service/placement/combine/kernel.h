/* v0 at 8001917c in the reference holds row + 10400. Preserve every word
 * through the delay store, except the four selected load displacements. */
typedef void (*kernel)(uint8_t *);
#ifdef __mips__
void combine_orig(uint8_t *);
void combine_shift(uint8_t *);
#define KERNEL(fn,a,b,c,d) \
    ".balign 32\n.space 24\n.globl " #fn "\n.ent " #fn "\n" #fn ":\n" \
    "or $2,$4,$0\n" \
    "mtc1 $0,$f5\n" \
    "addiu $3,$2,-10400\n" \
    "addiu $3,$3,3072\n" \
    "lwc1 $f9,19472($3)\n" \
    "lwc1 $f8,19476($3)\n" \
    "lwc1 $f7,19480($3)\n" \
    "lwc1 $f6,19484($3)\n" \
    "addiu $2,$3,-3072\n" \
    "nop\n" \
    "1: lwc1 $f0," #a "($2)\n" \
    "lwc1 $f2," #b "($2)\n" \
    "mul.s $f3,$f9,$f0\n" \
    "nop\n" \
    "lwc1 $f1," #c "($2)\n" \
    "lwc1 $f0," #d "($2)\n" \
    "lwc1 $f4,0($2)\n" \
    "addiu $2,$2,4\n" \
    "mul.s $f2,$f8,$f2\n" \
    "nop\n" \
    "add.s $f3,$f3,$f5\n" \
    "mul.s $f1,$f7,$f1\n" \
    "nop\n" \
    "add.s $f2,$f2,$f3\n" \
    "mul.s $f0,$f6,$f0\n" \
    "nop\n" \
    "add.s $f1,$f1,$f2\n" \
    "add.s $f0,$f0,$f1\n" \
    "add.s $f0,$f4,$f0\n" \
    "bne $3,$2,1b\n" \
    "swc1 $f0,-4($2)\n" \
    "jr $31\nnop\n.end " #fn "\n"
__asm__(".pushsection .text\n.set push\n.set noreorder\n.set nomacro\n"
        KERNEL(combine_orig,10240,13312,16384,19456)
        KERNEL(combine_shift,10256,13328,16400,19472)
        ".set pop\n.popsection\n");
#undef KERNEL
#else
static float read_f(const uint8_t *ptr)
{
    float x;
    memcpy(&x, ptr, sizeof x);
    return x;
}

static void host_combine(uint8_t *row, unsigned offset, bool reverse)
{
    for (unsigned i = 0; i < 768; ++i) {
        float sum = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned r = reverse ? 3-k : k;
            float product = read_f(row + 22544 + 4*r) *
                            read_f(row + offset + 3072*r + 4*i);
            sum = product + sum;
        }
        float result = read_f(row + 4*i) + sum;
        memcpy(row + 4*i, &result, sizeof result);
    }
}

static void combine_orig(uint8_t *arg) { host_combine(arg-10400, 10240, false); }
static void combine_shift(uint8_t *arg) { host_combine(arg-10400, 10256, false); }
#endif
