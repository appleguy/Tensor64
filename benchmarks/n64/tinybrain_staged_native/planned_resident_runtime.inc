/* Session-owned cart slots have one live binding, published after all 28
 * serial SD and PI joins, and remain allocated through controller handback. */
_Static_assert(RX_SLOTS < 32 && RX_BANDS == 28, "resident state width");
_Static_assert((unsigned)PR_SCRATCH == (unsigned)V8C_CART && PR_RAM_BYTES == V8C_MAX * 512u,
               "ordinary Image C scratch and packed landing grant");

extern bool planned_resident_band(unsigned layer, unsigned role, unsigned expert,
                                  unsigned row, uint32_t sector, unsigned sectors);
static unsigned rx_guard[RX_SLOTS][2], rx_slot[12][24], rx_chosen[12], rx_used[5][12];
static unsigned rx_layer, rx_batch[24], rx_next, rx_limit, rx_ready, rx_alloc, rx_layers;
struct rx_counts { unsigned fills,hits,bypass,fill_bytes,hit_bytes,bypass_bytes; };
static struct rx_counts rx_count[5];
static unsigned rx_hits;

static bool rx_guards(struct v8_image_c *c, bool closing)
{
    for (unsigned i = 0; i < RX_SLOTS; ++i) {
        unsigned lo = v8c_peek(c, pr_slots[i].lo);
        unsigned hi = v8c_peek(c, pr_slots[i].hi);
        if (closing) {
            if (lo != rx_guard[i][0] || hi != rx_guard[i][1]) return false;
        } else {
            rx_guard[i][0] = lo;
            rx_guard[i][1] = hi;
        }
    }
    return true;
}

static int rx_address(uint32_t lba, unsigned n, unsigned *source, bool *hit)
{
    if (!rh.phase || rh.phase > 4 || rx_next >= rx_limit) return -1;
    unsigned expert = rx_batch[rx_next / RX_BANDS];
    unsigned band = rx_next % RX_BANDS;
    unsigned role = pr_order[band].role;
    if (lba < V8C_PACKED_FIRST || owner != (role == 7 ? 7u : 5u) ||
        !planned_resident_band(rx_layer, role, expert, pr_order[band].row,
                               lba - V8C_PACKED_FIRST, n))
        return -1;

    *source = PR_SCRATCH;
    *hit = false;
    unsigned id = rx_slot[rx_layer][expert];
    if (!id) return 3;
    if (id <= pr_layer_end[rx_layer] || id > pr_layer_end[rx_layer+1]) return -1;
    unsigned bit = 1u << (id - 1);
    *hit = rh.phase > 1;
    if (!!(rx_ready & bit) != *hit || n != pr_slots[id-1].band[band].sectors)
        return -1;
    *source = pr_slots[id-1].band[band].cart;
    return 4;
}

static void rx_publish(int kind, bool hit, unsigned bytes)
{
    struct rx_counts *x = rx_count + rh.phase;
    if (kind == 3) {
        ++x->bypass;
        x->bypass_bytes += bytes;
    } else if (hit) {
        ++x->hits;
        x->hit_bytes += bytes;
        ++rx_hits;
    } else {
        ++x->fills;
        x->fill_bytes += bytes;
        /* The transport calls this only after successful PI join and
         * restoration. Every preceding band must have been joined in order. */
        if (rx_next % RX_BANDS == RX_BANDS - 1) {
            unsigned expert = rx_batch[rx_next / RX_BANDS];
            rx_ready |= 1u << (rx_slot[rx_layer][expert] - 1);
        }
    }
    ++rx_next;
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
