enum { PROMPTS = 2, PAIR_TILES = 2*MAX_TILES, NONE = 255 };
typedef struct {
    uint8_t row, tile, activation, a_bank, w_bank, o_bank;
    uint8_t load_activation, load_weight;
} launch_step;

typedef struct {
    launch_step steps[PAIR_TILES];
    unsigned launches, weights, activations;
} schedule;

static schedule plan(shape p, bool reuse)
{
    const unsigned per_row = tile_count(p), width = tile_rows(p);
    schedule result = {.launches = PROMPTS*per_row, .weights = 1, .activations = 1};
    int activation[2] = {-1, -1};
    for (unsigned i = 0; i < result.launches; ++i) {
        const unsigned row = reuse ? i%2 : i/per_row;
        const unsigned tile = reuse ? i/2 : i%per_row;
        launch_step *s = &result.steps[i];
        *s = (launch_step){
            .row=row, .tile=tile, .activation=row*MAX_SLABS+tile/width,
            .a_bank=reuse ? row : (row*p.slabs+tile/width)%2,
            .w_bank=(reuse ? tile : i)%2, .o_bank=i%2,
            .load_activation=NONE, .load_weight=NONE,
        };
    }
    activation[result.steps[0].a_bank] = result.steps[0].activation;
    for (unsigned i = 0; i+1 < result.launches; ++i) {
        launch_step *s = &result.steps[i];
        const launch_step *next = &result.steps[i+1];
        if (activation[next->a_bank] != next->activation) {
            s->load_activation = next->activation;
            activation[next->a_bank] = next->activation;
            ++result.activations;
        }
        // In reuse, prefetch once during the first launch of each tile.
        const unsigned ahead = i + (reuse ? 2 : 1);
        if ((!reuse || i%2 == 0) && ahead < result.launches) {
            s->load_weight = result.steps[ahead].tile;
            ++result.weights;
        }
    }
    return result;
}

static const unsigned activation_dm[] = {0x010, 0x230};
static const unsigned weight_dm[] = {0x640, 0xad0};
static const unsigned output_dm[] = {0x460, 0x4b0};
enum { PAIR_CONST = 0xfa0, PAIR_CONFIG = 0xfc0, PAIR_DMEM = 4096, Q4_OUT = 64 };
_Static_assert(0x010+528 <= 0x230 && 0x230+528 <= 0x460 &&
               0x460+64 <= 0x4b0 && 0x4b0+64 <= 0x640 &&
               0x640+1152 <= 0xad0 && 0xad0+1152 <= PAIR_CONST &&
               PAIR_CONST+16 <= PAIR_CONFIG && PAIR_CONFIG+16 <= PAIR_DMEM,
               "V6S dual-bank DMEM ranges");

static bool plan_valid(shape p, bool reuse, const schedule *sc)
{
    const unsigned n = tile_count(p);
    if (sc->launches != 2*n || sc->weights != (reuse ? n : 2*n) ||
        sc->activations != 2*p.slabs)
        return false;

    int weights[2] = {-1, -1}, acts[2] = {-1, -1}, outputs[2] = {-1, -1};
    unsigned tiles[2] = {0,0};
    unsigned weights_moved = 1, activations_moved = 1, results_moved = 0;
    const launch_step *first = &sc->steps[0];
    if (first->w_bank >= 2 || first->a_bank >= 2)
        return false;
    weights[first->w_bank] = first->tile;
    acts[first->a_bank] = first->activation;
    for (unsigned i = 0; i < sc->launches; ++i) {
        const launch_step *s = &sc->steps[i];
        const unsigned expect_row = reuse ? i%2 : i/n;
        if (s->row != expect_row || s->tile != tiles[s->row]++ ||
            s->activation != s->row*MAX_SLABS+s->tile/tile_rows(p) ||
            s->a_bank >= 2 || s->w_bank >= 2 || s->o_bank != i%2 ||
            acts[s->a_bank] != s->activation || weights[s->w_bank] != s->tile ||
            outputs[s->o_bank] != -1)
            return false;
        outputs[s->o_bank] = i;
        if (i) {
            if (outputs[s->o_bank^1] != (int)i-1)
                return false;
            outputs[s->o_bank^1] = -1;
            ++results_moved;
        }
        if (s->load_weight != NONE) {
            if (s->load_weight >= n || (!reuse && i+1 >= sc->launches))
                return false;
            weights[s->w_bank^1] = s->load_weight;
            ++weights_moved;
        }
        if (s->load_activation != NONE) {
            if (i+1 >= sc->launches || s->load_activation >= 2*MAX_SLABS ||
                sc->steps[i+1].activation != s->load_activation ||
                sc->steps[i+1].a_bank != (s->a_bank^1))
                return false;
            acts[s->a_bank^1] = s->load_activation;
            ++activations_moved;
        }
    }
    return tiles[0] == n && tiles[1] == n && results_moved+1 == 2*n &&
           weights_moved == sc->weights && activations_moved == sc->activations;
}
