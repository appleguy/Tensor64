/* Shared lifecycle runner. The model executes between open and close. */
enum jl_action {
    JL_RECOVERY_INSTALL, JL_DISPLAY_INIT, JL_READY_AUX, JL_SP_HALT, JL_SHOW_WORKLOAD,
    JL_VALIDATE_GRANTS, JL_SD_ACQUIRE, JL_READER_BIND, JL_MODEL_CONFIGURE, JL_LIST_START,
    JL_DECODER_INIT, JL_DECODER_RESET,
    JL_FINAL_USE, JL_LIST_DRAIN, JL_SD_RELEASE, JL_READER_UNBIND, JL_CHECK_GUARDS, JL_DONE
};

#define JL_LENGTH(a) (sizeof(a)/sizeof((a)[0]))
/* JL_ACTIONS */

struct jl_session {
    enum jl_action next;
    unsigned bad;
    bool sd_attempted, bound;
};

typedef void (*jl_hook)(struct jl_session *, enum jl_action);

static bool jl_run(struct jl_session *s, const enum jl_action *actions, size_t count,
                   enum jl_action end, jl_hook hook)
{
    enum jl_action begin;
    switch (end) {
    case JL_VALIDATE_GRANTS: begin=JL_RECOVERY_INSTALL; break;
    case JL_DECODER_INIT: begin=JL_VALIDATE_GRANTS; break;
    case JL_FINAL_USE: begin=JL_DECODER_INIT; break;
    case JL_DONE: begin=JL_FINAL_USE; break;
    default: return false;
    }
    if (!hook || !actions || s->next!=begin || count!=(size_t)(end-begin))
        return false;
    /* Validate the complete phase before a physical side effect. */
    for (size_t i=0; i<count; ++i)
        if (actions[i]!=(enum jl_action)(begin+i)) return false;
    for (size_t i=0; i<count; ++i) {
        hook(s,actions[i]);
        ++s->next;
    }
    return true;
}

/* Author · v6-q8-host · Codex GPT-6 · 01a2c2ee-be82-79f0-8a3d-2d08f7258979 · trial-r79.1 */
