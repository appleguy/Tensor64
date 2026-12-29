static const unsigned jg_tail_desc[2][4] = {
    {4097,512,448,32},
    {4098,512,224,16},
};
static const struct jg_action jg_tail[] = {
    {0, JG_SD_ISSUE, 0, 0, 0},
    {0, JG_SD_READY, 0, 0, 0},
    {0, JG_PI_ISSUE, 0, 0, 0},
    {0, JG_PI_JOIN_RESTORE, 0, 0, 0},
    {1, JG_SD_ISSUE, 0, 0, 0},
    {0, JG_USE, 0, 0, 0},
    {0, JG_RELEASE, 0, 0, 0},
    {1, JG_SD_READY, 0, 0, 0},
    {1, JG_PI_ISSUE, 0, 0, 0},
    {1, JG_PI_JOIN_RESTORE, 0, 0, 0},
    {1, JG_USE, 0, 0, 0},
    {1, JG_RELEASE, 0, 0, 0},
};
static const struct jg_action jg_keep[] = {
    {0, JG_SD_ISSUE, 0, 0, 0},
    {0, JG_SD_READY, 0, 0, 0},
    {0, JG_PI_ISSUE, 0, 0, 0},
    {0, JG_PI_JOIN_RESTORE, 0, 0, 0},
    {0, JG_USE, 0, 0, 0},
    {0, JG_RELEASE, 0, 0, 0},
    {0, JG_KEEP, 0, 0, 0},
};
static const struct jg_action jg_hit[] = {
    {0, JG_PI_ISSUE, 0, 0, 0},
    {0, JG_PI_JOIN_RESTORE, 0, 0, 0},
    {0, JG_USE, 0, 0, 0},
    {0, JG_RELEASE, 0, 0, 0},
};
static const struct jg_action jg_replace[] = {
    {0, JG_EVICT, 0, 0, 0},
    {0, JG_SD_ISSUE, 0, 0, 0},
    {0, JG_SD_READY, 0, 0, 0},
    {0, JG_PI_ISSUE, 0, 0, 0},
    {0, JG_PI_JOIN_RESTORE, 0, 0, 0},
    {0, JG_USE, 0, 0, 0},
    {0, JG_RELEASE, 0, 0, 0},
    {0, JG_KEEP, 0, 0, 0},
};
