from pathlib import Path

c_path = Path('benchmarks/n64/falcon_decoder.c')
m_path = Path('benchmarks/n64/Makefile')
c = c_path.read_text(encoding='utf-8')
m = m_path.read_text(encoding='utf-8')

def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f'{label}: expected one anchor, found {count}')
    return text.replace(old, new, 1)

c = replace_once(c,
'''#ifndef T64_FALCON_SD_PACK_BYTES
#define T64_FALCON_SD_PACK_BYTES 0u
#endif
''',
'''#ifndef T64_FALCON_SD_PACK_BYTES
#define T64_FALCON_SD_PACK_BYTES 0u
#endif
#ifndef T64_FALCON_SD_TEST_FS
#define T64_FALCON_SD_TEST_FS 0
#endif
#if T64_FALCON_SD_TEST_FS && !T64_FALCON_SD_BANK
#error T64_FALCON_SD_TEST_FS requires T64_FALCON_SD_BANK
#endif
''', 'test backend flag')

c = replace_once(c,
'''static bool sd_card_bringup(sd_t *s)
{
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    uint32_t start;
    pi[5] = 0x40u; pi[6] = 0x12u; pi[7] = 7u; pi[8] = 3u;
    if (cart_card_init() != 0 || cart_card_rd_dram(sd_card_geom, 0u, 1u) != 0) {
''',
'''static bool sd_card_bringup(sd_t *s)
{
#if T64_FALCON_SD_TEST_FS
    if (benchmark_dfs_init() != DFS_ESUCCESS) {
        sd_log_err("sd_test_fs_init", 0u);
        return false;
    }
    int rom_bytes = dfs_rom_size(SD_FILE);
    int handle = dfs_open(SD_FILE);
    if (rom_bytes != (int)T64_FALCON_SD_PACK_BYTES || handle < 0) {
        sd_log_err("sd_test_fs_pack", (uint32_t)rom_bytes);
        return false;
    }
    s->rom = (uint32_t)handle;
    sd_card_ready = true;
    return true;
#else
    volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
    uint32_t start;
    pi[5] = 0x40u; pi[6] = 0x12u; pi[7] = 7u; pi[8] = 3u;
    if (cart_card_init() != 0 || cart_card_rd_dram(sd_card_geom, 0u, 1u) != 0) {
''', 'bringup test backend')
c = replace_once(c,
'''    s->prof.sd_raw_ticks = 0;
    return true;
}

static bool sd_card_read_bytes''',
'''    s->prof.sd_raw_ticks = 0;
    return true;
#endif
}

static bool sd_card_read_bytes''', 'bringup backend close')
c = replace_once(c,
'''        uint32_t lba = T64_FALCON_SD_BASE_LBA + offset / SD_CARD_SECTOR_BYTES;
        uint32_t read_start = TICKS_READ();
        int rc = cart_card_rd_dram(sd_card_bounce, lba, sectors);
''',
'''#if T64_FALCON_SD_TEST_FS
        uint32_t sector_start = offset - sector_offset;
        uint32_t read_bytes = sectors * SD_CARD_SECTOR_BYTES;
        int rc = dfs_seek(s->rom, (int)sector_start, SEEK_SET) == DFS_ESUCCESS &&
            dfs_read(sd_card_bounce, 1, (int)read_bytes, s->rom) == (int)read_bytes ? 0 : -1;
#else
        uint32_t lba = T64_FALCON_SD_BASE_LBA + offset / SD_CARD_SECTOR_BYTES;
        int rc = cart_card_rd_dram(sd_card_bounce, lba, sectors);
#endif
        uint32_t read_start = TICKS_READ();
''', 'sector read test backend')
# Move timing before either backend operation.
c = replace_once(c,
'''        uint32_t sector_offset = offset & (SD_CARD_SECTOR_BYTES - 1u);
        uint32_t sectors = (sector_offset + bytes + SD_CARD_SECTOR_BYTES - 1u) / SD_CARD_SECTOR_BYTES;
        if (sectors > SD_CARD_READ_MAX_SECTORS) sectors = SD_CARD_READ_MAX_SECTORS;
#if T64_FALCON_SD_TEST_FS
''',
'''        uint32_t sector_offset = offset & (SD_CARD_SECTOR_BYTES - 1u);
        uint32_t sectors = (sector_offset + bytes + SD_CARD_SECTOR_BYTES - 1u) / SD_CARD_SECTOR_BYTES;
        if (sectors > SD_CARD_READ_MAX_SECTORS) sectors = SD_CARD_READ_MAX_SECTORS;
        uint32_t read_start = TICKS_READ();
#if T64_FALCON_SD_TEST_FS
''', 'read timing start')
c = replace_once(c,
'''        uint32_t read_start = TICKS_READ();
        raw_ticks += TICKS_READ() - read_start;
''',
'''        raw_ticks += TICKS_READ() - read_start;
''', 'read timing duplicate')
c = replace_once(c,
'''#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    if (!sd_card_bringup(s)) return false;
    int rom_bytes = (int)T64_FALCON_SD_PACK_BYTES;
    s->rom = 0;
    sd_pi_base = 0;
''',
'''#if T64_FALCON_SD_BANK && !defined(T64_NATIVE_SMOL)
    if (!sd_card_bringup(s)) return false;
    int rom_bytes = (int)T64_FALCON_SD_PACK_BYTES;
#if !T64_FALCON_SD_TEST_FS
    s->rom = 0;
#endif
    sd_pi_base = 0;
''', 'SD bank handle retention')

m = replace_once(m,
'''MODEL_FALCON_SD_PACK_BYTES ?= 0
MODEL_FALCON_TOKEN_CRC ?= 0
''',
'''MODEL_FALCON_SD_PACK_BYTES ?= 0
MODEL_FALCON_SD_TEST_FS ?= 0
MODEL_FALCON_TOKEN_CRC ?= 0
''', 'Makefile test flag')
m = replace_once(m,
'''\t-DT64_FALCON_SD_PACK_BYTES=$(MODEL_FALCON_SD_PACK_BYTES) -DT64_FALCON_TOKEN_CRC=$(MODEL_FALCON_TOKEN_CRC) \\
''',
'''\t-DT64_FALCON_SD_PACK_BYTES=$(MODEL_FALCON_SD_PACK_BYTES) -DT64_FALCON_SD_TEST_FS=$(MODEL_FALCON_SD_TEST_FS) \\
\t-DT64_FALCON_TOKEN_CRC=$(MODEL_FALCON_TOKEN_CRC) \\
''', 'Makefile test define')
m = replace_once(m,
'''ifneq ($(MODEL_FALCON_SD_BANK),1)
$(MODEL_WEIGHTS_ASSET): $(MODEL_WEIGHTS_FILE_DEP) $(BUILD_CONFIG_STAMP)
\tmkdir -p $(dir $@)
\tcp "$(MODEL_WEIGHTS_FILE)" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_WEIGHTS_ASSET)
endif
''',
'''ifneq ($(MODEL_FALCON_SD_BANK),1)
$(MODEL_WEIGHTS_ASSET): $(MODEL_WEIGHTS_FILE_DEP) $(BUILD_CONFIG_STAMP)
\tmkdir -p $(dir $@)
\tcp "$(MODEL_WEIGHTS_FILE)" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_WEIGHTS_ASSET)
else ifeq ($(MODEL_FALCON_SD_TEST_FS),1)
$(MODEL_WEIGHTS_ASSET): $(MODEL_WEIGHTS_FILE_DEP) $(BUILD_CONFIG_STAMP)
\tmkdir -p $(dir $@)
\tcp "$(MODEL_WEIGHTS_FILE)" "$@"

$(BUILD_DIR)/$(ROM_TARGET).dfs: $(MODEL_WEIGHTS_ASSET)
endif
''', 'Makefile test pack asset')

c_path.write_text(c, encoding='utf-8')
m_path.write_text(m, encoding='utf-8')
print('enabled compile-time file-backed SD-sector test path')
