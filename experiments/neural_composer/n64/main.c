/* Tensor64 Neural Composer audio-only ROM.
 * Synthetic T64S fixture only. No ML inference or physical timing claims.
 * All console use must be serialized by scripts/sc64_lock.py.
 */
#include <libdragon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "t64s.h"
#include "gru_shape.h"
#include "rsp_i8.h"
#include <stdlib.h>
#include "demo_score.h"
#include "../../../benchmarks/n64/crash_recovery.h"
#include "../../../benchmarks/n64/sc64aux.h"

#ifndef T64_SHAPE_STEPS_PER_SECOND
#define T64_SHAPE_STEPS_PER_SECOND 0
#endif
#if T64_SHAPE_STEPS_PER_SECOND < 0 || T64_SHAPE_STEPS_PER_SECOND > 24
#error "T64_SHAPE_STEPS_PER_SECOND must be 0..24"
#endif
#ifndef NC_RSP_ENABLE
#define NC_RSP_ENABLE 0
#endif
#define WAVE_PERIOD 32u
#ifndef SYNTH_VOICES
#define SYNTH_VOICES 4
#endif
#if SYNTH_VOICES != 4 && SYNTH_VOICES != 8 && SYNTH_VOICES != 16 && SYNTH_VOICES != 24
#error "SYNTH_VOICES must be 4, 8, 16 or 24"
#endif
#define SYNTH_LAYERS (SYNTH_VOICES / 4)
/* Layering rule: synth voice v reads score lane base=v%4. Voices above the
 * original four duplicate that lane at fixed semitone offsets (0, +12, -12,
 * +7, -5, +19). Percussion lane 3 stays unpitched noise. */
static const int layer_semitones[6] = {0, 12, -12, 7, -5, 19};

#if NC_RSP_ENABLE
static int8_t rsp_x[NC_RSP_K], rsp_w[NC_RSP_WEIGHTS];
static int16_t rsp_xp[NC_RSP_K] __attribute__((aligned(16)));
static int16_t rsp_wp[NC_RSP_WEIGHTS] __attribute__((aligned(16)));
static uint16_t rsp_output[NC_RSP_N*2] __attribute__((aligned(16)));
static int32_t rsp_expected[NC_RSP_N];
static uint32_t rsp_mismatches, rsp_runs, rsp_max_ticks;
static void prepare_rsp_contract(void)
{
    for (unsigned k=0; k<NC_RSP_K; ++k)
        rsp_x[k] = (int8_t)((k*37u+11u)%255u - 127);
    for (unsigned k=0; k<NC_RSP_WEIGHTS; ++k)
        rsp_w[k] = (int8_t)((k*13u+19u)%255u - 127);
    nc_rsp_i8_pack(rsp_x,rsp_w,rsp_xp,rsp_wp);
    nc_rsp_i8_reference(rsp_x,rsp_w,rsp_expected);
    nc_rsp_i8_init();
}
static void run_rsp_contract(void)
{
    const uint32_t t0=TICKS_READ();
    if (!nc_rsp_i8_run(rsp_xp,rsp_wp,rsp_output)) {
        rsp_mismatches++;
        return;
    }
    uint32_t ticks=(uint32_t)(TICKS_READ()-t0);
    if (ticks>rsp_max_ticks) rsp_max_ticks=ticks;
    rsp_runs++;
    int32_t actual[NC_RSP_N];
    nc_rsp_i8_unpack(rsp_output,actual);
    for(unsigned i=0;i<NC_RSP_N;i++)
        if(actual[i]!=rsp_expected[i]) rsp_mismatches++;
}
#endif

static int16_t wave_table[SYNTH_VOICES][WAVE_PERIOD];
static waveform_t synth_wave[SYNTH_VOICES];
static uint8_t last_note[SYNTH_VOICES];
static float midi_frequency[128];

/* Source samples generated on CPU into libdragon's uncached samplebuffer,
 * mixed and resampled on the RSP by the libdragon mixer overlay.
 */
static void wave_read(void *ctx, samplebuffer_t *sbuf, int wpos, int wlen, bool seeking)
{
    (void)seeking;
    const unsigned v = (unsigned)(uintptr_t)ctx;
    int16_t *dest = samplebuffer_append(sbuf, wlen);
    for (int i = 0; i < wlen; ++i)
        dest[i] = wave_table[v][((unsigned)wpos + (unsigned)i) & (WAVE_PERIOD - 1)];
}

static void init_synth(void)
{
    unsigned lfsr = 0xACE1u;
    const float layer_gain = 0.18f / (float)SYNTH_LAYERS;
    for (unsigned v = 0; v < SYNTH_VOICES; ++v) {
        const unsigned base = v % 4u;
        for (unsigned i = 0; i < WAVE_PERIOD; ++i) {
            int sample = 0;
            switch (base) {
                case 0: sample = i < 8 ? 10000 : -10000; break;
                case 1: sample = i < 16 ? 9000 : -9000; break;
                case 2: sample = (int)i < 16 ? -9000 + (int)i * 1125 : 9000 - ((int)i-16)*1125; break;
                default:
                    lfsr = (lfsr >> 1) | (((lfsr ^ (lfsr >> 1)) & 1) << 15);
                    sample = (lfsr & 1) ? 7000 : -7000;
            }
            wave_table[v][i] = (int16_t)sample;
        }
        synth_wave[v] = (waveform_t){
            .name = "tensor64 synth wave",
            .bits = 16, .channels = 1,
            .frequency = 8000.0f, .len = WAVE_PERIOD,
            .loop_len = WAVE_PERIOD,
            .read = wave_read, .ctx = (void *)(uintptr_t)v
        };
        /* Keep summed 4..24-channel gain comparable to the original 4-voice mix. */
        mixer_ch_set_vol(v,
            v == 2 ? 0.14f / (float)SYNTH_LAYERS : layer_gain,
            v == 0 ? 0.13f / (float)SYNTH_LAYERS : layer_gain);
        /* Allow sample rate > DAC rate when transposing high notes. */
        mixer_ch_set_limits(v, 16, 64000.0f, 0);
    }
    for (int n = 1; n < 128; ++n)
        midi_frequency[n] = 440.0f * powf(2.0f, ((float)n - 69.0f) / 12.0f);
}

static void apply_row(const uint8_t *row)
{
    for (unsigned v = 0; v < SYNTH_VOICES; ++v) {
        const unsigned base = v % 4u;
        const unsigned layer = v / 4u;
        int pitch = row[base];
        if (pitch != 0 && base != 3u && layer != 0u) {
            pitch += layer_semitones[layer];
            if (pitch < 1) pitch = 1;
            if (pitch > 127) pitch = 127;
        }
        if ((uint8_t)pitch == last_note[v]) continue;
        if (pitch == 0) {
            mixer_ch_stop(v);
        } else {
            if (!last_note[v])
                mixer_ch_play(v, &synth_wave[v]);
            /* Noise codes represent percussion, not equal-tempered pitch. */
            float frequency = base == 3u ? 8000.0f : midi_frequency[pitch] * WAVE_PERIOD;
            if (frequency > 63000.0f) frequency = 63000.0f;
            mixer_ch_set_freq(v, frequency);
        }
        last_note[v] = (uint8_t)pitch;
    }
}

int main(void)
{
    t64_crash_recovery_install(); /* Must be first executable statement. */
    debug_init_usblog();
    sc64aux_init(NULL);
    t64s_view_t score;
    if (!t64s_open(&score, t64s_demo, T64S_DEMO_SIZE)) {
        debugf("T64COMPOSER,ERROR,BAD_SCORE\n");
        for (;;) { sc64aux_poll(); wait_ms(10); }
    } nc_audition_evidence(&score);

    t64_gru_shape_t shape = {0};
#if T64_SHAPE_STEPS_PER_SECOND > 0
    int8_t *shape_weights = malloc(T64_GRU_PARAM_COUNT);
    if (!shape_weights || !t64_gru_shape_init(
            &shape, shape_weights, T64_GRU_PARAM_COUNT, 1996)) {
        debugf("T64COMPOSER,ERROR,SHAPE_ALLOC\n");
        for (;;) { sc64aux_poll(); wait_ms(10); }
    }
#endif
    audio_init(32000, 4);
    mixer_init(SYNTH_VOICES);
#if NC_RSP_ENABLE
    prepare_rsp_contract();
    run_rsp_contract();
    debugf("T64COMPOSER,RSP_PREFLIGHT,runs=%lu,mismatches=%lu,ticks=%lu\n",
           (unsigned long)rsp_runs,(unsigned long)rsp_mismatches,
           (unsigned long)rsp_max_ticks);
    if (rsp_mismatches) {
        debugf("T64COMPOSER,ERROR,RSP_MISMATCH\n");
        for(;;) {sc64aux_poll();wait_ms(10);}
    }
#endif
    init_synth();
    mixer_set_vol(0.5f);

    const uint32_t sample_rate = audio_get_frequency();
    const int samples_per_buffer = audio_get_buffer_length();
    const uint64_t song_samples = (uint64_t)score.nsteps * sample_rate / T64S_RATE;
    if (!sample_rate || samples_per_buffer <= 0 || !song_samples) {
        debugf("T64COMPOSER,ERROR,AUDIO_INIT\n");
        for (;;) { sc64aux_poll(); wait_ms(10); }
    }
    uint64_t submitted = 0;
    uint32_t buffers = 0, missed_deadlines = 0, max_poll_ticks = 0;
    uint32_t last_step = UINT32_MAX;
    uint32_t max_shape_ticks = 0, skipped_due = 0;
#if T64_SHAPE_STEPS_PER_SECOND > 0
    uint32_t scheduled_shapes = 0;
#endif
    const uint32_t ticks_per_buffer = (uint32_t)
        (((uint64_t)TICKS_PER_SECOND * samples_per_buffer) / sample_rate);

    debugf("T64COMPOSER,READY,rate=%lu,buffer_frames=%d,steps=%lu,voices=%u\n",
           (unsigned long)sample_rate, samples_per_buffer, (unsigned long)score.nsteps,
           SYNTH_VOICES);
    for (;;) {
        sc64aux_poll();
        if (!audio_can_write()) {
            wait_ms(1);
            continue;
        }
        const uint32_t start = TICKS_READ();
        uint32_t step = t64s_step_at(&score, submitted % song_samples, sample_rate);
        if (step != last_step) {
            const uint8_t *row = t64s_row(&score, step);
            apply_row(row);
            last_step = step;
        }
        int16_t *buffer = audio_write_begin();
        mixer_poll(buffer, samples_per_buffer);
        audio_write_end();
        submitted += (uint32_t)samples_per_buffer;
        buffers++;
#if NC_RSP_ENABLE
        /* 8x64 RSP GEMV correctness/service microprobe. Not full GRU shape.
         * PCM buffer goes to AI before optional RSP work, but this does not
         * independently prove that the following buffer won't underrun. */
        if ((buffers & 31u)==0u) run_rsp_contract();
#endif
#if T64_SHAPE_STEPS_PER_SECOND > 0
        /* Always submit the next audio buffer BEFORE optional model work. */
        const uint64_t expected_shapes =
            submitted * T64_SHAPE_STEPS_PER_SECOND / sample_rate;
        if (expected_shapes > scheduled_shapes) {
            if (expected_shapes - scheduled_shapes > 1u)
                skipped_due += (uint32_t)(expected_shapes-scheduled_shapes-1u);
            const uint32_t shape_start = TICKS_READ();
            const uint8_t *input = t64s_row(&score, step);
            t64_gru_shape_step(&shape, input);
            const uint32_t shape_ticks = (uint32_t)(TICKS_READ()-shape_start);
            if (shape_ticks > max_shape_ticks) max_shape_ticks = shape_ticks;
            scheduled_shapes = (uint32_t)expected_shapes;
        }
#endif
        const uint32_t poll_ticks = (uint32_t)(TICKS_READ() - start);
        if (poll_ticks > max_poll_ticks) max_poll_ticks = poll_ticks;
        if (poll_ticks >= ticks_per_buffer) missed_deadlines++;
        /* These are CPU service deadlines, NOT measured AI underruns. */
#if NC_RSP_ENABLE
        if (buffers % 256u == 0u)
            debugf("T64COMPOSER,RSP,runs=%lu,mismatches=%lu,max_ticks=%lu\n",
                   (unsigned long)rsp_runs,(unsigned long)rsp_mismatches,
                   (unsigned long)rsp_max_ticks);
#endif
        if (buffers % 256u == 0u)
            debugf("T64COMPOSER,SERVICE,buffers=%lu,max_ticks=%lu,late_service=%lu,"
                   "shape_steps=%lu,shape_max_ticks=%lu,skipped_due=%lu,checksum=%08lx\n",
                   (unsigned long)buffers, (unsigned long)max_poll_ticks,
                   (unsigned long)missed_deadlines,
                   (unsigned long)shape.steps, (unsigned long)max_shape_ticks,
                   (unsigned long)skipped_due, (unsigned long)shape.checksum);
    }
}
