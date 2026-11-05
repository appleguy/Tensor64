package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/cmplx"
	"sort"
)

const hop = 0.01
const featureN = 61

type Feature [featureN]float64
type Features []Feature
type Anomaly struct {
	Kind     string  `json:"kind"`
	Start    float64 `json:"start_seconds"`
	Duration float64 `json:"duration_seconds"`
}
type Stats struct {
	Count  int     `json:"count"`
	Median float64 `json:"median"`
	P95    float64 `json:"p95"`
	Max    float64 `json:"max"`
}

func stats(v []float64) Stats {
	if len(v) == 0 {
		return Stats{}
	}
	v = append([]float64{}, v...)
	sort.Float64s(v)
	return Stats{len(v), v[len(v)/2], v[int(float64(len(v)-1)*.95)], v[len(v)-1]}
}
func fft(a []complex128) {
	n := len(a)
	j := 0
	for i := 1; i < n; i++ {
		bit := n >> 1
		for j&bit != 0 {
			j ^= bit
			bit >>= 1
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	for l := 2; l <= n; l *= 2 {
		w := cmplx.Rect(1, -2*math.Pi/float64(l))
		for i := 0; i < n; i += l {
			z := complex(1., 0)
			for k := 0; k < l/2; k++ {
				u, v := a[i+k], a[i+k+l/2]*z
				a[i+k] = u + v
				a[i+k+l/2] = u - v
				z *= w
			}
		}
	}
}
func features(a Audio) Features {
	// Box-average before 8-kHz decimation. Tone comparison uses only <2.2 kHz;
	// spectral-envelope reporting below uses the full-rate stream separately.
	ns := int(float64(len(a.Samples)) * 8000 / float64(a.Rate))
	x := make([]float64, ns)
	for i := range x {
		p, q := i*a.Rate/8000, (i+1)*a.Rate/8000
		q = max(q, p+1)
		for j := p; j < q && j < len(a.Samples); j++ {
			x[i] += (float64(a.Samples[j][0]) + float64(a.Samples[j][1])) / 2
		}
		x[i] /= float64(q - p)
	}
	out := make(Features, max(0, (len(x)-512)/80+1))
	buf := make([]complex128, 512)
	for k := range out {
		for j := range buf {
			buf[j] = complex(x[k*80+j]*(.5-.5*math.Cos(2*math.Pi*float64(j)/511)), 0)
		}
		fft(buf)
		mean := 0.
		for n := range out[k] {
			f := 440 * math.Pow(2, float64(n+24-69)/12)
			bin := int(math.Round(f * 512 / 8000))
			p := 0.
			for d := -1; d <= 1; d++ {
				v := cmplx.Abs(buf[bin+d])
				p += v * v
			}
			out[k][n] = math.Log(1e-8 + p)
			mean += out[k][n]
		}
		mean /= featureN
		norm := 0.
		for n := range out[k] {
			out[k][n] -= mean
			norm += out[k][n] * out[k][n]
		}
		norm = math.Sqrt(norm)
		if norm > 0 {
			for n := range out[k] {
				out[k][n] /= norm
			}
		}
	}
	return out
}
func cosine(a, b Feature) float64 {
	v := 0.
	for i := range a {
		v += a[i] * b[i]
	}
	return v
}
func match(c, r Features, begin, span, expected, radius int) (int, float64) {
	best, bestS := expected, -2.
	for lag := max(-begin, expected-radius); lag <= expected+radius; lag++ {
		s, n := 0., 0
		for j := 0; j < span; j += 4 {
			if begin+j+lag >= len(c) {
				break
			}
			s += cosine(c[begin+j+lag], r[(begin+j)%len(r)])
			n++
		}
		if n > 0 && s/float64(n) > bestS {
			best, bestS = lag, s/float64(n)
		}
	}
	return best, bestS
}
func discontinuities(a Audio, start, end float64) []Anomaly {
	// Independent sample-domain evidence: both-channel silence / held output,
	// plus exact contiguous repeated blocks. Never reads service/DMA counters.
	out := []Anomaly{}
	p := max(0, int(start*float64(a.Rate)))
	q := min(len(a.Samples), int(end*float64(a.Rate)))
	runZero, runHold := 0, 0
	limit := max(1, a.Rate/500)         // 2 ms silence
	holdLimit := max(1, a.Rate*16/1000) // 16 ms: the fixture's bass square has legitimate 11.5-ms plateaus
	for i := p; i < q; i++ {
		s := a.Samples[i]
		if math.Abs(float64(s[0])) < 1./32768 && math.Abs(float64(s[1])) < 1./32768 {
			runZero++
		} else {
			if runZero >= limit {
				out = append(out, Anomaly{"silence", float64(i-runZero) / float64(a.Rate), float64(runZero) / float64(a.Rate)})
			}
			runZero = 0
		}
		if i > p && s == a.Samples[i-1] {
			runHold++
		} else {
			if runHold >= holdLimit && a.Samples[i-1] != [2]float32{} {
				out = append(out, Anomaly{"held_samples", float64(i-runHold) / float64(a.Rate), float64(runHold) / float64(a.Rate)})
			}
			runHold = 0
		}
	}
	if runZero >= limit {
		out = append(out, Anomaly{"silence", float64(q-runZero) / float64(a.Rate), float64(runZero) / float64(a.Rate)})
	}
	if runHold >= holdLimit && q > p && a.Samples[q-1] != [2]float32{} {
		out = append(out, Anomaly{"held_samples", float64(q-runHold) / float64(a.Rate), float64(runHold) / float64(a.Rate)})
	}
	out = append(out, squareCadence(a, p, q)...)
	// Rolling 2-ms keys at every sample phase, then confirm >=8 ms equal.
	// Natural waveform periodicity can also repeat: these are suspects, not a
	// diagnosis. Nonzero suspects fail until independently explained.
	n := max(8, a.Rate/125)
	keyN := max(4, a.Rate/500)
	lookback := a.Rate / 5
	const base = uint64(1000000007)
	token := func(i int) uint64 {
		s := a.Samples[i]
		return uint64(math.Float32bits(s[0]))<<32 | uint64(math.Float32bits(s[1]))
	}
	h, power := uint64(0), uint64(1)
	for j := 0; j < keyN && p+j < q; j++ {
		h = h*base + token(p+j)
		if j < keyN-1 {
			power *= base
		}
	}
	seen := map[uint64]int{}
	keys := make([]uint64, lookback+1)
	lastRepeat := -1.
	for i := p; i+n <= q; i++ {
		if i > p {
			h = (h-token(i-1)*power)*base + token(i+keyN-1)
		}
		if i-p > lookback {
			old := i - lookback - 1
			key := keys[old%len(keys)]
			if seen[key] == old {
				delete(seen, key)
			}
		}
		keys[i%len(keys)] = h
		// A repeat containing varied samples has an interior transition. Index
		// those starts only, so constant plateaus cannot overwrite its candidate.
		if i > p && a.Samples[i] == a.Samples[i-1] {
			continue
		}
		if prev, ok := seen[h]; ok && i-prev >= n && i-prev <= lookback {
			same := true
			diverse := map[[2]float32]bool{}
			for j := 0; j < n; j++ {
				if len(diverse) < 8 {
					diverse[a.Samples[i+j]] = true
				}
				if a.Samples[i+j] != a.Samples[prev+j] {
					same = false
					break
				}
			}
			// Short pieces of mixed square tones can match with only 2-7
			// levels. Such low-diversity coincidences cannot establish a copied
			// block; their isolated stretched cycles are screened separately.
			if same && len(diverse) >= 8 {
				if float64(i)/float64(a.Rate)-lastRepeat > .02 {
					out = append(out, Anomaly{"exact_repeat_suspect", float64(i) / float64(a.Rate), float64(n) / float64(a.Rate)})
					lastRepeat = float64(i) / float64(a.Rate)
				}
			}
		}
		seen[h] = i
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Start < out[j].Start })
	return out
}

// A copied square-only segment can contain just two values and evade the varied
// repeat test. Flag an isolated extended half-cycle bracketed by the same
// alternating square levels and three matching half-cycle lengths. This is a
// sample-domain cadence suspect, not proof of its cause. Frequency changes,
// ordinary +/-1 sample quantization and valid long bass plateaus remain valid.
func squareCadence(a Audio, p, q int) []Anomaly {
	type run struct {
		start, end int
		value      [2]float32
	}
	var recent [5]run
	count := 0
	var out []Anomaly
	for i := p; i < q; {
		j := i + 1
		for j < q && a.Samples[j] == a.Samples[i] {
			j++
		}
		copy(recent[:4], recent[1:])
		recent[4] = run{i, j, a.Samples[i]}
		count++
		if count >= 5 {
			r := recent
			length := r[1].end - r[1].start
			long := r[3].end - r[3].start
			if length >= a.Rate/1000 && r[0].value == r[2].value && r[2].value == r[4].value && r[1].value == r[3].value && r[0].value != r[1].value &&
				absInt((r[2].end-r[2].start)-length) <= 1 && absInt((r[4].end-r[4].start)-length) <= 1 && long > length+max(2, length/10) {
				out = append(out, Anomaly{"square_cadence_suspect", float64(r[3].start) / float64(a.Rate), float64(long) / float64(a.Rate)})
			}
		}
		i = j
	}
	return out
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}
func envelope(a Audio, start, end float64) ([]float64, []float64, float64) {
	bands := []float64{0, 100, 300, 1000, 3000, 6000, 16000}
	pow := make([]float64, 6)
	rms := []float64{0, 0}
	clip := 0.
	count := 0
	p, q := int(start*float64(a.Rate)), min(len(a.Samples), int(end*float64(a.Rate)))
	buf := make([]complex128, 2048)
	for i := max(0, p); i+2048 < q; i += a.Rate / 4 {
		for c := 0; c < 2; c++ {
			for j := range buf {
				v := float64(a.Samples[i+j][c])
				rms[c] += v * v
				if math.Abs(v) >= .999 {
					clip++
				}
				buf[j] = complex(v*(.5-.5*math.Cos(2*math.Pi*float64(j)/2047)), 0)
			}
			fft(buf)
			for j := 1; j < len(buf)/2; j++ {
				f := float64(j*a.Rate) / 2048
				v := cmplx.Abs(buf[j])
				for b := range pow {
					if f >= bands[b] && f < bands[b+1] {
						pow[b] += v * v
						break
					}
				}
			}
		}
		count += 2048
	}
	total := 0.
	for _, v := range pow {
		total += v
	}
	for i := range pow {
		pow[i] = 10 * math.Log10(math.Max(1e-20, pow[i]/math.Max(1e-20, total)))
	}
	for i := range rms {
		rms[i] = 20 * math.Log10(math.Sqrt(rms[i]/float64(max(1, count)))+1e-20)
	}
	return pow, rms, clip / float64(max(1, count)*2)
}
func scoreRows(b []byte) ([][4]byte, error) {
	if len(b) < 9 || string(b[:5]) != "T64S\x01" {
		return nil, fmt.Errorf("invalid score")
	}
	n := int(binary.LittleEndian.Uint32(b[5:]))
	if n < 1 || len(b) != 9+n*4 {
		return nil, fmt.Errorf("invalid score length")
	}
	r := make([][4]byte, n)
	for i := range r {
		copy(r[i][:], b[9+i*4:])
		for _, v := range r[i] {
			if v > 127 {
				return nil, fmt.Errorf("invalid note")
			}
		}
	}
	return r, nil
}

type VoiceTiming struct {
	Voice           string `json:"voice"`
	Events          int    `json:"events"`
	Observed        int    `json:"observed"`
	AbsoluteErrorMS Stats  `json:"absolute_error_ms"`
	Note            string `json:"note"`
}

func voiceTiming(c Features, rows [][4]byte, offset int, seconds float64) []VoiceTiming {
	var result []VoiceTiming
	for v, name := range []string{"P1", "P2", "TR", "NO"} {
		var errs []float64
		events := 0
		for k := 1; k < int(seconds*24); k++ {
			a, b := rows[(k-1)%len(rows)][v], rows[k%len(rows)][v]
			if a == b {
				continue
			}
			events++
			expected := int(math.Round(float64(k)/24/hop)) + offset - 3 // window centre
			best, bestFlux := expected, -1.
			for t := expected - 3; t <= expected+5; t++ {
				if t < 2 || t+2 >= len(c) {
					continue
				}
				flux := 0.
				for n := range c[t] {
					hz := 440 * math.Pow(2, float64(n+24-69)/12)
					use := v == 3 && hz > 1000
					for _, note := range []byte{a, b} {
						if note == 0 {
							continue
						}
						f := 440 * math.Pow(2, float64(int(note)-69)/12)
						if math.Abs(math.Log2(hz/f)) < .16 {
							use = true
						}
					}
					if use {
						d := c[t+2][n] - c[t-2][n]
						flux += d * d
					}
				}
				if flux > bestFlux {
					best, bestFlux = t, flux
				}
			}
			if bestFlux > .0001 {
				errs = append(errs, math.Abs(float64(best-expected))*hop*1000)
			}
		}
		result = append(result, VoiceTiming{name, events, len(errs), stats(errs), "score-conditioned spectral-flux proxy; simultaneous voices are not isolated stems"})
	}
	return result
}

type Result struct {
	Passed           bool          `json:"passed"`
	Failures         []string      `json:"failures"`
	Evidence         string        `json:"evidence_class"`
	Rate             int           `json:"capture_rate"`
	Seconds          float64       `json:"capture_seconds"`
	MusicStart       float64       `json:"music_start_seconds"`
	Anomalies        []Anomaly     `json:"sample_discontinuities"`
	Sequence         Stats         `json:"host_spectral_cosine"`
	Timing           []VoiceTiming `json:"per_voice_timing"`
	LoopTimingMS     Stats         `json:"loop_timing_error_ms"`
	TimingResidualMS Stats         `json:"anchor_timing_residual_ms"`
	ClockDriftPPM    float64       `json:"clock_drift_ppm"`
	MinSimilarity    float64       `json:"minimum_one_second_spectral_cosine"`
	BandDB           []float64     `json:"capture_band_fraction_db"`
	HostBandDB       []float64     `json:"host_band_fraction_db"`
	BandDelta        []float64     `json:"band_delta_db"`
	RMS              []float64     `json:"channel_rms_dbfs"`
	Clip             float64       `json:"clipped_fraction"`
	Noise            string        `json:"noise_floor"`
	IdleRMS          []float64     `json:"idle_rms_dbfs,omitempty"`
	SignalToIdle     []float64     `json:"music_to_idle_db,omitempty"`
	Limits           []string      `json:"limits"`
}

func analyzeIdle(r *Result, a Audio, required bool) {
	if len(r.RMS) < 2 {
		r.Passed = false
		return
	}
	if len(a.Samples) == 0 {
		if required {
			r.Failures = append(r.Failures, "physical capture requires connected idle recording")
			r.Passed = false
		}
		return
	}
	if len(a.Samples) < a.Rate*5 {
		r.Failures = append(r.Failures, "idle recording shorter than five seconds")
	}
	sum := [2]float64{}
	for _, s := range a.Samples {
		for c := 0; c < 2; c++ {
			sum[c] += float64(s[c]) * float64(s[c])
		}
	}
	for c := 0; c < 2; c++ {
		db := 20 * math.Log10(math.Sqrt(sum[c]/float64(len(a.Samples)))+1e-20)
		r.IdleRMS = append(r.IdleRMS, db)
		snr := r.RMS[c] - db
		r.SignalToIdle = append(r.SignalToIdle, snr)
		if db > -55 || snr < 35 {
			r.Failures = append(r.Failures, fmt.Sprintf("channel %d idle >-55 dBFS or music/idle <35 dB", c))
		}
	}
	r.Noise = "measured on supplied connected idle recording; includes DC, hum and interface noise"
	r.Passed = len(r.Failures) == 0
}

func analyze(a, ref Audio, rows [][4]byte, duration, musicStart float64) Result {
	r := Result{Evidence: "SAMPLE_ANALYSIS", Rate: a.Rate, Seconds: float64(len(a.Samples)) / float64(a.Rate), Failures: []string{}, Anomalies: []Anomaly{}, Limits: []string{"not physical acceptance; no attribution from service counters", "exact-repeat detector is digital-only; analog repeats require spectral timing / listening review", "2-ms silence, 16-ms hold; 8-ms exact repeats require >=8 distinct stereo values and a source 8-200 ms earlier; shorter or masked defects may escape", "square cadence flags an isolated >10% extended half-cycle bracketed by three matching >=1-ms half-cycles; other low-diversity repeats can escape", "no isolated stems: per-voice timings are proxies", "no silent bars in the fixture: analog noise floor requires a separate connected idle recording"}}
	if len(ref.Samples) < ref.Rate || len(a.Samples) < a.Rate || len(rows) < 24 {
		r.Failures = append(r.Failures, "insufficient input")
		return r
	}
	// Append actual loop-start samples before the reference FFT, preserving
	// windows that straddle the wrap without shortening the 32-second clock.
	circular := Audio{Rate: ref.Rate, Samples: append(append([][2]float32{}, ref.Samples...), ref.Samples[:ref.Rate/10]...)}
	cf, rf := features(a), features(circular)
	loopN := int(math.Round(float64(len(rows)) / 24 / hop))
	if len(rf) < loopN {
		r.Failures = append(r.Failures, "reference does not contain one score loop")
		return r
	}
	rf = rf[:loopN]
	offset := int(math.Round(musicStart / hop))
	if musicStart < 0 {
		offset, _ = match(cf, rf, 0, min(loopN, max(100, len(cf)-1000)), 0, 1000)
	}
	r.MusicStart = float64(offset) * hop
	end := math.Min(r.Seconds, r.MusicStart+duration)
	if end-r.MusicStart+1./float64(a.Rate) < duration {
		r.Failures = append(r.Failures, "capture shorter than required music duration")
	}
	r.Anomalies = discontinuities(a, r.MusicStart, end)
	if len(r.Anomalies) > 0 {
		r.Failures = append(r.Failures, "independent sample discontinuity suspects")
	}
	var sim, loopErr, anchorT, anchorLag []float64
	previous := offset
	for begin := 0; begin+100 < int((end-r.MusicStart)/hop)-6; begin += 100 {
		lag, s := match(cf, rf, begin, 100, previous, 8)
		previous = lag
		sim = append(sim, s)
		anchorT = append(anchorT, float64(begin)*hop)
		anchorLag = append(anchorLag, float64(lag-offset)*hop)
		if begin%loopN == 0 {
			loopErr = append(loopErr, float64(lag-offset)*hop*1000)
		}
	}
	r.Sequence = stats(sim)
	r.LoopTimingMS = stats(loopErr)
	if len(sim) > 0 {
		r.MinSimilarity = sim[0]
		for _, s := range sim {
			r.MinSimilarity = math.Min(r.MinSimilarity, s)
		}
	}
	if len(anchorT) > 2 {
		mt, ml := 0., 0.
		for i := range anchorT {
			mt += anchorT[i]
			ml += anchorLag[i]
		}
		mt /= float64(len(anchorT))
		ml /= float64(len(anchorLag))
		num, den := 0., 0.
		for i := range anchorT {
			num += (anchorT[i] - mt) * (anchorLag[i] - ml)
			den += (anchorT[i] - mt) * (anchorT[i] - mt)
		}
		slope := num / den
		r.ClockDriftPPM = slope * 1e6
		var residual []float64
		for i := range anchorT {
			residual = append(residual, math.Abs(anchorLag[i]-ml-slope*(anchorT[i]-mt))*1000)
		}
		r.TimingResidualMS = stats(residual)
		if math.Abs(r.ClockDriftPPM) > 1000 || r.TimingResidualMS.P95 > 60 {
			r.Failures = append(r.Failures, "clock drift >1000 ppm or timing residual p95 >60 ms")
		}
	}
	if r.Sequence.Median < .35 {
		r.Failures = append(r.Failures, "host note-sequence spectral similarity below 0.35")
	}
	if r.MinSimilarity < .1 {
		r.Failures = append(r.Failures, "one-second note-sequence spectral similarity below 0.10")
	}
	r.Timing = voiceTiming(cf, rows, offset, end-r.MusicStart)
	r.BandDB, r.RMS, r.Clip = envelope(a, r.MusicStart, end)
	r.HostBandDB, _, _ = envelope(ref, 0, float64(len(ref.Samples))/float64(ref.Rate))
	for i := range r.BandDB {
		r.BandDelta = append(r.BandDelta, r.BandDB[i]-r.HostBandDB[i])
	}
	if r.Clip > .0001 {
		r.Failures = append(r.Failures, "more than 0.01% clipped samples")
	}
	if math.Abs(r.RMS[0]-r.RMS[1]) > 12 {
		r.Failures = append(r.Failures, "channel imbalance exceeds 12 dB")
	}
	r.Noise = "unidentifiable from continuous music; record >=5 s connected idle and analyze separately"
	r.Passed = len(r.Failures) == 0
	return r
}
