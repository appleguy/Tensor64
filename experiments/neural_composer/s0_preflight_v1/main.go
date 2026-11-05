package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
)

func fatal(e error) {
	if e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(2)
	}
}
func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "analyze_capture analyze|inject|chirp [flags]")
		os.Exit(2)
	}
	f := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	in := f.String("capture", "", "stereo PCM WAV")
	ref := f.String("reference", "", "host reference loop WAV")
	score := f.String("score", "", "same T64S score")
	out := f.String("out", "", "JSON or WAV output")
	seconds := f.Float64("seconds", 600, "required music duration")
	start := f.Float64("music-start", 0, "music onset seconds; -1 searches first 10 seconds (ambiguous repeating motifs require review)")
	idle := f.String("idle", "", "optional >=5-second connected idle WAV")
	requireIdle := f.Bool("require-idle", false, "require idle noise measurement for a physical capture")
	at := f.Float64("at", 5, "injection position seconds")
	ms := f.Float64("ms", 20, "injection duration ms")
	kind := f.String("kind", "gap", "gap|repeat|hold|delete")
	f.Parse(os.Args[2:])
	if math.IsNaN(*seconds) || math.IsInf(*seconds, 0) || *seconds <= 0 || *seconds > 600 || math.IsNaN(*start) || math.IsInf(*start, 0) || *start < -1 {
		fatal(fmt.Errorf("invalid duration or music onset"))
	}
	switch os.Args[1] {
	case "analyze":
		a, e := readWAV(*in)
		fatal(e)
		b, e := readWAV(*ref)
		fatal(e)
		s, e := os.ReadFile(*score)
		fatal(e)
		rows, e := scoreRows(s)
		fatal(e)
		r := analyze(a, b, rows, *seconds, *start)
		idleAudio := Audio{}
		if *idle != "" {
			idleAudio, e = readWAV(*idle)
			fatal(e)
		}
		analyzeIdle(&r, idleAudio, *requireIdle)
		data, e := json.MarshalIndent(r, "", "  ")
		fatal(e)
		data = append(data, '\n')
		if *out != "" {
			fatal(os.WriteFile(*out, data, 0644))
		}
		fmt.Print(string(data))
		if !r.Passed {
			os.Exit(1)
		}
	case "inject":
		a, e := readWAV(*in)
		fatal(e)
		p, n := int(*at*float64(a.Rate)), int(*ms*float64(a.Rate)/1000)
		if n < 1 || p < n || p+n > len(a.Samples) {
			fatal(fmt.Errorf("injection outside capture"))
		}
		switch *kind {
		case "gap":
			clear(a.Samples[p : p+n])
		case "repeat":
			copy(a.Samples[p:p+n], a.Samples[p-n:p])
		case "hold":
			for i := p; i < p+n; i++ {
				a.Samples[i] = a.Samples[p-1]
			}
		case "delete":
			a.Samples = append(a.Samples[:p], a.Samples[p+n:]...)
		default:
			fatal(fmt.Errorf("unknown injection"))
		}
		fatal(writeWAV(*out, a))
	case "chirp":
		a := Audio{Rate: 48000, Samples: make([][2]float32, 48000)}
		for i := 0; i < 9600; i++ {
			t := float64(i) / 48000
			env := math.Pow(math.Sin(math.Pi*t/.2), 2)
			v := float32(.25 * env * math.Sin(2*math.Pi*(1000*t+7500*t*t)))
			a.Samples[i] = [2]float32{v, v}
		}
		fatal(writeWAV(*out, a))
	default:
		fatal(fmt.Errorf("unknown operation"))
	}
}
