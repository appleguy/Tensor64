package factory

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
)

type burstPacerConfig struct {
	Pacer struct {
		Enabled     bool     `json:"enabled"`
		ShedOrder   []string `json:"shedOrder"`
		MaxMeterAge string   `json:"maxMeterAge"`
	} `json:"pacer"`
	Seats []struct {
		Lane     string `json:"lane"`
		MinSlots int    `json:"minSlots"`
	} `json:"seats"`
	HardStop string `json:"hardStop"`
}

type burstPacerState struct {
	Unloaded   bool `json:"unloaded"`
	PaceActive int  `json:"paceActive"`
}

type burstTick struct {
	Kind     string `json:"kind"`
	GateOpen *bool  `json:"gateOpen"`
	Reason   string `json:"reason"`
	TS       string `json:"ts"`
}

// MayStartBurstLane reads burstq's live local state and refuses a new packet
// when its gate is closed, the pacer is stale, or the shed order has removed
// the lane's final slot. It performs no API calls and writes no scheduler data.
func MayStartBurstLane(configPath, statePath, logPath, lane string, now time.Time) (bool, string, error) {
	if configPath == "" || statePath == "" || logPath == "" || lane == "" {
		return false, "", errors.New("burst pacer config, state, log, and lane are required")
	}
	var config burstPacerConfig
	if err := readJSON(configPath, &config); err != nil {
		return false, "", fmt.Errorf("read burstq config: %w", err)
	}
	var state burstPacerState
	if err := readJSON(statePath, &state); err != nil {
		return false, "", fmt.Errorf("read burstq state: %w", err)
	}
	if state.Unloaded {
		return false, "burstq is unloaded", nil
	}
	if !config.Pacer.Enabled {
		return true, "", nil
	}
	tick, err := latestBurstTick(logPath)
	if err != nil {
		return false, "", err
	}
	if tick.GateOpen == nil {
		return false, "latest burstq tick has no gateOpen value", nil
	}
	tickAt, err := time.Parse(time.RFC3339, tick.TS)
	if err != nil {
		return false, "", fmt.Errorf("parse burstq tick time: %w", err)
	}
	maxAge := 10 * time.Minute
	if config.Pacer.MaxMeterAge != "" {
		maxAge, err = time.ParseDuration(config.Pacer.MaxMeterAge)
		if err != nil {
			return false, "", fmt.Errorf("parse burstq maxMeterAge: %w", err)
		}
	}
	if age := now.Sub(tickAt); age < 0 || age > maxAge {
		return false, fmt.Sprintf("burstq tick is stale (%s old; limit %s)", age.Round(time.Second), maxAge), nil
	}
	if !*tick.GateOpen {
		reason := tick.Reason
		if reason == "" {
			reason = "gate closed"
		}
		return false, "burstq gate closed: " + reason, nil
	}
	if config.HardStop != "" {
		hardStop, parseErr := time.Parse(time.RFC3339, config.HardStop)
		if parseErr != nil {
			return false, "", fmt.Errorf("parse burstq hardStop: %w", parseErr)
		}
		if !now.Before(hardStop) {
			return false, "burstq hardStop reached", nil
		}
	}

	minTotal := 0
	minByLane := map[string]int{}
	for _, seat := range config.Seats {
		name := strings.ToLower(seat.Lane)
		if name == "" {
			return false, "", errors.New("burstq config contains an empty lane")
		}
		minSlots := seat.MinSlots
		if minSlots < 1 {
			minSlots = 1
		}
		minByLane[name] += minSlots
		minTotal += minSlots
	}
	lane = strings.ToLower(lane)
	if _, ok := minByLane[lane]; !ok {
		return false, "", fmt.Errorf("lane %q is absent from burstq config", lane)
	}
	if state.PaceActive < 0 {
		return false, "", errors.New("burstq paceActive is negative")
	}
	if state.PaceActive < minTotal {
		shed := minTotal - state.PaceActive
		for _, candidate := range config.Pacer.ShedOrder {
			candidate = strings.ToLower(candidate)
			if minByLane[candidate] == 0 {
				continue
			}
			if shed >= minByLane[candidate] {
				shed -= minByLane[candidate]
				if candidate == lane {
					return false, "burstq shed order removed lane " + lane, nil
				}
			} else {
				if candidate == lane {
					return false, "burstq shed order removed lane " + lane, nil
				}
				shed = 0
			}
			if shed == 0 {
				break
			}
		}
	}
	return true, "", nil
}

func latestBurstTick(path string) (burstTick, error) {
	f, err := os.Open(path)
	if err != nil {
		return burstTick{}, fmt.Errorf("open burstq log: %w", err)
	}
	defer f.Close()
	var latest burstTick
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		var row burstTick
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			continue
		}
		if row.Kind == "tick" {
			latest = row
		}
	}
	if err := scanner.Err(); err != nil {
		return burstTick{}, err
	}
	if latest.TS == "" {
		return burstTick{}, errors.New("burstq log has no tick records")
	}
	return latest, nil
}
