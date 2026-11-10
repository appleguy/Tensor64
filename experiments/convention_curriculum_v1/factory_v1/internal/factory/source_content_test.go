package factory

import "testing"

func TestScoreSourceContent(t *testing.T) {
	tests := []struct {
		text             string
		retro, narrative int
	}{
		{"Nintendo 64 was a video game console. Nintendo 64 used cartridges.", 3, 0},
		{"A Super Mario video game for the Nintendo 64.", 3, 0},
		{"She walked home. The girl said the story was over. One day she smiled.", 0, 5},
		{"An aircraft game of chess has no electronic console.", 0, 0},
		{"Nintendo 64 Nintendo 64 Nintendo 64", 1, 0},
		{"A motherboard and CPU in a computer.", 0, 0},
	}
	for _, tt := range tests {
		s := ScoreSourceContent(tt.text)
		if s.Retro != tt.retro || s.Narrative != tt.narrative {
			t.Errorf("%q: got %+v want %d,%d", tt.text, s, tt.retro, tt.narrative)
		}
	}
}
