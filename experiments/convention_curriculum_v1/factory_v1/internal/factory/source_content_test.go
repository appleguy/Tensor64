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

func TestHighPrecisionSource(t *testing.T) {
	tests := []struct {
		pool, text string
		score      ContentScores
		want       bool
	}{
		{"retro", "A history of video games and the Nintendo 64 console.", ContentScores{Retro: 3}, true},
		{"retro", "Stock market news about video games", ContentScores{Retro: 4}, false},
		{"retro", "Video games", ContentScores{Retro: 2}, false},
		{"story", "Once upon a time a girl walked home. She said hello.", ContentScores{Narrative: 5}, true},
		{"story", "The newspaper published a fairy tale. The girl said hello.", ContentScores{Narrative: 5}, false},
		{"story", "Once upon a time, a tale of songs and music.", ContentScores{Narrative: 6}, false},
		{"story", "A biography of a king. He said and she walked.", ContentScores{Narrative: 6}, false},
		{"other", "Once upon a time she said hello.", ContentScores{Retro: 9, Narrative: 9}, false},
	}
	for _, tt := range tests {
		if got := HighPrecisionSource(tt.pool, tt.text, tt.score); got != tt.want {
			t.Errorf("%s %q: got %v want %v", tt.pool, tt.text, got, tt.want)
		}
	}
}
