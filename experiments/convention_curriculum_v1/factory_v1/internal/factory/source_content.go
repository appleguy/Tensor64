package factory

import (
	"regexp"
	"strings"
)

// ContentScores are heuristic retrieval scores, not rights or quality approval.
// A topic label is deliberately not an input. A caller should inspect samples
// and enforce the P2 admission and child-safety gates independently.
type ContentScores struct {
	Retro     int
	Narrative int
}

type contentSignal struct {
	pattern *regexp.Regexp
	weight  int
}

func signals(patterns ...string) []contentSignal {
	out := make([]contentSignal, 0, len(patterns))
	for _, p := range patterns {
		out = append(out, contentSignal{regexp.MustCompile(`(?i)\b(?:` + p + `)\b`), 1})
	}
	return out
}

var retroSignals = signals(
	`video games?`, `game (?:console|consoles|developer|developers|development|industry|cartridge|cartridges)`,
	`nintendo (?:64|entertainment system|gamecube|switch)`, `super nintendo`, `\bn64\b`,
	`sega (?:genesis|saturn|dreamcast|mega drive)`, `sony playstation`, `playstation [1-5]`,
	`game boy(?: color| advance)?`, `atari (?:2600|7800|jaguar)`, `commodore 64`, `zx spectrum`,
	`arcade (?:game|games|machine|machines)`, `super mario`, `legend of zelda`,
	`video game (?:publisher|publishers|studio|studios|history|release)`,
)
var narrativeSignals = signals(
	`once upon a time`, `said (?:the|a|an|his|her|their)`, `(?:he|she|they) said`,
	`(?:he|she|they) (?:walked|ran|looked|asked|thought|whispered|replied|smiled|opened)`,
	`(?:the|a) (?:prince|princess|king|queen|wizard|witch|dragon|giant|wolf|girl|boy)`,
	`(?:his|her|their) (?:mother|father|friend|sister|brother|home|house)`,
	`(?:one|next|that) (?:day|night|morning|evening)`, `(?:story|tale|fairy tale)`,
	`(?:chapter|part) (?:one|two|three|[1-9])`, `\b(?:replied|whispered|exclaimed)\b`,
)

// ScoreSourceContent counts distinct signals (repetition cannot inflate a score).
// Narrative retrieval requires multiple signals and is not proof of fiction;
// biographies, reviews and summaries may still match.
func ScoreSourceContent(text string) ContentScores {
	text = strings.ToValidUTF8(text, " ")
	score := func(s []contentSignal) int {
		n := 0
		for _, x := range s {
			if x.pattern.MatchString(text) {
				n += x.weight
			}
		}
		return n
	}
	return ContentScores{Retro: score(retroSignals), Narrative: score(narrativeSignals)}
}

// HighPrecisionSource is a conservative retrieval filter, not a licence,
// truthfulness, fiction, or training-admission determination. Callers must
// retain the source binding and perform the independent admission checks.
func HighPrecisionSource(pool, text string, score ContentScores) bool {
	headline := []rune(text)
	if len(headline) > 400 {
		headline = headline[:400]
	}
	if sourceBoilerplate.MatchString(string(headline)) {
		return false
	}
	switch pool {
	case "retro":
		return score.Retro >= 3
	case "story":
		lead := []rune(text)
		if len(lead) > 1000 {
			lead = lead[:1000]
		}
		return score.Narrative >= 5 && fictionLead.MatchString(string(lead)) && narrativeAction.MatchString(text)
	default:
		return false
	}
}

var sourceBoilerplate = regexp.MustCompile(`(?i)\b(?:book review|literary analysis|newspaper|news report|stock market|press release|scientific study|medical journal|recipe|ingredients|customer reviews|news today)\b`)
var fictionLead = regexp.MustCompile(`(?i)\b(?:once upon a time|fairy tale|fairytale|fable|folktale|folk tale|bedtime story|children.s story)\b`)
var narrativeAction = regexp.MustCompile(`(?i)\b(?:said|asked|replied|walked|ran|thought|looked|went|lived|called|told|came|saw)\b`)
