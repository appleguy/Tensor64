package factory

import "testing"

func TestMetadataQuestion(t *testing.T) {
	tests := []struct {
		q, a string
		want bool
	}{
		{"What is the page heading?", "Hardware", true}, {"Which commenter posted this?", "Jane", true}, {"When was the forum post made?", "In 2011", true}, {"What page number does the citation give?", "46", true}, {"What SKU is listed on the page?", "ABC", true}, {"Which URL should I visit?", "https://example.com", true}, {"Who is the author of the page?", "Jane", true}, {"What is the navigation link text?", "More", true}, {"Where can I find it?", "https://example.com", true},
		{"Which title did Rare release for the Nintendo 64 in 1997?", "GoldenEye 007", false}, {"What title did Napoleon take in 1804?", "Emperor", false}, {"What was the North American street date of Super Mario 64?", "September 1996", false}, {"What is the model number of the original Nintendo 64 console?", "NUS-001", false}, {"Who is credited as the composer of the game's soundtrack?", "Koji Kondo", false}, {"What is the title character's name in the game?", "Mario", false}, {"When did the Nintendo 64 launch?", "1996", false}, {"Who wrote the novel Frankenstein?", "Mary Shelley", false}, {"What is the catalogue number of the console?", "NUS-001", false}, {"What does Ultra call herself?", "The Nintendo 64", false}, {"Which pronouns does Ultra use?", "She and her", false}, {"Does Ultra live inside the cartridge?", "No", false}, {"Why did the wolf visit the grandmother?", "To trick her", false}, {"What did Alice find in the rabbit hole?", "A small door", false}, {"Where did the prince find the slipper?", "At the ball", false}, {"What happened on the day of the battle?", "The army crossed the river", false}, {"How many pages did the book contain?", "300", false}, {"Who was the first author to win the award?", "Jane", false}, {"What was the subject?", "The title and citation", false},
	}
	for _, tt := range tests {
		if got := MetadataQuestion(tt.q, tt.a); got != tt.want {
			t.Errorf("%q: got %v want %v", tt.q, got, tt.want)
		}
	}
}
