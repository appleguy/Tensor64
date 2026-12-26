/* Post-reply Markdown presentation for the fixed-cell high-resolution reader.
 * Compaction never expands the reply and reuses its existing text and colors. */
#ifndef N1_READER_H
#define N1_READER_H

#include <stdint.h>
#include <string.h>

static unsigned n1_read_marker(const char *s, unsigned left) {
    if (*s == '`') return 1;
    if (*s == '*') return left >= 2 && s[1] == '*' ? 2 : 1;
    return 0;
}

static unsigned n1_read_markdown(char *text, uint8_t *colors, unsigned count,
                                 uint8_t heading, uint8_t code, uint8_t quote) {
    unsigned out = 0;
    int fenced = 0;
    for (unsigned at = 0; at < count;) {
        unsigned end = at;
        while (end < count && text[end] != '\n') ++end;
        unsigned first = at;
        while (first < end && text[first] == ' ' && first - at < 3) ++first;
        if (end - first >= 3 && !memcmp(text + first, "```", 3)) {
            fenced = !fenced;
            at = end + (end < count);
            continue;
        }
        unsigned start = at;
        int line_color = fenced ? code : -1;
        if (!fenced) {
            unsigned mark = first;
            while (mark < end && text[mark] == '#' && mark - first < 6) ++mark;
            if (mark > first && mark < end && text[mark] == ' ') {
                start = mark + 1;
                line_color = heading;
            } else if (end - first >= 2 && text[first] == '>' && text[first + 1] == ' ') {
                start = first + 2;
                line_color = quote;
            } else if (end - first >= 2 && strchr("*+-", text[first]) && text[first + 1] == ' ') {
                text[first] = '-';
                colors[first] = heading;
            }
        }
        for (unsigned i = start; i < end;) {
            const char ch = text[i];
            const unsigned marker = fenced ? 0 : n1_read_marker(text + i, end - i);
            if (marker && i + marker < end && text[i + marker] != ' ') {
                unsigned close = i + marker + 1;
                while (close + marker <= end) {
                    if (text[close - 1] != ' ' && text[close] == ch &&
                        n1_read_marker(text + close, end - close) == marker) break;
                    ++close;
                }
                if (close + marker <= end) {
                    for (unsigned j = i + marker; j < close; ++j) {
                        text[out] = text[j];
                        colors[out++] = ch == '`' ? code : heading;
                    }
                    i = close + marker;
                    continue;
                }
            }
            text[out] = ch;
            colors[out++] = line_color < 0 ? colors[i] : line_color;
            ++i;
        }
        if (end < count) {
            text[out] = '\n';
            colors[out++] = colors[end];
            ++end;
        }
        at = end;
    }
    return out;
}

/* Return the next row's source offset. A hard wrap consumes at least one
 * character, including inside long code words. The separating space is omitted. */
static unsigned n1_read_row(const char *text, unsigned count, unsigned start,
                            unsigned width, unsigned *end) {
    unsigned at = start, space = start;
    while (at < count && at - start < width && text[at] != '\n') {
        if (text[at] == ' ') space = at;
        ++at;
    }
    if (at < count && at - start == width && text[at] != ' ' && text[at] != '\n' && space > start)
        at = space;
    *end = at;
    return at + (at < count && (text[at] == ' ' || text[at] == '\n'));
}

typedef struct { unsigned index, total, start; } n1_read_page;

/* A negative page index selects the page containing the previous size's first
 * character. Page boundaries consist only of wrapped rows. */
static n1_read_page n1_read_find(const char *text, unsigned count, unsigned width,
                                unsigned height, int index, unsigned anchor) {
    n1_read_page page = { .total = 1 };
    for (unsigned at = 0, line = 0; at < count; ++line) {
        if (line % height == 0) {
            page.total = line / height + 1;
            if ((index >= 0 && (unsigned)index >= page.total - 1) || (index < 0 && at <= anchor)) {
                page.index = page.total - 1;
                page.start = at;
            }
        }
        unsigned end;
        at = n1_read_row(text, count, at, width, &end);
    }
    return page;
}

#endif
