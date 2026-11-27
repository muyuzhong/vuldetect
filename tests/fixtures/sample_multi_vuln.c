/* Sample C file exercising comments, literals, macros, structs, enums, K&R, and real hazards. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UNBALANCED_OPEN_BRACE {
#define MULTILINE_MACRO(x) \
    do { \
        if (x) { /* tricky { */ } \
    } while (0)

/* Block comment with fake function:
   void ghost_in_comment(int x) { return; }
*/
// Single-line comment: int ghost_line(void) { return 0; }

struct PacketHeader {
    unsigned int magic;
    unsigned int payload_len;
};

enum ParseState {
    STATE_IDLE = 0,
    STATE_READING = 1,
};

static const int kLookupTable[] = { 1, 2, 4, 8, 16 };
static struct PacketHeader kDefaultHeader = { .magic = 0x56554C44, .payload_len = 0 };

void vuln_copy_header(const char *untrusted_input)
{
    char local_buf[32];
    const char *fmt_brace = "header={%s} \"still string {\"";
    char sep = '{';
    if (sep == '}') {
        return;
    }
    strcpy(local_buf, untrusted_input);
    printf(fmt_brace, local_buf);
}

int safe_sum_clamped(const int *items, int count)
{
    if (items == NULL || count <= 0) {
        return 0;
    }
    int total = 0;
    for (int i = 0; i < count; i++) {
        total += items[i];
    }
    return total;
}

static int legacy_kr_copy(dst, src, cap)
    char *dst;
    const char *src;
    size_t cap;
{
    if (!dst || !src || cap == 0) {
        return -1;
    }
    snprintf(dst, cap, "%s", src);
    return 0;
}
