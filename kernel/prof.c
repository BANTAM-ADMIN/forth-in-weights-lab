// prof.c - what hexaforth's real 16-bit kernel executes.
//
//   prof nuc16.hex session.txt
//
// Runs the kernel with session.txt as its keyboard and stops at the first
// key read past the end of it.  Prints one JSON object: how many
// instructions of each kind ran before the first key was asked for (boot)
// and after (the session), which ports were used, how far the stacks and
// memory reached, and the instruction count at every key read.
#include "vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void prof(context *ctx, int64_t pc, int sp, int rsp, int64_t T, int64_t R, uint64_t cycles);
#include "/tmp/hf/vm_prof.c"

#define CELLS 65536
static uint64_t kind[2][5];             // literal, variable, jump, jump-if-zero, call
static uint64_t alu[2][16];             // by operation
static uint64_t out_sel[2][4], in_sel[2][4];
static uint64_t port_w[2][256], port_r[2][256], port_other[2];
static uint64_t shift_amt[2][64], lit_shift[2][4];
static uint64_t loads_high[2], stores_high[2];   // at or past cell 16384
static int max_sp[2], max_rsp[2];
static int64_t max_pc[2], max_addr[2];
static uint8_t written[CELLS], read_[CELLS], ran[CELLS];
static uint64_t key_at[1 << 16];
static long nkeys, nchars;
static int phase;
static FILE *captured;

static void touch(int64_t a, int store) {
    a &= 0xffff;
    if (a > max_addr[phase]) max_addr[phase] = a;
    if (a >= 16384) { if (store) stores_high[phase]++; else loads_high[phase]++; }
    if (store) written[a] = 1; else read_[a] = 1;
}

static void hist(const char *name, uint64_t *h, int n) {
    printf("\"%s\":{", name);
    int first = 1;
    for (int i = 0; i < n; i++)
        if (h[i]) { printf("%s\"%d\":%llu", first ? "" : ",", i, (unsigned long long)h[i]); first = 0; }
    printf("}");
}

static void dump(uint64_t cycles) {
    long nw = 0, nr = 0, nx = 0, nw_high = 0, nx_high = 0;
    for (int i = 0; i < CELLS; i++) {
        nw += written[i]; nr += read_[i]; nx += ran[i];
        if (i >= 16384) { nw_high += written[i]; nx_high += ran[i]; }
    }
    printf("{\"cycles\":%llu,\"keys\":%ld,", (unsigned long long)cycles, nkeys);
    printf("\"cells_written\":%ld,\"cells_written_high\":%ld,\"cells_read\":%ld,"
           "\"cells_run\":%ld,\"cells_run_high\":%ld,", nw, nw_high, nr, nx, nx_high);
    for (int p = 0; p < 2; p++) {
        printf("\"%s\":{", p ? "session" : "boot");
        hist("kind", kind[p], 5); printf(",");
        hist("alu", alu[p], 16); printf(",");
        hist("in", in_sel[p], 4); printf(",");
        hist("out", out_sel[p], 4); printf(",");
        hist("port_w", port_w[p], 256); printf(",");
        hist("port_r", port_r[p], 256); printf(",");
        hist("shift_amt", shift_amt[p], 64); printf(",");
        hist("lit_shift", lit_shift[p], 4); printf(",");
        printf("\"port_other\":%llu,\"loads_high\":%llu,\"stores_high\":%llu,"
               "\"max_sp\":%d,\"max_rsp\":%d,\"max_pc\":%lld,\"max_addr\":%lld},",
               (unsigned long long)port_other[p], (unsigned long long)loads_high[p],
               (unsigned long long)stores_high[p], max_sp[p], max_rsp[p],
               (long long)max_pc[p], (long long)max_addr[p]);
    }
    printf("\"key_at\":[");
    for (long i = 0; i < nkeys; i++) printf("%s%llu", i ? "," : "", (unsigned long long)key_at[i]);
    printf("],\"out\":\"");
    long n = ftell(captured);
    rewind(captured);
    for (long i = 0; i < n; i++) {
        int c = fgetc(captured);
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c == '\n') printf("\\n");
        else if (c < 32 || c > 126) printf("\\u%04x", c);
        else putchar(c);
    }
    printf("\"}\n");
}

static void prof(context *ctx, int64_t pc, int sp, int rsp, int64_t T, int64_t R, uint64_t cycles) {
    uint16_t ins = ctx->memory[pc];
    int p = phase;
    ran[pc & 0xffff] = 1;
    if (pc > max_pc[p]) max_pc[p] = pc;
    if (sp > max_sp[p]) max_sp[p] = sp;
    if (rsp > max_rsp[p]) max_rsp[p] = rsp;
    if (ins & 0x8000) {
        int sh = (ins >> 12) & 3;
        if (sh == 3) { kind[p][1]++; touch(VAR_BASE + (ins & 0xfff), (ins >> 14) & 1); }
        else { kind[p][0]++; lit_shift[p][sh]++; }
        return;
    }
    int type = (ins >> 13) & 3;
    if (type < 3) { kind[p][2 + type]++; return; }
    int in = (ins >> 10) & 3, out = (ins >> 8) & 3, op = (ins >> 4) & 15;
    int64_t N = sp >= 2 ? ctx->DSTACK[sp - 2] : 0;
    int64_t IN = in == 0 ? N : in == 1 ? T : in == 3 ? R : -1;
    alu[p][op]++; in_sel[p][in]++; out_sel[p][out]++;
    if (in == 2) touch(T, 0);
    if (op == 14 && IN >= 0) touch(IN, 0);
    if (op == 12 || op == 13) shift_amt[p][T & 63]++;
    if (out == 3) touch(T, 1);
    if (out == 2) port_w[p][T & 255]++;
    if (op == 15) {
        if (IN < 0) { port_other[p]++; return; }
        port_r[p][IN & 255]++;
        if ((IN & 0xffff) == 0xe0) {
            if (nkeys >= nchars) { dump(cycles); exit(0); }
            key_at[nkeys++] = cycles;
            phase = 1;
        }
    }
}

int main(int argc, char **argv) {
    static context ctx;
    FILE *hex = fopen(argv[1], "r");
    if (!hex) { perror(argv[1]); return 2; }
    char line[64];
    int here = 0;
    while (fgets(line, sizeof line, hex)) {
        uint32_t v = (uint32_t)strtoul(line, NULL, 16);
        ctx.memory[here] = v & 0xffff;
        ctx.memory[here + 1] = v >> 16;
        here += 2;
    }
    fclose(hex);
    ctx.IN = fopen(argv[2], "r");
    if (!ctx.IN) { perror(argv[2]); return 2; }
    fseek(ctx.IN, 0, SEEK_END); nchars = ftell(ctx.IN); rewind(ctx.IN);
    captured = tmpfile();
    ctx.OUT = captured;
    fprintf(stderr, "image: %d cells\n", here);
    vm(&ctx);
    dump(ctx.CYCLES);
    return 0;
}
