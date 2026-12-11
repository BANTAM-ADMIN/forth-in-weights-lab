// hf16.c - hexaforth's reference VM (vm.c, unmodified, included below) run
// for a set of cases.  Each case is an image and a number of instructions;
// what the machine is left as is printed as one line of JSON.
//
// vm() starts from empty stacks every time it is called, so "the state after
// n instructions" is had by running n from reset.  Each case runs in a child
// process: the strict build exits(3) at a fetch, store or jump outside
// memory, and that must end the case and not the batch.
//
// Input (binary, stdin): u32 count; then per case u32 steps, u32 words,
// u32 keys, words x u16, keys x u8 (what is typed at the keyboard).  Memory is printed as the cells that differ from the image.
#include "/hexaforth/vm.c"
#include <sys/wait.h>
#include <unistd.h>

static context ctx;
static uint16_t image[MEM_BYTES / 2];

static uint32_t r32(void) { uint32_t v = 0; if (fread(&v, 4, 1, stdin) != 1) exit(2); return v; }

static void run_case(uint32_t steps, uint32_t words, FILE *keys) {
    memset(&ctx, 0, sizeof ctx);
    memcpy(ctx.memory, image, sizeof image);
    ctx.OUT = tmpfile();
    ctx.IN = keys;
    strict_steps = steps;
    if (steps) vm(&ctx);
    long outlen = ftell(ctx.OUT);
    rewind(ctx.OUT);
    printf("{\"pc\":%d,\"cycles\":%llu,\"halted\":%s,\"ds\":[", ctx.EIP,
           (unsigned long long)ctx.CYCLES, ctx.memory[ctx.EIP] == 0 ? "true" : "false");
    for (int i = 0; i < ctx.SP; i++) printf("%s%u", i ? "," : "", (unsigned)(ctx.DSTACK[i] & 0xffff));
    printf("],\"rs\":[");
    for (int i = 0; i < ctx.RSP; i++) printf("%s%u", i ? "," : "", (unsigned)(ctx.RSTACK[i] & 0xffff));
    printf("],\"park\":[%u,%u],\"sp\":%d,\"rsp\":%d,\"out\":[", (unsigned)(ctx.DSTACK_park & 0xffff),
           (unsigned)(ctx.RSTACK_park & 0xffff), ctx.SP, ctx.RSP);
    for (long i = 0; i < outlen; i++) printf("%s%d", i ? "," : "", fgetc(ctx.OUT));
    printf("],\"mem\":[");
    int first = 1;
    for (unsigned i = 0; i < MEM_BYTES / 2; i++)
        if (ctx.memory[i] != image[i]) { printf("%s[%u,%u]", first ? "" : ",", i, ctx.memory[i]); first = 0; }
    printf("]}\n");
    fflush(stdout);
}

int main(void) {
    uint32_t count = r32();
    for (uint32_t c = 0; c < count; c++) {
        uint32_t steps = r32(), words = r32(), nkeys = r32();
        if (words > MEM_BYTES / 2) return 2;
        memset(image, 0, sizeof image);
        if (words && fread(image, 2, words, stdin) != words) return 2;
        FILE *keys = tmpfile();
        for (uint32_t i = 0; i < nkeys; i++) { int ch = fgetc(stdin); if (ch < 0) return 2; fputc(ch, keys); }
        rewind(keys);
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) { run_case(steps, words, keys); _exit(0); }
        fclose(keys);
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            printf("{\"stopped\":%d}\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            fflush(stdout);
        }
    }
    return 0;
}
