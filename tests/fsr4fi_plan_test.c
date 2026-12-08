// The pack reader and the frame rule of frame_gen_by = fsr4 (runtime/fsr4fi_plan.h) on the CPU: no Vulkan, no pack.
//
// The reader: a small plan written here is read back field by field; then one line at a time is spoiled in every way
// the reader must refuse (the plan comes from a folder the user points at, and what it says is replayed on the GPU).
// The frame rule: every row of its case table, then random runs of frames against a reference that keeps the whole
// history and decides each frame by looking back at it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fsr4fi_plan.h"

static int fails, checks;
#define CHECK(c) do { checks++; if (!(c)) { fails++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static const char *const GOOD[] = {
    "fsr4fi-pack 1",
    "size 24 12",
    "sampler S0 0 0 2",
    "image I2 83 8 4",
    "image I5 101 8 4",
    "image I6 101 8 4",
    "image I10 37 24 12",
    "image I12 16 1 1",
    "image I13 37 1 1",
    "buffer scratch 640",
    "buffer weights 16 weights.bin",
    "imagedata I12 i12.bin",
    "const tensor tensor.bin",
    "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6",
    "pipeline 191 p191.spv main 0 320:0:S0 0:2 1:2 128:3 256:6",
    "list 0",
    "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate",
    "clear I5",
    "copy I2 I5 8 4",
    "dispatch 0 3 2 1 0=weights 1=I10 2=Hscene 7=Hui 128=scratch 129=Hout 256=frame 257=tensor",
    "copy Hscene I10 24 12",
    "list 1",
    "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate",
    "clear I6",
    "dispatch 0 3 2 1 0=weights 1=I10 2=Hpresent 7=I13 128=scratch 129=Hout 256=frame 257=tensor",
    "copy Hpresent I10 24 12",
};
enum { NGOOD = sizeof GOOD / sizeof GOOD[0] };

static char text[8192];
// The good plan with line `at` replaced by `with` (NULL: left out); at < 0 for the plan as it is.
static size_t plan(int at, const char *with) {
    size_t n = 0;
    for (int i = 0; i < NGOOD; i++) {
        const char *l = i == at ? with : GOOD[i];
        if (l) n += (size_t)snprintf(text + n, sizeof text - n, "%s\n", l);
    }
    return n;
}

static int refused(int at, const char *with, const char *words) {
    static Fsr4fiPlan p;
    char err[160];
    size_t n = plan(at, with);
    if (fsr4fi_plan_parse(text, n, &p, err)) {
        fsr4fi_plan_free(&p);
        printf("  accepted: line %d as \"%s\"\n", at + 1, with ? with : "(left out)");
        return 0;
    }
    if (!strstr(err, words))
        printf("  refused line %d as \"%s\" with \"%s\", expected \"%s\"\n", at + 1, with ? with : "", err, words);
    return strstr(err, words) != NULL && p.list[0] == NULL && p.list[1] == NULL;
}

// The frame rule's reference: the whole history is kept, and a frame is decided by looking back at it.
typedef struct { int ready, size_ok, upscaler_reset, hudless; uint64_t sequence; } Event;
static Fsr4fiStep reference(const Event *e, int n) {   // the step of event n - 1
    Fsr4fiStep r = {0, 0, 0, 0, 0};
    const Event *now = &e[n - 1], *before = n > 1 ? &e[n - 2] : NULL;
    int recorded_before = 0;
    for (int i = 0; i < n - 1; i++) recorded_before += e[i].ready && e[i].size_ok;
    if (!now->ready || !now->size_ok) return r;
    r.record = 1, r.list = recorded_before % 2, r.count = (uint64_t)recorded_before;
    int before_recorded = before && before->ready && before->size_ok;
    r.reset = !before_recorded || now->upscaler_reset || now->sequence != before->sequence + 1 ||
              (now->hudless != 0) != (before->hudless != 0);
    r.generated = !r.reset;
    return r;
}

static int same(Fsr4fiStep a, Fsr4fiStep b) {
    return a.record == b.record && a.reset == b.reset && a.list == b.list && a.generated == b.generated &&
           a.count == b.count;
}

int main(void) {
    static Fsr4fiPlan p;
    char err[160];
    // ---- the good plan, read back
    size_t n = plan(-1, NULL);
    CHECK(fsr4fi_plan_parse(text, n, &p, err));
    CHECK(p.out_w == 24 && p.out_h == 12 && p.sampler_mag == 0 && p.sampler_min == 0 && p.sampler_address == 2);
    CHECK(p.image[2].present &&
          p.image[2].format == 83 && p.image[2].w == 8 && p.image[2].h == 4 && !p.image[3].present);
    CHECK(p.image[10].format == 37 && p.image[10].w == 24 && p.image[10].h == 12);
    CHECK(p.scratch_bytes == 640 && p.weights_bytes == 16 && !strcmp(p.weights_file, "weights.bin"));
    CHECK(p.data_image == 12 && !strcmp(p.data_file, "i12.bin") && !strcmp(p.tensor_file, "tensor.bin"));
    CHECK(p.pipe[0].present &&
          p.pipe[191].present && !p.pipe[1].present && p.pipe[0].subgroup == 32 && !p.pipe[191].subgroup);
    CHECK(!strcmp(p.pipe[0].file, "p000.spv") && !strcmp(p.pipe[0].entry, "pass0") && p.pipe[0].nslots == 9);
    CHECK(p.pipe[0].slot[0].binding == 320 && p.pipe[0].slot[0].type == FSR4FI_T_SAMPLER);
    CHECK(p.pipe[0].slot[8].binding == 257 && p.pipe[0].slot[8].type == FSR4FI_T_UNIFORM);
    CHECK(p.nops[0] == 5 && p.nops[1] == 4);
    if (p.nops[0] == 5 && p.nops[1] == 4) {
        const Fsr4fiOp *o = p.list[0];
        CHECK(o[0].op == FSR4FI_OP_DISPATCH && o[0].pipe == 191 && o[0].grid[0] == 1 && o[0].nbinds == 4);
        CHECK(o[0].bind[0].binding == 0 &&
              o[0].bind[0].res.kind == FSR4FI_HMOTION && o[0].bind[0].type == FSR4FI_T_SAMPLED);
        CHECK(o[0].bind[2].binding == 128 && o[0].bind[2].res.kind == FSR4FI_IMAGE && o[0].bind[2].res.image == 2);
        CHECK(o[0].bind[2].type == FSR4FI_T_STORAGE && o[0].bind[3].res.kind == FSR4FI_DILATE);
        CHECK(o[1].op == FSR4FI_OP_CLEAR && o[1].a.kind == FSR4FI_IMAGE && o[1].a.image == 5);
        CHECK(o[2].op == FSR4FI_OP_COPY && o[2].a.image == 2 && o[2].b.image == 5 && o[2].w == 8 && o[2].h == 4);
        CHECK(o[3].grid[0] == 3 && o[3].grid[1] == 2 && o[3].grid[2] == 1 && o[3].nbinds == 8);
        CHECK(o[3].bind[0].res.kind == FSR4FI_WEIGHTS && o[3].bind[2].res.kind == FSR4FI_HSCENE);
        CHECK(o[3].bind[3].res.kind == FSR4FI_HUI && o[3].bind[4].res.kind == FSR4FI_SCRATCH);
        CHECK(o[3].bind[5].res.kind == FSR4FI_HOUT && o[3].bind[6].res.kind == FSR4FI_FRAME);
        CHECK(o[3].bind[7].res.kind == FSR4FI_TENSOR && o[3].bind[7].binding == 257);
        CHECK(o[4].op == FSR4FI_OP_COPY && o[4].a.kind == FSR4FI_HSCENE && o[4].b.image == 10 && o[4].w == 24);
        CHECK(p.list[1][2].bind[3].res.kind == FSR4FI_IMAGE && p.list[1][2].bind[3].res.image == 13);
        CHECK(p.list[1][3].a.kind == FSR4FI_HPRESENT);
    }
    fsr4fi_plan_free(&p);
    CHECK(p.list[0] == NULL && p.nops[0] == 0);
    // Windows line ends and blank lines read the same
    {
        static char crlf[8192];
        size_t m = 0;
        for (int i = 0; i < NGOOD; i++) m += (size_t)snprintf(crlf + m, sizeof crlf - m, "%s\r\n\r\n", GOOD[i]);
        CHECK(fsr4fi_plan_parse(crlf, m, &p, err) && p.nops[0] == 5 && p.nops[1] == 4 && p.image[13].present);
        fsr4fi_plan_free(&p);
    }

    // ---- what the reader refuses
    CHECK(refused(0, "fsr4fi-pack 2", "version 2"));
    CHECK(refused(0, "plan 1", "not a pack's plan"));
    CHECK(refused(0, NULL, "not a pack's plan"));
    CHECK(refused(1, NULL, "does not fit its source"));         // no size: the picture copy cannot be checked
    CHECK(refused(1, "size 24 12\nsize 24 12", "second or malformed size"));
    CHECK(refused(1, "size 24", "malformed size") && refused(1, "size 0 12", "malformed size"));
    CHECK(refused(1, "size 24 99999", "malformed size") && refused(1, "size -24 12", "malformed size"));
    CHECK(refused(2, NULL, "lacks its size, sampler"));
    CHECK(refused(2, "sampler S1 0 0 2", "malformed sampler") && refused(2, "sampler S0 2 0 2", "malformed sampler"));
    CHECK(refused(3, "image I2 83 8", "malformed or repeated image") && refused(3, "image I99 83 8 4",
                  "repeated image"));
    CHECK(refused(3, "image I2 83 0 4", "repeated image") && refused(4, "image I2 83 8 4", "repeated image"));
    CHECK(refused(3, "image I2 83 8 4x", "repeated image"));
    CHECK(refused(3, NULL, "a resource the plan does not have: I2"));
    CHECK(refused(9, NULL, "lacks its size") && refused(9, "buffer scratch 0", "repeated buffer"));
    CHECK(refused(10, NULL, "lacks its size") && refused(10, "buffer weights 16", "repeated buffer"));
    CHECK(refused(10, "buffer weights 16 ../weights.bin", "repeated buffer"));
    CHECK(refused(10, "buffer weights 16 /etc/passwd", "repeated buffer"));
    CHECK(refused(10, "buffer weights 16 .hidden", "repeated buffer") && refused(10, "buffer other 16",
                  "repeated buffer"));
    CHECK(refused(11, "imagedata I3 i12.bin", "an image the plan does not have"));
    CHECK(refused(11, "imagedata Hout i12.bin", "an image the plan does not have"));
    CHECK(refused(11, "imagedata I12 a/b.bin", "an image the plan does not have"));
    CHECK(refused(12, NULL, "lacks its size") && refused(12, "const other tensor.bin", "repeated const"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6",
                  "which pipeline 0 does not declare"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6 300:2",
                  "binds 8 of pipeline 0's 9"));
    CHECK(refused(13, "pipeline 0 ../p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6", "not plain"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:1 256:6 257:6",
                  "does not make"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6", "does not make"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 256:6",
                  "binding 256 twice"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:2 256:6 257:6",
                  "holds Hout, which is not"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:6 1:2 2:2 7:2 128:7 129:3 256:6 257:6",
                  "holds weights, which is not"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:7 257:6",
                  "holds frame, which is not"));
    CHECK(refused(13, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:3 7:2 128:7 129:3 256:6 257:6",
                  "holds Hscene, which is not"));
    CHECK(refused(13, "pipeline 999 p000.spv pass0 32 320:0:S0 0:7", "malformed or repeated pipeline"));
    CHECK(refused(13, NULL, "a pipeline the plan does not have"));
    CHECK(refused(14, "pipeline 0 p191.spv main 0 320:0:S0 0:2", "malformed or repeated pipeline"));
    CHECK(refused(15, NULL, "before the first list") && refused(15, "list 2", "malformed or repeated list"));
    CHECK(refused(21, "list 0", "malformed or repeated list") && refused(21, NULL, "lacks one of its two lists"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2", "binds 3 of pipeline 191's 4"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate 257=tensor",
                  "which pipeline 191 does not declare"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 0=Hdepth 128=I2 256=dilate", "binding 0 twice"));
    CHECK(refused(16, "dispatch 191 0 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate", "malformed dispatch size"));
    CHECK(refused(16, "dispatch 191 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate", "malformed dispatch size"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I3 256=dilate", "does not have: I3"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=nothing", "does not have: nothing"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128 256=dilate", "malformed binding"));
    CHECK(refused(16, "dispatch 191 1 1 1 0=Hmotion 1=scratch 128=I2 256=dilate", "holds scratch, which is not"));
    CHECK(refused(16, "dispatch 190 1 1 1 0=Hmotion", "a pipeline the plan does not have"));
    CHECK(refused(17, "clear I3", "not one of the plan's images") && refused(17, "clear Hout",
                  "not one of the plan's images"));
    CHECK(refused(17, "clear I5 I6", "not one of the plan's images"));
    CHECK(refused(18, "copy I2 I5 9 4", "does not fit its destination") && refused(18, "copy I10 I5 8 4 1",
                  "malformed copy"));
    CHECK(refused(18, "copy I10 I2 8 5", "does not fit its destination") && refused(18, "copy I12 I5 2 1",
                  "does not fit its source"));
    CHECK(refused(18, "copy I2 Hout 8 4", "does not fit its destination"));
    CHECK(refused(18, "copy Hdepth I5 8 4", "does not fit its source") && refused(18, "copy I2 I5 0 4",
                  "malformed copy"));
    CHECK(refused(20, "copy Hscene I10 25 12", "does not fit its destination"));
    CHECK(refused(20, "teleport I3", "unknown line kind"));
    {   // cut short, empty, a zero byte, a very long line
        size_t full = plan(-1, NULL), cut = (size_t)(strstr(text, "list 1") - text);
        CHECK(!fsr4fi_plan_parse(text, cut, &p, err) && strstr(err, "lacks one of its two lists"));
        CHECK(!fsr4fi_plan_parse(text, 0, &p, err) && strstr(err, "an empty plan"));
        CHECK(!fsr4fi_plan_parse(text, 5, &p, err) && strstr(err, "not a pack's plan"));
        text[20] = 0;
        CHECK(!fsr4fi_plan_parse(text, full, &p, err) && strstr(err, "a zero byte"));
        static char many[8192];
        size_t m = (size_t)snprintf(many, sizeof many, "fsr4fi-pack 1\nsize 24 12\nclear");
        for (int i = 0; i < 100; i++) m += (size_t)snprintf(many + m, sizeof many - m, " I5");
        CHECK(!fsr4fi_plan_parse(many, m, &p, err) && strstr(err, "too many words"));
    }
    {   // more operations than a list may hold
        static char big[65536];
        size_t m = plan(-1, NULL);
        memcpy(big, text, m);
        for (int i = 0; i < FSR4FI_MAX_OPS; i++) m += (size_t)snprintf(big + m, sizeof big - m, "clear I6\n");
        CHECK(!fsr4fi_plan_parse(big, m, &p, err) && strstr(err, "too many operations"));
    }
    // every cut of the good plan is either refused or read: no crash, nothing left to free on a refusal
    {
        size_t full = plan(-1, NULL);
        int ok = 0;
        for (size_t cut = 0; cut < full; cut++) {
            if (fsr4fi_plan_parse(text, cut, &p, err)) ok++, fsr4fi_plan_free(&p);
            else CHECK(p.list[0] == NULL && err[0]);
        }
        CHECK(ok > 0 && ok < 40);   // only cuts inside the last line or two still make a whole plan
    }

    // ---- the frame rule: the case table, one row each (previous frame -> this frame)
    {
        Fsr4fiSeq s = {0};
        Fsr4fiStep r;
        // none (the first) -> good: recorded with reset, not shown, list 0
        r = fsr4fi_step(&s, 1, 1, 0, 0, 100);
        CHECK(r.record && r.reset && !r.generated && r.list == 0 && r.count == 0);
        // recorded -> good: recorded, shown, the other list
        r = fsr4fi_step(&s, 1, 1, 0, 0, 101);
        CHECK(r.record && !r.reset && r.generated && r.list == 1 && r.count == 1);
        // recorded -> the upscaler restarted: recorded with reset, not shown, the other list
        r = fsr4fi_step(&s, 1, 1, 1, 0, 102);
        CHECK(r.record && r.reset && !r.generated && r.list == 0);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 103);
        CHECK(r.record && r.generated && r.list == 1);
        // recorded -> another size: not recorded, and the lists stay where they were
        r = fsr4fi_step(&s, 1, 0, 0, 0, 104);
        CHECK(!r.record && !r.generated && !r.reset);
        // not recorded -> good: recorded with reset, the other list than the last recorded one
        r = fsr4fi_step(&s, 1, 1, 0, 0, 105);
        CHECK(r.record && r.reset && !r.generated && r.list == 0 && r.count == 4);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 106);
        CHECK(r.generated && r.list == 1);
        // recorded -> the pipelines are not ready: not recorded; then a restart
        r = fsr4fi_step(&s, 0, 1, 0, 0, 107);
        CHECK(!r.record && !r.generated);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 108);
        CHECK(r.record && r.reset && r.list == 0);
        // recorded without a HUD-less picture -> with one, and back: a restart each time, then shown again
        r = fsr4fi_step(&s, 1, 1, 0, 1, 109);
        CHECK(r.record && r.reset && !r.generated && r.list == 1);
        r = fsr4fi_step(&s, 1, 1, 0, 2, 110);     // any non-zero value is "has one"
        CHECK(r.generated && r.list == 0);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 111);
        CHECK(r.record && r.reset && !r.generated);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 112);
        CHECK(r.generated);
        // recorded -> the sequence jumped (a frame was noted and never came here), or went back: a restart
        r = fsr4fi_step(&s, 1, 1, 0, 0, 114);
        CHECK(r.record && r.reset && !r.generated);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 114);
        CHECK(r.record && r.reset);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 113);
        CHECK(r.record && r.reset);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 114);
        CHECK(r.generated);
        // the sequence wraps: the frame after the largest number is 0
        s = (Fsr4fiSeq){0};
        fsr4fi_step(&s, 1, 1, 0, 0, UINT64_MAX);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 0);
        CHECK(r.generated);
    }
    // random runs against the reference that looks back over the whole history
    srand(11);
    for (int run = 0; run < 2000; run++) {
        Event e[50];
        Fsr4fiSeq s = {0};
        uint64_t seq = (uint64_t)rand();
        int hud = rand() & 1, bad = 0;
        for (int i = 0; i < 50 && !bad; i++) {
            seq += rand() % 12 ? 1 : (uint64_t)(rand() % 4);   // mostly the next frame; sometimes the same or a jump
            if (rand() % 9 == 0) hud = !hud;
            e[i] = (Event){rand() % 10 != 0, rand() % 10 != 0, rand() % 12 == 0, hud, seq};
            Fsr4fiStep got = fsr4fi_step(&s, e[i].ready, e[i].size_ok, e[i].upscaler_reset, e[i].hudless,
                                         e[i].sequence);
            bad = !same(got, reference(e, i + 1));
        }
        if (bad) { CHECK(!"the frame rule differs from the reference"); break; }
    }
    printf("fsr4fi plan: %d checks, %d failures\n", checks, fails);
    return fails != 0;
}
