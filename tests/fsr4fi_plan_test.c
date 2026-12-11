// The pack reader and the frame rule of frame_gen_by = fsr4 (runtime/fsr4fi_plan.h) on the CPU: no Vulkan, no pack.
//
// The reader: a small plan written here is read back field by field; then one line at a time is spoiled in every way
// the reader must refuse (the plan comes from a folder the user points at, and what it says is replayed on the GPU).
// The frame rule: every row of its case table, then random runs of frames against a reference that keeps the whole
// history and decides each frame by looking back at it.
#include <math.h>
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
    "standin Hui I13",
    "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6",
    "pipeline 191 p191.spv main 0 320:0:S0 0:2 1:2 128:3 256:6",
    "list 0",
    "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate",
    "clear I5",
    "copy I5 I6 8 4",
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
typedef struct { int ready, size_ok, upscaler_reset, hudless; uint64_t sequence; uint32_t format; } Event;
static Fsr4fiStep reference(const Event *e, int n) {   // the step of event n - 1
    Fsr4fiStep r = {0, 0, 0, 0, 0, FSR4FI_WHY_MADE};
    const Event *now = &e[n - 1], *before = n > 1 ? &e[n - 2] : NULL;
    int recorded_before = 0;
    for (int i = 0; i < n - 1; i++) recorded_before += e[i].ready && e[i].size_ok;
    if (!now->ready) { r.why = FSR4FI_WHY_UNREADY; return r; }
    if (!now->size_ok) { r.why = FSR4FI_WHY_SIZE; return r; }
    r.record = 1, r.list = recorded_before % 2, r.count = (uint64_t)recorded_before;
    int before_recorded = before && before->ready && before->size_ok;
    r.reset = !before_recorded || now->upscaler_reset || now->sequence != before->sequence + 1 ||
              (now->hudless != 0) != (before->hudless != 0) || now->format != before->format;
    r.generated = !r.reset;
    // the reason is the first that holds, in the enum's order; a generated frame has none
    if (!before_recorded) r.why = FSR4FI_WHY_FIRST;
    else if (now->sequence != before->sequence + 1) r.why = FSR4FI_WHY_GAP;
    else if (now->upscaler_reset) r.why = FSR4FI_WHY_UPSCALER;
    else if ((now->hudless != 0) != (before->hudless != 0)) r.why = FSR4FI_WHY_HUD;
    else if (now->format != before->format) r.why = FSR4FI_WHY_FORMAT;
    return r;
}

static int same(Fsr4fiStep a, Fsr4fiStep b) {
    return a.record == b.record && a.reset == b.reset && a.list == b.list && a.generated == b.generated &&
           a.count == b.count && a.why == b.why && (a.why == FSR4FI_WHY_MADE) == (a.generated != 0);
}

int main(int argc, char **argv) {
    static Fsr4fiPlan p;
    char err[160];
    // ---- the plans the pack tool writes (tests/fsr4fi_plan_test.py passes them): each is read
    for (int i = 1; i < argc; i++) {
        static char written[1 << 16];
        FILE *f = fopen(argv[i], "rb");
        const size_t n = f ? fread(written, 1, sizeof written, f) : 0;
        if (f) fclose(f);
        err[0] = 0;
        CHECK(n && fsr4fi_plan_parse(written, n, &p, err) && p.nops[0] == 9 && p.nops[1] == 9);
        if (err[0]) printf("  %s: %s\n", argv[i], err);
        CHECK((p.ui_image == 13) == (i == 2));   // the second one has the bindings for a picture before the HUD
        fsr4fi_plan_free(&p);
    }
    // ---- the good plan, read back
    size_t n = plan(-1, NULL);
    CHECK(fsr4fi_plan_parse(text, n, &p, err));
    CHECK(p.out_w == 24 && p.out_h == 12 && p.sampler_mag == 0 && p.sampler_min == 0 && p.sampler_address == 2);
    CHECK(p.image[2].present &&
          p.image[2].format == 83 && p.image[2].w == 8 && p.image[2].h == 4 && !p.image[3].present);
    CHECK(p.image[10].format == 37 && p.image[10].w == 24 && p.image[10].h == 12);
    CHECK(p.scratch_bytes == 640 && p.weights_bytes == 16 && !strcmp(p.weights_file, "weights.bin"));
    CHECK(p.ui_image == 13 && p.max_image == 13 && p.data_image == 12 && !strcmp(p.data_file, "i12.bin"));
    CHECK(!strcmp(p.tensor_file, "tensor.bin"));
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
        CHECK(o[2].op == FSR4FI_OP_COPY && o[2].a.image == 5 && o[2].b.image == 6 && o[2].w == 8 && o[2].h == 4);
        CHECK(o[3].grid[0] == 3 && o[3].grid[1] == 2 && o[3].grid[2] == 1 && o[3].nbinds == 8);
        CHECK(o[3].bind[0].res.kind == FSR4FI_WEIGHTS && o[3].bind[2].res.kind == FSR4FI_HSCENE);
        CHECK(o[3].bind[3].res.kind == FSR4FI_HUI && o[3].bind[4].res.kind == FSR4FI_SCRATCH);
        CHECK(o[3].bind[5].res.kind == FSR4FI_HOUT && o[3].bind[6].res.kind == FSR4FI_FRAME);
        CHECK(o[3].bind[7].res.kind == FSR4FI_TENSOR && o[3].bind[7].binding == 257);
        CHECK(o[4].op == FSR4FI_OP_COPY && o[4].a.kind == FSR4FI_HSCENE && o[4].b.image == 10 && o[4].w == 24);
        CHECK(p.list[1][2].bind[3].res.kind == FSR4FI_IMAGE && p.list[1][2].bind[3].res.image == 13);
        // the one image the pictures are copied into follows the picture's format; the others keep their own
        CHECK(p.image[10].picture && !p.image[2].picture && !p.image[5].picture && !p.image[6].picture &&
              !p.image[12].picture && !p.image[13].picture);
        CHECK(fsr4fi_image_format(&p, 10, 37) == 37 && fsr4fi_image_format(&p, 10, 64) == 64);
        CHECK(fsr4fi_image_format(&p, 5, 64) == 101 && fsr4fi_image_format(&p, 13, 64) == 37);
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
    CHECK(refused(3, "image I2 83 8 4x", "repeated image") && refused(3, "image I2 84 8 4", "format 84 is not one"));
    CHECK(refused(2, "sampler S0 0 0 3", "malformed sampler"));   // a border has a colour the plan does not give
    CHECK(fsr4fi_format_bytes(16) == 2 && fsr4fi_format_bytes(37) == 4 && fsr4fi_format_bytes(83) == 4);
    CHECK(fsr4fi_format_bytes(100) == 4 && fsr4fi_format_bytes(101) == 8 && !fsr4fi_format_bytes(0));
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
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6",
                  "which pipeline 0 does not declare"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6 300:2",
                  "binds 8 of pipeline 0's 9"));
    CHECK(refused(14, "pipeline 0 ../p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6", "not plain"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:1 256:6 257:6",
                  "does not make"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6", "does not make"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 256:6",
                  "binding 256 twice"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:2 256:6 257:6",
                  "holds Hout, which is not"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:6 1:2 2:2 7:2 128:7 129:3 256:6 257:6",
                  "holds weights, which is not"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:7 257:6",
                  "holds frame, which is not"));
    CHECK(refused(14, "pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:3 7:2 128:7 129:3 256:6 257:6",
                  "holds Hscene, which is not"));
    CHECK(refused(14, "pipeline 999 p000.spv pass0 32 320:0:S0 0:7", "malformed or repeated pipeline"));
    CHECK(refused(14, NULL, "a pipeline the plan does not have"));
    CHECK(refused(13, NULL, "no standin line names its image") &&
          refused(13, "standin Hui I3", "malformed or repeated"));
    CHECK(refused(13, "standin Hui I13\nstandin Hui I13", "malformed or repeated standin"));
    CHECK(refused(13, "standin Hscene I13", "malformed or repeated standin"));
    CHECK(refused(15, "pipeline 0 p191.spv main 0 320:0:S0 0:2", "malformed or repeated pipeline"));
    CHECK(refused(16, NULL, "before the first list") && refused(16, "list 2", "malformed or repeated list"));
    CHECK(refused(22, "list 0", "malformed or repeated list") && refused(22, NULL, "lacks one of its two lists"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2", "binds 3 of pipeline 191's 4"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate 257=tensor",
                  "which pipeline 191 does not declare"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 0=Hdepth 128=I2 256=dilate", "binding 0 twice"));
    CHECK(refused(17, "dispatch 191 0 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate", "malformed dispatch size"));
    CHECK(refused(17, "dispatch 191 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate", "malformed dispatch size"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I3 256=dilate", "does not have: I3"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=nothing", "does not have: nothing"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128 256=dilate", "malformed binding"));
    CHECK(refused(17, "dispatch 191 1 1 1 0=Hmotion 1=scratch 128=I2 256=dilate", "holds scratch, which is not"));
    CHECK(refused(17, "dispatch 190 1 1 1 0=Hmotion", "a pipeline the plan does not have"));
    CHECK(refused(18, "clear I3", "not one of the plan's images") && refused(18, "clear Hout",
                  "not one of the plan's images"));
    CHECK(refused(18, "clear I5 I6", "not one of the plan's images"));
    CHECK(refused(19, "copy I5 I6 9 4", "does not fit its destination") && refused(19, "copy I10 I5 8 4 1",
                  "malformed copy"));
    CHECK(refused(19, "copy I10 I2 8 5", "does not fit its destination") && refused(19, "copy I12 I5 2 1",
                  "does not fit its source"));
    CHECK(refused(19, "copy I2 Hout 8 4", "does not fit its destination"));
    CHECK(refused(19, "copy I2 I5 8 4", "two formats") && refused(19, "copy Hscene I5 8 4", "two formats"));
    CHECK(refused(19, "copy Hdepth I5 8 4", "does not fit its source") && refused(19, "copy I5 I6 0 4",
                  "malformed copy"));
    CHECK(refused(21, "copy Hscene I10 25 12", "does not fit its destination"));
    CHECK(refused(21, "teleport I3", "unknown line kind"));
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

    {   // a copy out of the picture's image makes its destination one too, wherever the line stands: here before the
        // copy that fills I10, and in the other list
        size_t m = plan(20, "copy I10 I13 1 1");
        CHECK(fsr4fi_plan_parse(text, m, &p, err));
        CHECK(p.image[10].picture && p.image[13].picture && !p.image[5].picture && !p.image[6].picture);
        fsr4fi_plan_free(&p);
        m = plan(25, "copy I10 I13 1 1");
        CHECK(fsr4fi_plan_parse(text, m, &p, err));
        CHECK(p.image[10].picture && p.image[13].picture && !p.image[6].picture);
        fsr4fi_plan_free(&p);
    }
    // ---- which frames fit the pack, and which image a name is
    {
        Fsr4fiPlan q = {.out_w = 2560, .out_h = 1440};
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1440, 37) == FSR4FI_FITS);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 1706, 960, 37) == FSR4FI_FITS);     // 16:9 rounded to whole pixels
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 1280, 720, 37) == FSR4FI_FITS);
        CHECK(fsr4fi_frame_fits(&q, 1920, 1080, 1920, 1080, 37) == FSR4FI_OTHER_SIZE);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1441, 2560, 1440, 37) == FSR4FI_OTHER_SIZE);
        CHECK(fsr4fi_frame_fits(&q, 0, 0, 2560, 1440, 37) == FSR4FI_OTHER_SIZE);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 1920, 1440, 37) == FSR4FI_OTHER_SHAPE);   // 4:3 in a 16:9 picture
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 1440, 2560, 37) == FSR4FI_OTHER_SHAPE);   // the sides swapped
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 0, 960, 37) == FSR4FI_OTHER_SHAPE);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 1706, 0, 37) == FSR4FI_OTHER_SHAPE);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1440, 44) == FSR4FI_OTHER_FORMAT);  // BGRA: the copy would swap
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1440, 64) == FSR4FI_FITS);          // the 10-bit HDR picture
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1440, 58) == FSR4FI_OTHER_FORMAT);  // A2R10G10B10: swapped
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1440, 0) == FSR4FI_OTHER_FORMAT);
        CHECK(fsr4fi_frame_fits(&q, 1920, 1080, 1920, 1080, 64) == FSR4FI_OTHER_SIZE);
        CHECK(fsr4fi_picture_format_ok(37) && fsr4fi_picture_format_ok(64) && !fsr4fi_picture_format_ok(44));
        // the fiftieth: 2560x1440 against a render height one step either side of the edge (1440 * 51 / 50 = 1468.8)
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1468, 37) == FSR4FI_FITS);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1469, 37) == FSR4FI_OTHER_SHAPE);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1412, 37) == FSR4FI_FITS);
        CHECK(fsr4fi_frame_fits(&q, 2560, 1440, 2560, 1411, 37) == FSR4FI_OTHER_SHAPE);
        // sizes whose products pass 32 bits
        q.out_w = 16384, q.out_h = 16384;
        CHECK(fsr4fi_frame_fits(&q, 16384, 16384, 4000000000u, 4000000000u, 37) == FSR4FI_FITS);
        CHECK(fsr4fi_frame_fits(&q, 16384, 16384, 4000000000u, 2000000000u, 37) == FSR4FI_OTHER_SHAPE);
        q.out_w = 65536, q.out_h = 65536;   // 65536 * 65536 is 0 in 32 bits: a product kept short would refuse this
        CHECK(fsr4fi_frame_fits(&q, 65536, 65536, 65536, 65537, 37) == FSR4FI_FITS);
        // against the plain rule in floating point, over random sizes
        srand(5);
        for (int i = 0; i < 20000; i++) {
            const uint32_t w = 1 + (uint32_t)rand() % 4000, h = 1 + (uint32_t)rand() % 4000;
            const uint32_t rw = 1 + (uint32_t)rand() % 4000;
            // two in three near the picture's shape, where the fiftieth decides; the rest anything
            double near = (double)rw * h / w + rand() % 9 - 4;
            if (near < 0) near = 0;   // a height of 0 is one of the cases
            const uint32_t rh = rand() % 3 ? (uint32_t)near : 1 + (uint32_t)rand() % 4000;
            const double a = (double)rw * h, b = (double)rh * w;
            q.out_w = w, q.out_h = h;
            const int want = !rh || fabs(a - b) > floor(a / 50) ? FSR4FI_OTHER_SHAPE : FSR4FI_FITS;
            if (fsr4fi_frame_fits(&q, w, h, rw, rh, 37) != want) {
                CHECK(!"frame_fits differs from the plain rule");
                break;
            }
        }
        // the caller's images: each name, with and without a picture before the HUD
        CHECK(fsr4fi_caller_image(FSR4FI_HSCENE, 1) == FSR4FI_HSCENE);
        CHECK(fsr4fi_caller_image(FSR4FI_HSCENE, 0) == FSR4FI_HPRESENT);
        CHECK(fsr4fi_caller_image(FSR4FI_HUI, 1) == FSR4FI_HPRESENT);
        CHECK(fsr4fi_caller_image(FSR4FI_HUI, 0) == FSR4FI_IMAGE);
        for (int k = 0; k < FSR4FI_KINDS; k++)
            if (k != FSR4FI_HSCENE && k != FSR4FI_HUI)
                CHECK(fsr4fi_caller_image((uint8_t)k, 0) == k && fsr4fi_caller_image((uint8_t)k, 1) == k);
    }

    {   // fsr4fi_follows: only the number right after a recorded frame's
        Fsr4fiSeq q = {0};
        CHECK(!fsr4fi_follows(&q, 1) && !fsr4fi_follows(&q, 0));
        fsr4fi_step(&q, 1, 1, 0, 0, 7, 37);
        CHECK(fsr4fi_follows(&q, 8) && !fsr4fi_follows(&q, 7) && !fsr4fi_follows(&q, 9) && !fsr4fi_follows(&q, 6));
        fsr4fi_step(&q, 0, 1, 0, 0, 8, 37);   // not recorded
        CHECK(!fsr4fi_follows(&q, 9) && !fsr4fi_follows(&q, 8));
    }
    // ---- the frame rule: the case table, one row each (previous frame -> this frame)
    {
        Fsr4fiSeq s = {0};
        Fsr4fiStep r;
        // none (the first) -> good: recorded with reset, not shown, list 0
        r = fsr4fi_step(&s, 1, 1, 0, 0, 100, 37);
        CHECK(r.record && r.reset && !r.generated && r.list == 0 && r.count == 0);
        // recorded -> good: recorded, shown, the other list
        r = fsr4fi_step(&s, 1, 1, 0, 0, 101, 37);
        CHECK(r.record && !r.reset && r.generated && r.list == 1 && r.count == 1);
        // recorded -> the upscaler restarted: recorded with reset, not shown, the other list
        r = fsr4fi_step(&s, 1, 1, 1, 0, 102, 37);
        CHECK(r.record && r.reset && !r.generated && r.list == 0);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 103, 37);
        CHECK(r.record && r.generated && r.list == 1);
        // recorded -> another size: not recorded, and the lists stay where they were
        r = fsr4fi_step(&s, 1, 0, 0, 0, 104, 37);
        CHECK(!r.record && !r.generated && !r.reset);
        // not recorded -> good: recorded with reset, the other list than the last recorded one
        r = fsr4fi_step(&s, 1, 1, 0, 0, 105, 37);
        CHECK(r.record && r.reset && !r.generated && r.list == 0 && r.count == 4);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 106, 37);
        CHECK(r.generated && r.list == 1);
        // recorded -> the pipelines are not ready: not recorded; then a restart
        r = fsr4fi_step(&s, 0, 1, 0, 0, 107, 37);
        CHECK(!r.record && !r.generated);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 108, 37);
        CHECK(r.record && r.reset && r.list == 0);
        // recorded without a HUD-less picture -> with one, and back: a restart each time, then shown again
        r = fsr4fi_step(&s, 1, 1, 0, 1, 109, 37);
        CHECK(r.record && r.reset && !r.generated && r.list == 1);
        r = fsr4fi_step(&s, 1, 1, 0, 2, 110, 37);     // any non-zero value is "has one"
        CHECK(r.generated && r.list == 0);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 111, 37);
        CHECK(r.record && r.reset && !r.generated);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 112, 37);
        CHECK(r.generated);
        // recorded -> the sequence jumped (a frame was noted and never came here), or went back: a restart
        r = fsr4fi_step(&s, 1, 1, 0, 0, 114, 37);
        CHECK(r.record && r.reset && !r.generated);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 114, 37);
        CHECK(r.record && r.reset);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 113, 37);
        CHECK(r.record && r.reset);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 114, 37);
        CHECK(r.generated);
        // the pictures' format: SDR -> HDR and HDR -> SDR are restarts with their own reason, HDR -> HDR is not
        r = fsr4fi_step(&s, 1, 1, 0, 0, 115, 64);
        CHECK(r.record && r.reset && !r.generated && r.why == FSR4FI_WHY_FORMAT);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 116, 64);
        CHECK(r.generated && r.why == FSR4FI_WHY_MADE);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 117, 37);
        CHECK(r.record && r.reset && r.why == FSR4FI_WHY_FORMAT);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 118, 37);
        CHECK(r.generated);
        // a frame that was not recorded between two formats: the reason is the earlier one in the enum's order
        fsr4fi_step(&s, 0, 1, 0, 0, 119, 37);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 120, 64);
        CHECK(r.reset && r.why == FSR4FI_WHY_FIRST);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 121, 64);
        CHECK(r.generated);
        // the sequence wraps: the frame after the largest number is 0
        s = (Fsr4fiSeq){0};
        fsr4fi_step(&s, 1, 1, 0, 0, UINT64_MAX, 37);
        r = fsr4fi_step(&s, 1, 1, 0, 0, 0, 37);
        CHECK(r.generated);
    }
    // random runs against the reference that looks back over the whole history
    srand(11);
    for (int run = 0; run < 2000; run++) {
        Event e[50];
        Fsr4fiSeq s = {0};
        uint64_t seq = (uint64_t)rand();
        int hud = rand() & 1, bad = 0;
        uint32_t fmt = rand() & 1 ? 37 : 64;
        for (int i = 0; i < 50 && !bad; i++) {
            seq += rand() % 12 ? 1 : (uint64_t)(rand() % 4);   // mostly the next frame; sometimes the same or a jump
            if (rand() % 9 == 0) hud = !hud;
            if (rand() % 9 == 0) fmt = fmt == 37 ? 64 : 37;
            e[i] = (Event){rand() % 10 != 0, rand() % 10 != 0, rand() % 12 == 0, hud, seq, fmt};
            Fsr4fiStep got = fsr4fi_step(&s, e[i].ready, e[i].size_ok, e[i].upscaler_reset, e[i].hudless,
                                         e[i].sequence, e[i].format);
            bad = !same(got, reference(e, i + 1));
        }
        if (bad) { CHECK(!"the frame rule differs from the reference"); break; }
    }
    {   // a frame's operations in parts (fsr4fi_parts), against a walk: every operation is in exactly one part, in
        // order; the cuts are the even ones that fall after the last use of the scene's depth or motion; none of
        // those two is used after the first part. The cases: no such use, one at the start (the recorded plans), in
        // the middle, at the very end, an empty list, more parts wanted than operations, one part wanted.
        static Fsr4fiOp ops[64];
        static Fsr4fiPlan q;
        int start[FSR4FI_MAX_PARTS + 1];
        srand(11);
        for (int run = 0; run < 20000; run++) {
            const int nops = run < 8 ? run : rand() % 61, want = run % 97 == 0 ? 40 : 1 + rand() % 12;
            const int where = rand() % 5;   // 0: no use; 1: the first operation; 2: anywhere; 3: the last; 4: several
            int last = -1;
            memset(ops, 0, sizeof ops);
            for (int i = 0; i < nops; i++) {
                const int scene = where == 1 ? i == 0 : where == 2 ? i == nops / 2 : where == 3 ? i == nops - 1
                                : where == 4 ? rand() % 7 == 0 : 0;
                const uint8_t kind = rand() % 2 ? FSR4FI_HDEPTH : FSR4FI_HMOTION;
                ops[i].op = rand() % 5 == 0 ? FSR4FI_OP_COPY : rand() % 9 == 0 ? FSR4FI_OP_CLEAR : FSR4FI_OP_DISPATCH;
                ops[i].a.kind = ops[i].b.kind = FSR4FI_IMAGE;
                if (ops[i].op == FSR4FI_OP_DISPATCH) {
                    ops[i].nbinds = 1 + rand() % 4;
                    for (int b = 0; b < ops[i].nbinds; b++)
                        ops[i].bind[b].res.kind = b % 2 ? FSR4FI_SCRATCH : FSR4FI_HSCENE;
                    if (scene) ops[i].bind[rand() % ops[i].nbinds].res.kind = kind;
                } else if (scene) {
                    if (ops[i].op == FSR4FI_OP_COPY && rand() % 2) ops[i].b.kind = kind;
                    else ops[i].a.kind = kind;
                }
                if (scene) last = i;
            }
            q.list[0] = NULL, q.nops[0] = 0, q.list[1] = ops, q.nops[1] = nops;
            const int n = fsr4fi_parts(&q, 1, want, start);
            int ok = n >= 1 && n <= FSR4FI_MAX_PARTS && (n <= want || n == 1) && start[0] == 0 && start[n] == nops;
            for (int k = 0; ok && k < n; k++) ok = start[k] < start[k + 1] || nops == 0;
            if (ok && n > 1) ok = start[1] > last;   // the scene's images are read in the first part only
            // the walk: an even cut that leaves the scene's images to the first part is a cut, and nothing else is,
            // but the one cut that takes their place when even cuts fall before it
            const int parts = want > FSR4FI_MAX_PARTS ? FSR4FI_MAX_PARTS : want;
            for (int at = 1; ok && at < nops; at++) {
                int even = 0, moved = 0, is = 0;
                for (int k = 1; k < parts; k++) {
                    const int cut = (int)((long long)k * nops / parts);
                    even |= cut == at && at > last;
                    moved |= cut <= last && at == last + 1;
                }
                for (int k = 1; k < n; k++) is |= start[k] == at;
                ok = is == (even || moved);
            }
            if (!ok) {
                CHECK(!"the parts differ from the walk");
                printf("  run %d: %d operations, %d wanted\n", run, nops, want);
                break;
            }
        }
        // the written plan of this test: the scene's images are bound by one dispatch, and no part after the first
        // names them
        size_t m = plan(-1, NULL);
        CHECK(fsr4fi_plan_parse(text, m, &p, err));
        for (int l = 0; l < 2; l++) {
            const int n = fsr4fi_parts(&p, l, 4, start);
            CHECK(n >= 1 && start[0] == 0 && start[n] == p.nops[l]);
            for (int i = n > 1 ? start[1] : p.nops[l]; i < p.nops[l]; i++)
                for (int b = 0; b < p.list[l][i].nbinds; b++) CHECK(!fsr4fi_res_is_scene(p.list[l][i].bind[b].res));
        }
        fsr4fi_plan_free(&p);
    }
    {   // the pack folder (fsr4fi_pack_path): want, home, executable's folder, cap -> the path, or NULL for 0
        static const struct { const char *want, *home, *exe; size_t cap; const char *path; } rows[] = {
            {"~", "/h", "/e", 64, "/h"},
            {"~/x", "/h", "/e", 64, "/h/x"},
            {"~\\x", "C:\\Users\\u", "/e", 64, "C:\\Users\\u\\x"},   // Windows' separator after ~ expands too
            {"~", NULL, "/e", 64, "~"},                               // no home: the text as written
            {"~", "", "/e", 64, "~"},
            {"~/x", NULL, NULL, 64, "~/x"},
            {"~user/x", "/h", "/e", 64, "~user/x"},                   // another user's folder is not looked up
            {"~x", "/h", "/e", 64, "~x"},
            {"/p/q", "/h", "/e", 64, "/p/q"},                         // a plain path
            {"p/~/q", "/h", "/e", 64, "p/~/q"},
            {"", "/h", "/e", 64, "/e/fsr4fi-pack"},                   // empty: beside the executable
            {NULL, "/h", "/e", 64, "/e/fsr4fi-pack"},
            {"", "/h", NULL, 64, NULL},                               // ... which is not known
            {"", "/h", "", 64, NULL},
            {"~/x", "/h", "/e", 5, "/h/x"},                           // exactly fits: 4 characters and the zero
            {"~/x", "/h", "/e", 4, NULL},                             // one byte too short
            {"", "/h", "/e", 15, "/e/fsr4fi-pack"},
            {"", "/h", "/e", 14, NULL},
            {"/p/q", "/h", "/e", 4, NULL},
            {"/p/q", "/h", "/e", 0, NULL},
        };
        for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++) {
            char out[64] = "unchanged";
            const int ok = fsr4fi_pack_path(rows[i].want, rows[i].home, rows[i].exe, out, rows[i].cap);
            const int good = rows[i].path ? ok && !strcmp(out, rows[i].path) : !ok;
            CHECK(good);
            if (!good)
                printf("  pack path row %zu (\"%s\", cap %zu): %d \"%s\", expected %s\n", i,
                       rows[i].want ? rows[i].want : "(null)", rows[i].cap, ok, ok ? out : "",
                       rows[i].path ? rows[i].path : "0");
        }
    }
    {   // the staging buffers (fsr4fi_stage_next): every (state, recording, dropped), one row each
        enum { W = FSR4FI_STAGE_WAITING, F = FSR4FI_STAGE_IN_FLIGHT, X = FSR4FI_STAGE_FREED };
        static const int rows[][4] = {   // state, recording, dropped -> next
            {W, 0, 0, W}, {W, 0, 1, W},   // nothing recorded: the copy still waits; nothing in flight to drop
            {W, 1, 0, F}, {W, 1, 1, F},   // a frame recorded: the copy goes into it
            {F, 0, 0, F},                 // no frame: the copy may not be done, so the buffers stay
            {F, 0, 1, W},                 // the buffer with the copy was dropped: it waits for the next frame
            {F, 1, 0, X},                 // the next frame: the copy is done, the buffers go
            {F, 1, 1, F},                 // dropped, then a frame in the same step: the copy is recorded anew
            {X, 0, 0, X}, {X, 0, 1, X}, {X, 1, 0, X}, {X, 1, 1, X},   // freed for good
        };
        for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++) {
            const int got = fsr4fi_stage_next(rows[i][0], rows[i][1], rows[i][2]);
            CHECK(got == rows[i][3]);
            if (got != rows[i][3])
                printf("  stage %d, recording %d, dropped %d: %d, expected %d\n", rows[i][0], rows[i][1], rows[i][2],
                       got, rows[i][3]);
        }
        // as vk_fsr4fi_generate runs it (recording, never dropped): the copy is recorded in the first frame only, and
        // the buffers are freed at the second and never touched again
        int state = W, copies = 0, frees = 0;
        for (int frame = 0; frame < 5; frame++) {
            const int next = fsr4fi_stage_next(state, 1, 0);
            copies += state == W, frees += next == X && state == F;
            CHECK(frame == 0 ? next == F : next == X);
            state = next;
        }
        CHECK(copies == 1 && frees == 1);
    }
    printf("fsr4fi plan: %d checks, %d failures, %d written plans read\n", checks, fails, argc - 1);
    return fails != 0;
}
