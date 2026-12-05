// GPU breadcrumbs for a lost device (vk.h vk_crumb). VK_AMD_buffer_marker writes a 32-bit code into a buffer from
// the command stream: at TOP_OF_PIPE once the command processor reaches the marker, at BOTTOM_OF_PIPE once every
// command before it has finished. Each crumb writes both, into two words of one host-coherent buffer, so after a
// device loss word 0 names the newest point the GPU reached and word 1 the newest point it had finished: the hang lies
// between them. A code is the crumb kind in the top 4 bits and its number in the low 28. The markers cost two small
// writes per crumb, and crumbs mark submissions, upload batches, ASTC chunks and presents, not draws.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"

static PFN_vkCmdWriteBufferMarkerAMD write_marker;
static PFN_vkCmdInsertDebugUtilsLabelEXT label_fn;   // DKB_VK_LABELS=1, see vk_crumb_label
static VkBuffer buf;
static VmaAllocation alloc;
static volatile uint32_t *words;   // 0 and 1: the newest crumb reached and finished; 2 and 3: the same for VK_CRUMB_BIND

// DKB_CRUMB_BIND=1: ring of the newest pipeline binds, indexed by bind number & (BIND_RING - 1). Recording runs a frame
// or more ahead of the GPU, hence the size. Written by recording threads without a lock; a slot's seq holds the bind
// number plus BIND_VALID (bind number 0 occurs at the 28-bit wrap), so a slot being rewritten is skipped by the report.
enum { BIND_RING = 1 << 16, BIND_VALID = 1 << 28 };
static int bind_on;
static uint32_t bind_n;
static struct { uint32_t seq; VkPipeline pipe; uint64_t stage[3]; } bind_ring[BIND_RING];

// NVIDIA (VK_NV_device_diagnostic_checkpoints, DKB_GPU_CHECKPOINTS=1): every pipeline bind sets a checkpoint whose marker
// is the VkPipeline; after a device loss the queue reports the checkpoints the GPU reached. The registry maps a pipeline
// to the NVN 2 names of its stages (what the bind site knows), filled at bind time, so the report names the shaders.
static PFN_vkCmdSetCheckpointNV set_cp;
static PFN_vkGetQueueCheckpointDataNV get_cp;
static PFN_vkGetQueueCheckpointData2NV get_cp2;
// Handles cannot be reused while the registry is read, only because bound pipelines live until vk_pipeline_shutdown.
// When programs share one VkPipeline the last bind wins. Work after the last bind (clear, ASTC, FSR, copies) is
// attributed to that pipeline.
enum { CP_SLOTS = 8192, CP_PROBES = 64 };   // ponytail: open addressing, a full table drops new pipelines; enlarge if the report shows "unknown"
static struct { VkPipeline pipe; uint64_t stage[3]; } cp_reg[CP_SLOTS];   // vertex, geometry, fragment (or compute, 0, 0)
static PlatMutex cp_lock = PLAT_MUTEX_INIT;
static volatile uint32_t cp_tag_n;   // next tag slot, see vk_checkpoint_tag

// High bits of a Fibonacci multiply (pointers have constant low bits), as find_stage in vk_exec_draw.c.
static uint32_t cp_slot(const void *p) { return (uint32_t)(((uint64_t)(uintptr_t)p * 0x9E3779B97F4A7C15ull) >> 51); }

// Device address bindings (VK_EXT_device_address_binding_report, with the checkpoints on): the driver reports every
// range of GPU virtual addresses it binds or unbinds to a debug utils messenger, tens of thousands of events in a long
// run. A ring of the newest events loses the mapping of a long-lived allocation, so the bound ranges are kept as a live
// set (open addressing keyed by base address, linear probing, backward-shift delete: a bind inserts, an unbind removes)
// and only the newest AB_UNBINDS unbinds are kept, to name a range freed before a fault (use after free). The callback
// runs on driver threads, so one spinlock guards both; the device-lost report only try-locks it.
enum { AB_LIVE = 1 << 17, AB_UNBINDS = 8192 };
typedef struct { uint64_t seq, base, size, handle; uint32_t flags, type; } AbEvent;   // seq 0 marks a free slot
static AbEvent ab_live[AB_LIVE];
static AbEvent ab_unb[AB_UNBINDS];
static uint64_t ab_n, ab_nlive, ab_dropped, ab_nunb;   // events seen, live entries, binds not stored, unbinds seen
static volatile int ab_lock;
static VkDebugUtilsMessengerEXT ab_messenger;

static uint32_t ab_home(uint64_t base) { return (uint32_t)((base * 0x9E3779B97F4A7C15ull) >> 47); }   // 17 bits
static void ab_acquire(void) { while (__atomic_exchange_n(&ab_lock, 1, __ATOMIC_ACQUIRE)) { } }
static void ab_release(void) { __atomic_store_n(&ab_lock, 0, __ATOMIC_RELEASE); }

// Caller holds the lock.
static void ab_bind(const AbEvent *e) {
    if (ab_nlive >= AB_LIVE - 1) { ab_dropped++; return; }   // keep one slot free so probes terminate
    uint32_t i = ab_home(e->base);
    while (ab_live[i].seq) i = (i + 1) & (AB_LIVE - 1);
    ab_live[i] = *e;
    ab_nlive++;
}

static void ab_unbind(const AbEvent *e) {
    uint32_t i = ab_home(e->base), hit = AB_LIVE;
    for (; ab_live[i].seq; i = (i + 1) & (AB_LIVE - 1)) {
        if (ab_live[i].base != e->base) continue;
        if (ab_live[i].handle == e->handle) { hit = i; break; }
        if (hit == AB_LIVE) hit = i;   // same base, other handle: take it if nothing matches better
    }
    if (hit != AB_LIVE) {
        // Backward-shift delete: pull later entries of the probe run into the hole when their home allows it.
        uint32_t j = hit;
        for (;;) {
            j = (j + 1) & (AB_LIVE - 1);
            if (!ab_live[j].seq) break;
            uint32_t h = ab_home(ab_live[j].base);
            if (((j - h) & (AB_LIVE - 1)) >= ((j - hit) & (AB_LIVE - 1))) ab_live[hit] = ab_live[j], hit = j;
        }
        memset(&ab_live[hit], 0, sizeof ab_live[hit]);
        ab_nlive--;
    }
    ab_unb[ab_nunb++ % AB_UNBINDS] = *e;   // kept even if the bind was never seen or was dropped
}

static VKAPI_ATTR VkBool32 VKAPI_CALL ab_callback(VkDebugUtilsMessageSeverityFlagBitsEXT sev,
                                                  VkDebugUtilsMessageTypeFlagsEXT type,
                                                  const VkDebugUtilsMessengerCallbackDataEXT *d, void *user) {
    (void)sev, (void)type, (void)user;
    for (const VkBaseInStructure *s = d->pNext; s; s = s->pNext) {
        if (s->sType != VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT) continue;
        const VkDeviceAddressBindingCallbackDataEXT *b = (const void *)s;
        AbEvent e = {.base = b->baseAddress, .size = b->size, .flags = b->flags,
                     .type = d->objectCount ? (uint32_t)d->pObjects[0].objectType : 0,
                     .handle = d->objectCount ? d->pObjects[0].objectHandle : 0};
        ab_acquire();
        e.seq = ++ab_n;
        if (b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT) ab_unbind(&e);
        else ab_bind(&e);
        ab_release();
    }
    return VK_FALSE;
}

static const char *ab_object(uint32_t t) {
    return t == VK_OBJECT_TYPE_DEVICE_MEMORY ? "memory" : t == VK_OBJECT_TYPE_BUFFER ? "buffer" : t == VK_OBJECT_TYPE_IMAGE ? "image" : "object";
}

static void ab_print(const char *why, const AbEvent *e, uint64_t a) {
    rt_log("vk: address binding #%llu %s: %#llx..%#llx (%llu bytes) %s %#llx%s, address is %#llx %s the start", (unsigned long long)e->seq, why,
           (unsigned long long)e->base, (unsigned long long)(e->base + e->size), (unsigned long long)e->size,
           ab_object(e->type), (unsigned long long)e->handle,
           e->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT ? " (driver internal)" : "",
           (unsigned long long)(a >= e->base ? a - e->base : e->base - a), a >= e->base ? "past" : "before");
}

void vk_crumbs_report_address(uint64_t a) {
    if (!ab_messenger) return;
    // The device is lost, but a driver thread may still hold the lock (or have died holding it): spin briefly, then read
    // without it. An unlocked read can show a torn entry, never crash: the tables are static.
    int locked = 0;
    for (uint32_t spin = 0; spin < 200000 && !locked; spin++) locked = !__atomic_exchange_n(&ab_lock, 1, __ATOMIC_ACQUIRE);
    uint64_t total = ab_n;
    rt_log("vk: address %#llx: %llu binding events seen, %llu live ranges, %llu binds dropped (live set full)%s",
           (unsigned long long)a, (unsigned long long)total, (unsigned long long)ab_nlive,
           (unsigned long long)ab_dropped, locked ? "" : "; lock busy, reading the tables without it (best effort)");
    uint32_t shown = 0;
    const AbEvent *below = NULL, *above = NULL;
    for (uint32_t i = 0; i < AB_LIVE; i++) {
        const AbEvent *e = &ab_live[i];
        if (!e->seq) continue;
        if (a >= e->base && a - e->base < e->size) {
            if (shown++ < 16) ab_print("is live and contains the address", e, a);
        } else if (e->base + e->size <= a) {
            if (!below || e->base + e->size > below->base + below->size) below = e;
        } else if (e->base > a && (!above || e->base < above->base)) {
            above = e;
        }
    }
    if (shown > 16) rt_log("vk: address %#llx: %u more live ranges contain it", (unsigned long long)a, shown - 16);
    if (!shown) {
        rt_log("vk: address %#llx: no live range contains it", (unsigned long long)a);
        if (below) ab_print("nearest live range below", below, a);
        if (above) ab_print("nearest live range above", above, a);
    }
    uint64_t nunb = ab_nunb, first = nunb > AB_UNBINDS ? nunb - AB_UNBINDS : 0;
    uint32_t freed = 0;
    for (uint64_t k = nunb; k > first && freed < 8; k--) {   // newest first
        const AbEvent *e = &ab_unb[(k - 1) % AB_UNBINDS];
        if (!e->seq || a < e->base || a - e->base >= e->size) continue;
        freed++;
        rt_log("vk: address %#llx: UNBOUND before the fault, %llu binding events ago:", (unsigned long long)a,
               (unsigned long long)(total - e->seq));
        ab_print("(unbind)", e, a);
    }
    if (!freed) rt_log("vk: address %#llx: no recent unbind (last %u kept) contains it", (unsigned long long)a, AB_UNBINDS);
    if (locked) ab_release();
}

void vk_crumbs_init(VkCtx *c) {
    if (c->has_address_binding_report) {
        PFN_vkCreateDebugUtilsMessengerEXT f =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(c->instance, "vkCreateDebugUtilsMessengerEXT");
        VkDebugUtilsMessengerCreateInfoEXT mi = {
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT,
            .pfnUserCallback = ab_callback};
        if (f && f(c->instance, &mi, NULL, &ab_messenger) == VK_SUCCESS)
            rt_log("vk: device address bindings recorded (VK_EXT_device_address_binding_report)");
        else rt_log("vk: device address binding report unavailable");
    } else if (c->has_nv_checkpoints) {
        rt_log("vk: device address binding report not available (VK_EXT_device_address_binding_report): fault addresses stay unmapped");
    }
    if (c->has_nv_checkpoints) {
        set_cp = (PFN_vkCmdSetCheckpointNV)vkGetDeviceProcAddr(c->device, "vkCmdSetCheckpointNV");
        get_cp = (PFN_vkGetQueueCheckpointDataNV)vkGetDeviceProcAddr(c->device, "vkGetQueueCheckpointDataNV");
        get_cp2 = (PFN_vkGetQueueCheckpointData2NV)vkGetDeviceProcAddr(c->device, "vkGetQueueCheckpointData2NV");
        if (!set_cp || !(get_cp || get_cp2)) set_cp = NULL;
        rt_log(set_cp ? "vk: GPU checkpoints on (VK_NV_device_diagnostic_checkpoints)" : "vk: GPU checkpoints unavailable");
    }
    if (c->debug_utils && cfg_get("DKB_VK_LABELS") && !strcmp(cfg_get("DKB_VK_LABELS"), "1")) {
        label_fn = (PFN_vkCmdInsertDebugUtilsLabelEXT)vkGetInstanceProcAddr(c->instance, "vkCmdInsertDebugUtilsLabelEXT");
        rt_log(label_fn ? "vk: every draw and dispatch labelled with its NVN 2 stages (DKB_VK_LABELS=1)"
                        : "vk: DKB_VK_LABELS=1: vkCmdInsertDebugUtilsLabelEXT unavailable");
    }
    if (!c->has_buffer_marker) return;
    write_marker = (PFN_vkCmdWriteBufferMarkerAMD)vkGetDeviceProcAddr(c->device, "vkCmdWriteBufferMarkerAMD");
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 32,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    VmaAllocationInfo info;
    if (!write_marker || vmaCreateBuffer(c->vma, &bi, &ai, &buf, &alloc, &info) != VK_SUCCESS) {
        rt_log("vk: GPU breadcrumbs unavailable");
        write_marker = NULL;
        return;
    }
    words = info.pMappedData;
    words[0] = words[1] = words[2] = words[3] = 0;
    const char *bind = cfg_get("DKB_CRUMB_BIND");
    bind_on = bind && !strcmp(bind, "1");
    rt_log("vk: GPU breadcrumbs on (VK_AMD_buffer_marker)%s", bind_on ? ", pipeline binds marked (DKB_CRUMB_BIND=1)" : "");
}

// isa_dump state (below), reset on release.
static uint32_t pipes;
static uint64_t written;
static PFN_vkGetPipelineExecutablePropertiesKHR get_props;
static PFN_vkGetPipelineExecutableStatisticsKHR get_stats;
static PFN_vkGetPipelineExecutableInternalRepresentationsKHR get_irs;

void vk_crumbs_release(void) {
    VkCtx *c = vk_ctx();
    if (ab_messenger && c) {
        PFN_vkDestroyDebugUtilsMessengerEXT f =
            (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(c->instance, "vkDestroyDebugUtilsMessengerEXT");
        if (f) f(c->instance, ab_messenger, NULL);
    }
    ab_messenger = VK_NULL_HANDLE;
    ab_acquire();
    ab_n = ab_nlive = ab_dropped = ab_nunb = 0;
    memset(ab_live, 0, sizeof ab_live);
    memset(ab_unb, 0, sizeof ab_unb);
    ab_release();
    cp_tag_n = 0;
    if (buf && c) vmaDestroyBuffer(c->vma, buf, alloc);
    buf = VK_NULL_HANDLE, alloc = NULL, words = NULL, write_marker = NULL;
    bind_on = 0, bind_n = 0;
    memset(bind_ring, 0, sizeof bind_ring);
    set_cp = NULL, get_cp = NULL, get_cp2 = NULL;
    get_props = NULL, get_stats = NULL, get_irs = NULL, pipes = 0, written = 0;
    plat_mutex_lock(&cp_lock);
    memset(cp_reg, 0, sizeof cp_reg);
    plat_mutex_unlock(&cp_lock);
}

int vk_checkpoints_on(void) { return set_cp != NULL; }

void vk_checkpoint(VkCommandBuffer cb, const void *marker) {
    if (set_cp && cb) set_cp(cb, marker);
}

VkPipelineCreateFlags vk_pipeline_capture_flags(void) {
    VkCtx *c = vk_ctx();
    return c && c->has_pipeline_exec_info && set_cp
               ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR
               : 0;
}

// DKB_GPU_CHECKPOINTS=1 with VK_KHR_pipeline_executable_properties: one log line per executable of a pipeline (its
// statistics, which include the compiled binary size on NVIDIA) and its internal representations (the driver's ISA text
// or binary) saved next to dkb.log, so a faulting shader binary of a known size and code offset can be matched to the
// NVN 2 stages that built it. The files hold code derived from the game: local only, ignored by git.
enum { ISA_MAX_PIPES = 4096, ISA_MAX_BYTES = 512u << 20 };

static void isa_dump(VkPipeline p, uint64_t vs, uint64_t gs, uint64_t fs) {
    VkCtx *c = vk_ctx();
    if (!c || !c->has_pipeline_exec_info || __atomic_fetch_add(&pipes, 1, __ATOMIC_RELAXED) >= ISA_MAX_PIPES) return;
    plat_mutex_lock(&cp_lock);   // the entry points load once, the byte budget is shared
    if (!get_irs) {
        get_props = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(c->device, "vkGetPipelineExecutablePropertiesKHR");
        get_stats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(c->device, "vkGetPipelineExecutableStatisticsKHR");
        get_irs = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(
            c->device, "vkGetPipelineExecutableInternalRepresentationsKHR");
    }
    plat_mutex_unlock(&cp_lock);
    if (!get_props || !get_stats || !get_irs) return;
    uint32_t ne = 0;
    VkPipelineInfoKHR pinfo = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p};
    if (get_props(c->device, &pinfo, &ne, NULL) != VK_SUCCESS || !ne) return;
    VkPipelineExecutablePropertiesKHR *pr = calloc(ne, sizeof *pr);
    if (!pr) return;
    for (uint32_t i = 0; i < ne; i++) pr[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    get_props(c->device, &pinfo, &ne, pr);
    const char *lp = rt_log_path();
    const char *cut = lp ? strrchr(lp, '/') : NULL;
    for (uint32_t i = 0; i < ne; i++) {
        VkPipelineExecutableInfoKHR ei = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = p, .executableIndex = i};
        const char *stage = pr[i].stages & VK_SHADER_STAGE_VERTEX_BIT ? "vertex" : pr[i].stages & VK_SHADER_STAGE_FRAGMENT_BIT ? "fragment"
                          : pr[i].stages & VK_SHADER_STAGE_GEOMETRY_BIT ? "geometry" : "other";
        char line[2048];
        int n = snprintf(line, sizeof line, "vk: pipeline %p (NVN 2 stages %016llx %016llx %016llx) executable %u %s \"%s\" \"%s\":", (void *)p,
                         (unsigned long long)vs, (unsigned long long)gs, (unsigned long long)fs, i, stage, pr[i].name, pr[i].description);
        uint32_t ns = 0;
        VkPipelineExecutableStatisticKHR *st = NULL;
        if (get_stats(c->device, &ei, &ns, NULL) == VK_SUCCESS && ns && (st = calloc(ns, sizeof *st))) {
            for (uint32_t j = 0; j < ns; j++) st[j].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            get_stats(c->device, &ei, &ns, st);
            for (uint32_t j = 0; j < ns && n > 0 && (size_t)n < sizeof line; j++) {
                const VkPipelineExecutableStatisticValueKHR *v = &st[j].value;
                switch (st[j].format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: n += snprintf(line + n, sizeof line - n, " %s=%u", st[j].name, v->b32); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: n += snprintf(line + n, sizeof line - n, " %s=%lld", st[j].name, (long long)v->i64); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: n += snprintf(line + n, sizeof line - n, " %s=%llu", st[j].name, (unsigned long long)v->u64); break;
                default: n += snprintf(line + n, sizeof line - n, " %s=%g", st[j].name, v->f64); break;
                }
            }
            free(st);
        }
        rt_log("%s", line);
        uint32_t nr = 0;
        if (get_irs(c->device, &ei, &nr, NULL) != VK_SUCCESS || !nr) continue;
        VkPipelineExecutableInternalRepresentationKHR *ir = calloc(nr, sizeof *ir);
        if (!ir) continue;
        for (uint32_t j = 0; j < nr; j++) ir[j].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        if (get_irs(c->device, &ei, &nr, ir) == VK_SUCCESS) {   // sizes only: pData is NULL
            for (uint32_t j = 0; j < nr; j++) {
                size_t sz = ir[j].dataSize;
                if (!sz || __atomic_fetch_add(&written, sz, __ATOMIC_RELAXED) + sz > ISA_MAX_BYTES) {   // reserve before malloc
                    if (sz) __atomic_fetch_sub(&written, sz, __ATOMIC_RELAXED);
                    rt_log("vk: pipeline %p executable %u representation \"%s\" (%zu bytes) not saved (budget)", (void *)p, i, ir[j].name, sz);
                    continue;
                }
                if (!(ir[j].pData = malloc(sz))) __atomic_fetch_sub(&written, sz, __ATOMIC_RELAXED);
            }
            get_irs(c->device, &ei, &nr, ir);   // fills the buffers just allocated
            {
                for (uint32_t j = 0; j < nr; j++) {
                    if (!ir[j].pData) continue;
                    char path[PLAT_PATH_MAX * 3 + 96], suffix[24] = "";
                    if (i || j) snprintf(suffix, sizeof suffix, "-%u-%u", i, j);
                    if (cut) snprintf(path, sizeof path, "%.*s/dkb-isa-%llx-%s%s.%s", (int)(cut - lp), lp, (unsigned long long)(uintptr_t)p, stage,
                                      suffix, ir[j].isText ? "txt" : "bin");
                    if (cut && plat_file_write_atomic(path, ir[j].pData, ir[j].dataSize)) {
                        rt_log("vk: pipeline %p executable %u representation \"%s\" saved: %s (%zu bytes)", (void *)p, i, ir[j].name, path, ir[j].dataSize);
                    } else __atomic_fetch_sub(&written, ir[j].dataSize, __ATOMIC_RELAXED), rt_log("vk: pipeline %p executable %u representation \"%s\": cannot save", (void *)p, i, ir[j].name);
                }
            }
            for (uint32_t j = 0; j < nr; j++) free(ir[j].pData);
        }
        free(ir);
    }
    free(pr);
}

void vk_checkpoint_note(VkPipeline p, uint64_t a, uint64_t b, uint64_t c) {
    if (!set_cp || !p) return;
    plat_mutex_lock(&cp_lock);
    uint32_t i = cp_slot(p);
    int n = 0;
    while (n < CP_PROBES && cp_reg[i].pipe && cp_reg[i].pipe != p) n++, i = (i + 1) % CP_SLOTS;
    int fresh = n < CP_PROBES && !cp_reg[i].pipe;
    if (n < CP_PROBES) cp_reg[i].pipe = p, cp_reg[i].stage[0] = a, cp_reg[i].stage[1] = b, cp_reg[i].stage[2] = c;
    plat_mutex_unlock(&cp_lock);
    if (fresh) isa_dump(p, a, b, c);   // first bind of this pipeline: its stage names are known now
}

// Non-pipeline checkpoints (dispatch, copies, blits, clears; vk_rec.c): the marker points into this ring and names the
// command, plus the compute pipeline last bound on the recording thread for a dispatch. The ring wraps: a checkpoint
// older than CP_TAGS tags would read a newer tag, far more than the frames in flight hold.
enum { CP_TAGS = 1 << 16 };
static struct { const char *kind; VkPipeline compute; } cp_tags[CP_TAGS];

static _Thread_local VkPipeline cp_compute;

// The last-bound pipeline is per recording thread, not per command buffer, so a dispatch may carry the pipeline another
// buffer bound last on that thread (diagnostic only).
void vk_checkpoint_compute(VkPipeline p) { cp_compute = p; }

const void *vk_checkpoint_tag(const char *kind) {
    if (!set_cp) return NULL;
    uint32_t i = __atomic_fetch_add(&cp_tag_n, 1, __ATOMIC_RELAXED) % CP_TAGS;
    cp_tags[i].kind = kind;
    cp_tags[i].compute = !strncmp(kind, "dispatch", 8) ? cp_compute : VK_NULL_HANDLE;
    return &cp_tags[i];
}

static void pipeline_name(const void *m, char *o, size_t size);

static void checkpoint_name(const void *m, char *o, size_t size) {
    if ((const char *)m >= (const char *)cp_tags && (const char *)m < (const char *)(cp_tags + CP_TAGS)) {
        int n = snprintf(o, size, "%s", ((const typeof(cp_tags[0]) *)m)->kind);
        if (((const typeof(cp_tags[0]) *)m)->compute && n > 0 && (size_t)n < size) {
            snprintf(o + n, size - (size_t)n, ", last bound compute ");
            n = (int)strlen(o);
            pipeline_name(((const typeof(cp_tags[0]) *)m)->compute, o + n, size - (size_t)n);
        }
        return;
    }
    pipeline_name(m, o, size);
}

static void pipeline_name(const void *m, char *o, size_t size) {
    snprintf(o, size, "marker %p, pipeline not registered", m);
    plat_mutex_lock(&cp_lock);
    uint32_t i = cp_slot(m);
    for (int n = 0; n < CP_PROBES && cp_reg[i].pipe; n++, i = (i + 1) % CP_SLOTS)
        if ((const void *)cp_reg[i].pipe == m) {
            snprintf(o, size, "pipeline %p, NVN 2 stages %016llx %016llx %016llx (vertex or compute, geometry, fragment)", m,
                     (unsigned long long)cp_reg[i].stage[0], (unsigned long long)cp_reg[i].stage[1],
                     (unsigned long long)cp_reg[i].stage[2]);
            break;
        }
    plat_mutex_unlock(&cp_lock);
}

static void checkpoints_report(void) {
    VkCheckpointData2NV d2[16];
    VkCheckpointDataNV d1[16];
    uint32_t n = 16;
    VkCtx *c = vk_ctx();
    if (!c) return;
    VkQueue q = c->gfx_queue;
    if (get_cp2) {
        for (int i = 0; i < 16; i++) d2[i] = (VkCheckpointData2NV){.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_2_NV};
        get_cp2(q, &n, d2);
    } else {
        for (int i = 0; i < 16; i++) d1[i] = (VkCheckpointDataNV){.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV};
        get_cp(q, &n, d1);
    }
    rt_log("vk: GPU checkpoints: %u reported on the graphics queue", n);
    for (uint32_t i = 0; i < n && i < 16; i++) {
        char name[256];
        const void *m = get_cp2 ? d2[i].pCheckpointMarker : d1[i].pCheckpointMarker;
        checkpoint_name(m, name, sizeof name);
        unsigned long long st = get_cp2 ? (unsigned long long)d2[i].stage : (unsigned long long)d1[i].stage;
        if (st == 0x1) rt_log("vk: GPU checkpoint %u: stage TOP_OF_PIPE, %s", i, name);
        else if (st == 0x2000) rt_log("vk: GPU checkpoint %u: stage BOTTOM_OF_PIPE, %s", i, name);
        else rt_log("vk: GPU checkpoint %u: stage %#llx, %s", i, st, name);
    }
}

void vk_crumb(VkCommandBuffer cb, int kind, uint64_t n) {
    if (!write_marker || !cb) return;
    uint32_t code = (uint32_t)kind << 28 | (uint32_t)(n & 0x0fffffff);
    VkDeviceSize at = kind == VK_CRUMB_BIND ? 8 : 0;   // binds have their own words so they do not hide the submit crumbs
    write_marker(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buf, at, code);
    write_marker(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, buf, at + 4, code);
}

int vk_crumb_bind_on(void) { return bind_on; }

uint32_t vk_crumb_bind_note(VkPipeline p, uint64_t vs, uint64_t gs, uint64_t fs) {
    if (!bind_on) return 0;
    uint32_t seq = __atomic_add_fetch(&bind_n, 1, __ATOMIC_RELAXED) & 0x0fffffff;   // the crumb's 28 bits; 2^28 is a multiple of BIND_RING
    uint32_t i = seq & (BIND_RING - 1);
    __atomic_store_n(&bind_ring[i].seq, 0, __ATOMIC_RELAXED);
    bind_ring[i].pipe = p, bind_ring[i].stage[0] = vs, bind_ring[i].stage[1] = gs, bind_ring[i].stage[2] = fs;
    __atomic_store_n(&bind_ring[i].seq, seq | BIND_VALID, __ATOMIC_RELEASE);
    return seq;
}

static void describe(uint32_t code, char *o, size_t size) {
    static const char *const kinds[] = {"nothing", "the start of a part of submission", "the end of submission",
                                        "the start of upload batch", "the end of upload batch",
                                        "ASTC decode chunk", "the start of present",
                                        "the end of present", "pipeline bind"};
    unsigned k = code >> 28;
    if (!code) snprintf(o, size, "nothing yet");
    else if (k < sizeof kinds / sizeof *kinds) snprintf(o, size, "%s %u", kinds[k], code & 0x0fffffff);
    else snprintf(o, size, "unknown code %#x", code);
}


// DKB_CRUMB_FILL=1, for drivers without VK_AMD_buffer_marker (MoltenVK): each dispatch is preceded, right after the full
// barrier it gets anyway, by a vkCmdFillBuffer of its number into a host-coherent word. The barrier makes the fill wait
// for all earlier work, so after a device loss the word names the newest dispatch whose predecessors had all finished:
// the fault or hang is in that dispatch or in the work after it. The ring maps the number to the NVN 2 compute stage.
// Diagnostic only: each fill is a transfer command between two compute ones.
enum { FILL_RING = 1 << 16 };
// A ring entry for a render pass rather than a dispatch (vk_crumb_fill_pass): no stage hash has these top 16 bits.
#define CRUMB_PASS 0xc7a5000000000000ull
#define CRUMB_PASS_MASK 0xffff000000000000ull
static int fill_on = -1;
static VkBuffer fill_buf;
static VmaAllocation fill_alloc;
static volatile uint32_t *fill_word;
static uint32_t fill_n;
static struct { uint32_t seq; uint64_t cs, frame; } fill_ring[FILL_RING];
// DKB_CRUMB_SPLIT (vk_exec_draw.c crumb_split): the vertex and fragment stages of the one draw of the newest pass.
static struct { uint32_t seq; uint64_t vs, fs; } fill_draw[FILL_RING];
static uint32_t fill_last_pass;

// DKB_CRUMB_FILL=<hex>[,<hex>...]: the fill goes only before dispatches of the listed compute stages (bisecting which
// dispatch needs its work kept apart). Every mode counts the dispatches of each stage from present 6000 to 7000 and
// logs the counts at 7000 (DKB_CRUMB_FILL=census counts without filling).
enum { FILL_LIST = 64, CENSUS = 1024 };
static uint64_t fill_list[FILL_LIST];
static int fill_nlist, fill_census_only;
static struct { uint64_t cs; uint32_t n; } census[CENSUS];
static int census_done;

static void census_note(uint64_t cs, uint64_t frame) {
    if (frame < 6000 || census_done) return;
    if (frame >= 7000) {
        census_done = 1;
        uint32_t last = __atomic_load_n(&fill_n, __ATOMIC_RELAXED);
        for (uint32_t s = last > 60 ? last - 60 : 1; s <= last; s++)
            rt_log("vk: dispatch order at present 7000: %u stage %016llx frame %llu", s,
                   (unsigned long long)fill_ring[s & (FILL_RING - 1)].cs, (unsigned long long)fill_ring[s & (FILL_RING - 1)].frame);
        for (int i = 0; i < CENSUS; i++)
            if (census[i].n) rt_log("vk: dispatch census, presents 6000-7000: stage %016llx %u", (unsigned long long)census[i].cs, census[i].n);
        return;
    }
    uint32_t h = (uint32_t)(cs * 0x9e3779b97f4a7c15ull >> 54);
    for (int k = 0; k < CENSUS; k++, h = (h + 1) % CENSUS)
        if (census[h].cs == cs || !census[h].n) { census[h].cs = cs, census[h].n++; return; }
}

static void fill_init(void) {
    const char *e = cfg_get("DKB_CRUMB_FILL");
    fill_on = e && *e && strcmp(e, "0");
    if (!fill_on) return;
    fill_census_only = !strcmp(e, "census");
    if (strcmp(e, "1") && !fill_census_only)
        for (const char *q = e; *q && fill_nlist < FILL_LIST;) {
            char *end;
            fill_list[fill_nlist++] = strtoull(q, &end, 16);
            q = *end == ',' ? end + 1 : end + (*end != 0);
            if (end == q) break;
        }
    VkCtx *c = vk_ctx();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 16, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    VmaAllocationInfo info;
    if (!c || vmaCreateBuffer(c->vma, &bi, &ai, &fill_buf, &fill_alloc, &info) != VK_SUCCESS) {
        rt_log("vk: dispatch fill breadcrumbs unavailable");
        fill_on = 0;
        return;
    }
    fill_word = info.pMappedData;
    *fill_word = 0;
    rt_log("vk: dispatch fill breadcrumbs on (DKB_CRUMB_FILL=%s, %d stages listed)", e, fill_nlist);
}

int vk_crumb_fill(uint64_t cs, uint64_t frame, VkBuffer *b, uint32_t *code) {
    if (fill_on < 0) fill_init();
    if (!fill_on) return 0;
    // Every dispatch gets a number and a ring slot, filled or not, so the report and the census show the order.
    uint32_t seq = __atomic_add_fetch(&fill_n, 1, __ATOMIC_RELAXED);
    uint32_t i = seq & (FILL_RING - 1);
    __atomic_store_n(&fill_ring[i].seq, 0, __ATOMIC_RELAXED);
    fill_ring[i].cs = cs, fill_ring[i].frame = frame;
    __atomic_store_n(&fill_ring[i].seq, seq, __ATOMIC_RELEASE);
    census_note(cs, frame);
    if (fill_census_only) return 0;
    if (fill_nlist) {
        int hit = 0;
        for (int k = 0; k < fill_nlist && !hit; k++) hit = fill_list[k] == cs;
        if (!hit) return 0;
    }
    *b = fill_buf, *code = seq;
    return 1;
}

// DKB_CRUMB_FILL=1 alone: a render pass gets a number in the same ring, tagged CRUMB_PASS with its size and first
// colour format, so a hang in the draws between two dispatches is pinned to one pass. The caller fills after a full
// barrier, outside the pass (vk_exec.c vk_exec_pass_begin).
int vk_crumb_fill_pass(uint32_t w, uint32_t h, uint32_t ncolor, uint32_t format, uint64_t frame, VkBuffer *b, uint32_t *code) {
    if (fill_on < 0) fill_init();
    if (!fill_on || fill_nlist || fill_census_only) return 0;
    uint32_t seq = __atomic_add_fetch(&fill_n, 1, __ATOMIC_RELAXED), i = seq & (FILL_RING - 1);
    __atomic_store_n(&fill_ring[i].seq, 0, __ATOMIC_RELAXED);
    fill_ring[i].cs = CRUMB_PASS | (uint64_t)(w & 0x3fff) << 32 | (uint64_t)(h & 0x3fff) << 18 | (uint64_t)(ncolor & 15) << 14 |
                      (format & 0x3fff);
    fill_ring[i].frame = frame;
    __atomic_store_n(&fill_ring[i].seq, seq, __ATOMIC_RELEASE);
    __atomic_store_n(&fill_last_pass, seq, __ATOMIC_RELAXED);
    *b = fill_buf, *code = seq;
    return 1;
}


void vk_crumb_note_draw(uint64_t vs, uint64_t fs) {
    uint32_t seq = __atomic_load_n(&fill_last_pass, __ATOMIC_RELAXED), i = seq & (FILL_RING - 1);
    if (!seq) return;
    fill_draw[i].vs = vs, fill_draw[i].fs = fs;
    __atomic_store_n(&fill_draw[i].seq, seq, __ATOMIC_RELEASE);
}

static void fill_name(uint32_t seq, uint64_t cs, char *o, size_t n) {
    uint32_t i = seq & (FILL_RING - 1);
    if ((cs & CRUMB_PASS_MASK) != CRUMB_PASS) { snprintf(o, n, "NVN 2 compute stage %016llx", (unsigned long long)cs); return; }
    int k = snprintf(o, n, "render pass %llux%llu, %llu colour targets, first format %llu", (unsigned long long)(cs >> 32 & 0x3fff),
                     (unsigned long long)(cs >> 18 & 0x3fff), (unsigned long long)(cs >> 14 & 15), (unsigned long long)(cs & 0x3fff));
    if (k > 0 && (size_t)k < n && __atomic_load_n(&fill_draw[i].seq, __ATOMIC_ACQUIRE) == seq)
        snprintf(o + k, n - (size_t)k, ", its draw vs %016llx fs %016llx", (unsigned long long)fill_draw[i].vs,
                 (unsigned long long)fill_draw[i].fs);
}

static void fill_report(void) {
    if (fill_on != 1 || !fill_word) return;
    uint32_t at = *fill_word, last = __atomic_load_n(&fill_n, __ATOMIC_RELAXED);
    rt_log("vk: dispatch fill breadcrumbs: all work before crumb %u had finished; %u crumbs recorded (dispatches, and render passes with DKB_CRUMB_FILL=1)", at, last);
    for (uint32_t k = 0; k < 6; k++) {
        uint32_t s = at + k - 2, i = s & (FILL_RING - 1);
        if (!s || __atomic_load_n(&fill_ring[i].seq, __ATOMIC_ACQUIRE) != s) continue;
        char name[160];
        fill_name(s, fill_ring[i].cs, name, sizeof name);
        rt_log("vk: crumb %u%s: %s, frame %llu", s, s == at ? " (the one reached)" : "", name, (unsigned long long)fill_ring[i].frame);
    }
}

// Every indirect draw whose arguments live in imported guest memory (their GPU address is their host address): the
// argument address and the draw's stages, in a ring of the newest IND_RING. After a device loss the report reads the
// arguments back from host memory, as they are now: an argument block with a huge index or instance count keeps the
// GPU drawing past the watchdog. The game may have written the next frame's arguments meanwhile.
#define IND_RING 8192
static struct { uint64_t addr, vs, fs; } ind_ring[IND_RING];
static uint32_t ind_n;
void vk_crumb_note_ind(uint64_t addr, uint64_t vs, uint64_t fs) {
    uint32_t i = __atomic_fetch_add(&ind_n, 1, __ATOMIC_RELAXED) & (IND_RING - 1);
    ind_ring[i].addr = addr, ind_ring[i].vs = vs, ind_ring[i].fs = fs;
}
static void ind_report(void) {
    uint32_t n = __atomic_load_n(&ind_n, __ATOMIC_RELAXED), have = n < IND_RING ? n : IND_RING, read = 0;
    enum { TOP = 8 };
    struct { uint64_t work; uint32_t i, w[5]; } top[TOP] = {{0}};
    uint64_t total = 0;
    for (uint32_t k = 0; k < have; k++) {
        uint32_t i = (n - 1 - k) & (IND_RING - 1), w[5];
        if (!ind_ring[i].addr || !plat_mem_readable(ind_ring[i].addr, sizeof w)) continue;
        memcpy(w, (const void *)(uintptr_t)ind_ring[i].addr, sizeof w);
        uint64_t work = (uint64_t)w[0] * w[1];
        read++, total += work;
        int dup = 0;   // one line per address: a chunk drawn every frame is in the ring once a frame
        for (int t = 0; t < TOP && top[t].work && !dup; t++) dup = ind_ring[top[t].i].addr == ind_ring[i].addr;
        if (dup) continue;
        int j = TOP - 1;
        if (work <= top[j].work) continue;
        for (; j > 0 && top[j - 1].work < work; j--) top[j] = top[j - 1];
        top[j].work = work, top[j].i = i, memcpy(top[j].w, w, sizeof w);
    }
    rt_log("vk: indirect draws: %u recorded, the newest %u read back: %llu indices x instances in all", n, read,
           (unsigned long long)total);
    for (int j = 0; j < TOP && top[j].work; j++)
        rt_log("vk: indirect draw at %#llx (stages %016llx/%016llx): count %u, instances %u, first index %u, vertex offset %d, "
               "first instance %u", (unsigned long long)ind_ring[top[j].i].addr, (unsigned long long)ind_ring[top[j].i].vs,
               (unsigned long long)ind_ring[top[j].i].fs, top[j].w[0], top[j].w[1], top[j].w[2], (int)top[j].w[3], top[j].w[4]);
}

// DKB_DRAW_CRUMBS=1: see vk.h and spirv_draw_crumb.c. The buffer holds 16 words: vertex start and end, fragment start
// and end (0..3; with listed fragment stages, words 16 + 2i and 17 + 2i are the start and end of the i-th), and the
// bounds probe's words for the vertex (8..11) and fragment stages (12..15): the newest draw
// that read a storage buffer past its length, the highest element index + 1, the length, and a count of invocations. The ring maps a draw number to the draw's NVN 2 stages, work (vertices x instances, 0 for an indirect one)
// and present count. Recording runs ahead of the GPU, so the numbers the GPU reached are looked up in it after the loss.
enum { DC_RING = 1 << 16, DC_BYTES = 384 };   // 96 words: 48 + 2i and 49 + 2i count the i-th listed stage's invocations
static int dc_on = -1;
static VkBuffer dc_buf;
static VmaAllocation dc_alloc;
static volatile uint32_t *dc_words;
static uint32_t dc_n;
static struct { uint32_t seq, pass, same, dirty, alias, write; uint64_t vs, fs, work, frame; } dc_ring[DC_RING];
enum { PC_RING = 4096 };
static uint32_t pc_n;
static struct {
    uint32_t id, w, h, ncolor, fmt[9];
    uint64_t frame, img[9], addr[9];
    const char *end_at, *end_fn;   // the vk_exec_pass_end call that ended the pass, NULL while open or ended elsewhere
    uint32_t draws, fb_same, fb_unwritten, fb_alias, fb_self;   // draws; sampling an attachment (same image); of those, before any
                                                       // write of it in the pass (no restart); through an alias
    uint64_t same_fs, alias_fs;                        // the fragment stage of the first such draw
} pc_ring[PC_RING];

uint32_t vk_draw_crumb_pass(uint64_t frame, uint32_t w, uint32_t h, uint32_t ncolor, const uint64_t img[9],
                            const uint64_t addr[9], const uint32_t fmt[9]) {
    uint32_t id = __atomic_add_fetch(&pc_n, 1, __ATOMIC_RELAXED), i = id & (PC_RING - 1);
    __atomic_store_n(&pc_ring[i].id, 0, __ATOMIC_RELAXED);
    pc_ring[i].frame = frame, pc_ring[i].w = w, pc_ring[i].h = h, pc_ring[i].ncolor = ncolor;
    memcpy(pc_ring[i].img, img, sizeof pc_ring[i].img);
    memcpy(pc_ring[i].addr, addr, sizeof pc_ring[i].addr);
    memcpy(pc_ring[i].fmt, fmt, sizeof pc_ring[i].fmt);
    pc_ring[i].draws = pc_ring[i].fb_same = pc_ring[i].fb_unwritten = pc_ring[i].fb_alias = pc_ring[i].fb_self = 0;
    pc_ring[i].same_fs = pc_ring[i].alias_fs = 0;
    pc_ring[i].end_at = pc_ring[i].end_fn = NULL;
    __atomic_store_n(&pc_ring[i].id, id, __ATOMIC_RELEASE);
    return id;
}

void vk_draw_crumb_pass_end(uint32_t id, const char *at, const char *fn) {
    uint32_t i = id & (PC_RING - 1);
    if (__atomic_load_n(&pc_ring[i].id, __ATOMIC_ACQUIRE) != id) return;
    pc_ring[i].end_fn = fn;
    __atomic_store_n(&pc_ring[i].end_at, at, __ATOMIC_RELEASE);
}

enum { DC_FS_MAX = 16 };
static uint64_t dc_fs[DC_FS_MAX];   // DKB_DRAW_CRUMBS=vs,fs=...: the fragment stage origins that also get breadcrumbs
static int dc_fs_n;
static int dc_hsr;                  // the fragment stages are DKB_MVK_HSR_FS's, with dormant writes alone

static void parse_fs(const char *f) {
    while (f && *f && dc_fs_n < DC_FS_MAX) {
        char *end;
        uint64_t o = strtoull(f, &end, 16);
        if (end == f) break;
        dc_fs[dc_fs_n++] = o;
        f = *end == ',' ? end + 1 : NULL;
    }
}

// DKB_MVK_HSR_FS: on MoltenVK, the fragment stages that get a storage write which never runs, so that the GPU leaves
// them out of its hidden surface removal. The two default ones (NVN 2 origins 2eaba66b60637835, df63aaf56e53812a) are
// the same alpha-tested shader with an ordered-dither discard, in two variants. They hung the GPU in 9 of 9 long runs on
// an M-series Mac within 15 minutes of play, and macOS named them each time ("Caused GPU Hang Error"); with the
// write in them (dormant, every draw pushes 0 so it never executes) 4 runs of 19 minutes had no hang. A fragment
// stage that may write memory runs at its own pace instead of after the GPU's visibility pass, so the write, though
// never taken, changes how the stage is scheduled. Unset: those two on MoltenVK, none elsewhere; 0: none; a comma
// list of hex origins: these. DKB_DRAW_CRUMBS takes precedence.
static void hsr_fs(void) {
    const char *e = cfg_get("DKB_MVK_HSR_FS");
    if (e && !strcmp(e, "0")) return;
    if (!e || !*e) {
        if (!vk_caps.moltenvk) return;
        e = "2eaba66b60637835,df63aaf56e53812a";
    }
    parse_fs(e);
    if (!dc_fs_n) return;
    dc_hsr = 1;
    rt_log("vk: %d fragment stages carry a storage write that never runs, out of the GPU's hidden surface removal "
           "(DKB_MVK_HSR_FS=%s; a GPU hang workaround on Apple GPUs)", dc_fs_n, e);
}

int vk_draw_crumbs_on(void) {
    static int lock;   // the first calls come from several replay threads at once
    if (__atomic_load_n(&dc_on, __ATOMIC_ACQUIRE) < 0) {
        while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE)) { }
        if (dc_on >= 0) { __atomic_store_n(&lock, 0, __ATOMIC_RELEASE); return dc_on; }
        const char *e = cfg_get("DKB_DRAW_CRUMBS");
        // vs: the vertex stages alone. A fragment stage that writes memory loses the GPU's hidden surface removal on
        // Apple GPUs: with both stages the game ran at 14-17 fps instead of 41-46 (l99 against l97), and the device loss
        // did not come. vs,fs=<origin>[,<origin>]: the vertex stages and the fragment stages of those NVN 2 origins
        // (hex, as the report prints them), so only their draws pay for the writes. fs=<origin>[,<origin>]: the listed
        // fragment stages alone, no vertex stage (3), to tell whether a write in those stages is what changes a run.
        int on = !e || !*e || !strcmp(e, "0") ? 0 : !strncmp(e, "vs", 2) ? 2 : !strncmp(e, "fs=", 3) ? 3 : 1;
        const char *f = on >= 2 ? strstr(e, "fs=") : NULL;
        parse_fs(f ? f + 3 : NULL);
        if (!e || !*e) {   // no breadcrumbs asked for: the hidden surface removal workaround alone
            hsr_fs();
            if (dc_hsr) on = 3;
        } else if (on) rt_log("vk: draw breadcrumbs on (DKB_DRAW_CRUMBS=%s): %s record the draw number they reached", e,
                       on == 1 ? "the vertex and fragment stages" : on == 3 ? "the listed fragment stages alone"
                       : dc_fs_n ? "the vertex stages and the listed fragment stages" : "the vertex stages");
        __atomic_store_n(&dc_on, on, __ATOMIC_RELEASE);
        __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
    }
    return dc_on;
}

int vk_draw_crumb_census(void) {
    return vk_draw_crumbs_on() && !dc_hsr;
}

int vk_draw_crumb_dormant(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("DKB_CRUMB_DORMANT");
        on = (e && *e && strcmp(e, "0")) || (vk_draw_crumbs_on() && dc_hsr) ? 1 : 0;
        if (on && !dc_hsr) rt_log("vk: draw breadcrumbs dormant (DKB_CRUMB_DORMANT): the stages keep their breadcrumb writes, "
                                  "which never run (every draw pushes 0)");
    }
    return on;
}

int vk_draw_crumb_fs(uint64_t origin) {
    int on = vk_draw_crumbs_on();
    if (on == 1) return 1;
    for (int i = 0; on >= 2 && origin && i < dc_fs_n; i++)
        if (dc_fs[i] == origin) return 2 + i;   // its own words, 16 + 2i (spirv_draw_crumb.c)
    return 0;
}

VkDescriptorBufferInfo vk_draw_crumb_info(void) {
    if (!dc_buf) {   // first use, from a replay thread: one creation under a spin flag
        static int lock;
        while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE)) { }
        if (!dc_buf) {
            VkCtx *c = vk_ctx();
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = DC_BYTES,
                                     .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                          .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                          .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
            VmaAllocationInfo info;
            VkBuffer b = VK_NULL_HANDLE;
            if (!c || vmaCreateBuffer(c->vma, &bi, &ai, &b, &dc_alloc, &info) != VK_SUCCESS) rt_fatal("vk: draw breadcrumb buffer creation failed");
            dc_words = info.pMappedData;
            memset((void *)dc_words, 0, DC_BYTES);
            __atomic_store_n(&dc_buf, b, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
    }
    return (VkDescriptorBufferInfo){dc_buf, 0, DC_BYTES};
}

static void dc_line(const char *what, uint32_t s);

// The bounds probe's words (spirv_draw_crumb.c), logged when the count of a stage changed since the last call: at the
// report after a loss and every 65536 draws, so reads past a storage buffer show up whether or not the device is lost.
static void oob_report(const char *when) {
    static uint32_t seen[2];
    for (int k = 0; k < 2 && dc_words; k++) {
        const volatile uint32_t *o = dc_words + 8 + 4 * k;
        uint32_t seq = o[0], idx = o[1], len = o[2], cnt = o[3];
        if (cnt == seen[k]) continue;
        seen[k] = cnt;
        rt_log("vk: bounds probe (%s): %s stages read a storage buffer past its length in %u invocations so far; highest "
               "element %u of a length %u (the newest length compared), newest such draw %u", when,
               k ? "fragment" : "vertex", cnt, idx - 1, len, seq);
        dc_line(k ? "fragment read past a storage buffer" : "vertex read past a storage buffer", seq);
    }
}

uint32_t vk_draw_crumb_note(uint64_t vs, uint64_t fs, uint64_t work, uint64_t frame, uint32_t pass, uint32_t same,
                            uint32_t dirty, uint32_t alias, uint32_t write) {
    uint32_t seq = __atomic_add_fetch(&dc_n, 1, __ATOMIC_RELAXED), i = seq & (DC_RING - 1);
    __atomic_store_n(&dc_ring[i].seq, 0, __ATOMIC_RELAXED);
    dc_ring[i].vs = vs, dc_ring[i].fs = fs, dc_ring[i].work = work, dc_ring[i].frame = frame;
    dc_ring[i].pass = pass, dc_ring[i].same = same, dc_ring[i].dirty = dirty, dc_ring[i].alias = alias, dc_ring[i].write = write;
    uint32_t p = pass & (PC_RING - 1);   // the pass's counts (slices of a parallel pass add from several threads)
    if (pass && __atomic_load_n(&pc_ring[p].id, __ATOMIC_ACQUIRE) == pass) {
        __atomic_add_fetch(&pc_ring[p].draws, 1, __ATOMIC_RELAXED);
        if (same) {
            __atomic_add_fetch(&pc_ring[p].fb_same, 1, __ATOMIC_RELAXED);
            if (same & ~dirty) __atomic_add_fetch(&pc_ring[p].fb_unwritten, 1, __ATOMIC_RELAXED);
            if (same & write) __atomic_add_fetch(&pc_ring[p].fb_self, 1, __ATOMIC_RELAXED);
            if (!pc_ring[p].same_fs) pc_ring[p].same_fs = fs;
        }
        if (alias) {
            __atomic_add_fetch(&pc_ring[p].fb_alias, 1, __ATOMIC_RELAXED);
            if (!pc_ring[p].alias_fs) pc_ring[p].alias_fs = fs;
        }
    }
    __atomic_store_n(&dc_ring[i].seq, seq, __ATOMIC_RELEASE);
    if (!(seq & 0xffff)) oob_report("running");
    return seq;
}

static void dc_line(const char *what, uint32_t s) {
    uint32_t i = s & (DC_RING - 1);
    if (!s) { rt_log("vk: draw crumb %s: none", what); return; }
    if (__atomic_load_n(&dc_ring[i].seq, __ATOMIC_ACQUIRE) != s) { rt_log("vk: draw crumb %s: draw %u (out of the ring)", what, s); return; }
    rt_log("vk: draw crumb %s: draw %u, vs %016llx fs %016llx, work %llu, present %llu, pass %u, samples attachments "
           "%#x (written before %#x), aliases %#x, writes %#x", what, s, (unsigned long long)dc_ring[i].vs,
           (unsigned long long)dc_ring[i].fs, (unsigned long long)dc_ring[i].work, (unsigned long long)dc_ring[i].frame,
           dc_ring[i].pass, dc_ring[i].same, dc_ring[i].dirty, dc_ring[i].alias, dc_ring[i].write);
}

// The passes of the newest two presents: size, attachments and the feedback counts, so the pass Metal reports as hung
// (matched by its draw count) shows what it renders to and whether its draws sample it.
static void pass_report(uint64_t newest) {
    uint32_t last = __atomic_load_n(&pc_n, __ATOMIC_RELAXED), from = last > 400 ? last - 400 : 1;
    // The call sites that ended the listed passes, with how many of those passes held a single draw or none.
    enum { ENDS = 32 };
    struct { const char *at, *fn; uint32_t n, small; } ends[ENDS];
    int ne = 0;
    for (uint32_t id = from; id <= last; id++) {
        uint32_t i = id & (PC_RING - 1);
        if (__atomic_load_n(&pc_ring[i].id, __ATOMIC_ACQUIRE) != id || pc_ring[i].frame + 1 < newest) continue;
        char at[600];
        int k = 0;
        for (int s = 0; s < 9 && k < (int)sizeof at - 80; s++) {
            if (!pc_ring[i].img[s] || (s < 8 && (uint32_t)s >= pc_ring[i].ncolor)) continue;
            k += snprintf(at + k, sizeof at - (size_t)k, " %s%d %#llx@%#llx f%u", s == 8 ? "d" : "c", s == 8 ? 0 : s,
                          (unsigned long long)pc_ring[i].img[s], (unsigned long long)pc_ring[i].addr[s], pc_ring[i].fmt[s]);
        }
        if (!k) snprintf(at, sizeof at, " none");
        const char *end_at = __atomic_load_n(&pc_ring[i].end_at, __ATOMIC_ACQUIRE), *end_fn = pc_ring[i].end_fn;
        rt_log("vk: pass %u present %llu %ux%u: %u draws, %u sample an attachment (%u before it was written in the pass, %u "
               "that they write themselves), "
               "%u sample an alias of one (first fs %016llx, alias fs %016llx); ended by %s%s%s%s; attachments%s", id,
               (unsigned long long)pc_ring[i].frame, pc_ring[i].w, pc_ring[i].h, pc_ring[i].draws, pc_ring[i].fb_same,
               pc_ring[i].fb_unwritten, pc_ring[i].fb_self, pc_ring[i].fb_alias, (unsigned long long)pc_ring[i].same_fs,
               (unsigned long long)pc_ring[i].alias_fs, end_fn ? end_fn : end_at ? "" : "nothing yet (open, or ended "
               "without vk_exec_pass_end)", end_at ? " (" : "", end_at ? end_at : "", end_at ? ")" : "", at);
        // The draws of the pass that sample one of its attachments, at most 8, from the newest numbers back.
        uint32_t shown = 0, top = __atomic_load_n(&dc_n, __ATOMIC_RELAXED);
        for (uint32_t s = top, k2 = 0; pc_ring[i].fb_same && s && k2 < DC_RING && shown < 8; s--, k2++) {
            uint32_t d = s & (DC_RING - 1);
            if (dc_ring[d].seq != s || dc_ring[d].pass != id || !dc_ring[d].same) continue;
            dc_line("sampling its pass's attachment", s);
            shown++;
        }
        int e = 0;
        while (e < ne && ends[e].at != end_at) e++;
        if (e == ne && ne < ENDS) ends[ne].at = end_at, ends[ne].fn = end_fn, ends[ne].n = ends[ne].small = 0, ne++;
        if (e < ne) ends[e].n++, ends[e].small += pc_ring[i].draws <= 1;
    }
    for (int e = 0; e < ne; e++)
        rt_log("vk: passes ended by %s (%s): %u, %u of them with one draw or none", ends[e].fn ? ends[e].fn : "nothing",
               ends[e].at ? ends[e].at : "still open or ended elsewhere", ends[e].n, ends[e].small);
}

static void draw_crumb_report(void) {
    if (dc_on <= 0 || !dc_words) return;
    uint32_t v0 = dc_words[0], v1 = dc_words[1], f0 = dc_words[2], f1 = dc_words[3], last = __atomic_load_n(&dc_n, __ATOMIC_RELAXED);
    rt_log("vk: draw breadcrumbs: %u draws numbered; vertex work started up to draw %u and finished up to %u, fragment work "
           "started up to %u and finished up to %u", last, v0, v1, f0, f1);
    dc_line("vertex started", v0);
    dc_line("vertex finished", v1);
    dc_line("fragment started", f0);
    dc_line("fragment finished", f1);
    // The draws between the oldest finished and the newest started, at most 24 of them: the hang is in one of these.
    // With the fragment stages of listed origins alone (vs,fs=), their words skip the other draws: the range is the
    // vertex one, and the listed draws are judged on their own.
    uint32_t lo = dc_on >= 2 ? v1 : v1 < f1 ? v1 : f1, hi = dc_on >= 2 ? v0 : v0 > f0 ? v0 : f0;
    for (int i = 0; dc_on >= 2 && i < dc_fs_n; i++) {   // each listed fragment stage on its own words
        uint32_t s0 = dc_words[16 + 2 * i], s1 = dc_words[17 + 2 * i];
        rt_log("vk: draw breadcrumbs: fs %016llx: its newest draw %s its fragment work (started %u, finished %u)",
               (unsigned long long)dc_fs[i], !s0 ? "never started" : s0 == s1 ? "finished" : "did not finish", s0, s1);
        uint32_t n0 = dc_words[48 + 2 * i], n1 = dc_words[49 + 2 * i];   // invocation counts (spirv_draw_crumb.c)
        rt_log("vk: draw breadcrumbs: fs %016llx: %u invocations started and %u left main (mod 2^32): %u %s", (unsigned long long)dc_fs[i],
               n0, n1, n0 - n1, n0 == n1 ? "running: none of its invocations was in flight at the loss"
                                         : "in flight at the loss: started and never left the stage");
        if (s0 != s1) dc_line("fragment started, not finished", s0), dc_line("fragment finished", s1);
    }
    if (lo && hi > lo) {
        uint32_t from = hi - lo > 24 ? hi - 24 : lo;
        for (uint32_t s = from; s <= hi; s++) {
            char what[48];
            snprintf(what, sizeof what, "in flight%s%s", s > v1 && s <= v0 ? " (vertex)" : "", s > f1 && s <= f0 ? " (fragment)" : "");
            dc_line(what, s);
        }
    }
    dc_line("newest recorded", last);
    uint32_t li = last & (DC_RING - 1);
    if (last && __atomic_load_n(&dc_ring[li].seq, __ATOMIC_ACQUIRE) == last) pass_report(dc_ring[li].frame);
    oob_report("after the loss");
}

// DKB_TEX_DUMP (vk_exec_draw.c tex_dump): the newest lines of every listed draw, by a serial its debug label carries.
// Here rather than in vk_exec_draw.c, which is built twice (the helper threads' copy), so both copies share one serial
// and one ring. A slot is filled under a spin flag of its own; the report after a loss skips a slot being written.
enum { TD_RING = 512, TD_LINE = 4096 };
static struct { uint32_t id, busy, pass, frame; uint64_t fs; char line[TD_LINE]; } td_ring[TD_RING];
static uint32_t td_serial;

uint32_t vk_tex_dump_put(uint64_t fs, uint32_t pass, uint32_t frame, const char *line) {
    uint32_t id = __atomic_add_fetch(&td_serial, 1, __ATOMIC_RELAXED);
    __typeof__(td_ring[0]) *r = &td_ring[id & (TD_RING - 1)];
    while (__atomic_exchange_n(&r->busy, 1, __ATOMIC_ACQUIRE)) { }
    r->id = id, r->fs = fs, r->pass = pass, r->frame = frame;
    snprintf(r->line, sizeof r->line, "%s", line);
    __atomic_store_n(&r->busy, 0, __ATOMIC_RELEASE);
    return id;
}

// After a device loss: the newest 96 lines, oldest first, so the serial in the faulted encoder's label ("#n") can be
// looked up here.
void vk_tex_dump_report(void) {
    uint32_t top = __atomic_load_n(&td_serial, __ATOMIC_RELAXED);
    if (!top) return;
    rt_log("vk: tex dump ring: the newest listed draws up to #%u, for the serial in the faulted encoder's label", top);
    for (uint32_t id = top > 96 ? top - 95 : 1; id <= top; id++) {
        __typeof__(td_ring[0]) *r = &td_ring[id & (TD_RING - 1)];
        if (__atomic_exchange_n(&r->busy, 1, __ATOMIC_ACQUIRE)) continue;
        if (r->id == id)
            rt_log("vk: tex dump #%u fs %016llx (pass %u, frame %u):%s", id, (unsigned long long)r->fs, r->pass, r->frame, r->line);
        __atomic_store_n(&r->busy, 0, __ATOMIC_RELEASE);
    }
}

void vk_crumbs_report(void) {
    ind_report();
    fill_report();
    draw_crumb_report();
    vk_tex_dump_report();
    vk_sync_pass_report();
    if (set_cp) checkpoints_report();
    if (!words) return;
    char reached[96], finished[96];
    describe(words[0], reached, sizeof reached);
    describe(words[1], finished, sizeof finished);
    rt_log("vk: GPU breadcrumbs: the GPU last reached %s; everything before %s had finished", reached, finished);
    if (!bind_on) return;
    describe(words[2], reached, sizeof reached);
    describe(words[3], finished, sizeof finished);
    rt_log("vk: GPU bind breadcrumbs: the GPU last reached %s; everything before %s had finished", reached, finished);
    // Recording runs ahead of the GPU, so the binds in question are looked up by number: the one reached, the one
    // finished, and the 3 before each. A slot another bind has reused since is skipped.
    uint32_t reach = words[2] & 0x0fffffff, fin = words[3] & 0x0fffffff;
    (void)__atomic_load_n(&bind_n, __ATOMIC_RELAXED);
    for (int w = 0; w < 2; w++) {
        uint32_t at = w ? fin : reach;
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t s = (at - k) & 0x0fffffff, i = s & (BIND_RING - 1);
            if (__atomic_load_n(&bind_ring[i].seq, __ATOMIC_ACQUIRE) != (s | BIND_VALID)) continue;
            rt_log("vk: %s bind %u: pipeline %p, NVN 2 stages %016llx %016llx %016llx (vertex or compute, geometry, fragment)",
                   k ? (w ? "before finished" : "before reached") : (w ? "finished" : "reached"), s, (void *)bind_ring[i].pipe,
                   (unsigned long long)bind_ring[i].stage[0], (unsigned long long)bind_ring[i].stage[1],
                   (unsigned long long)bind_ring[i].stage[2]);
        }
    }
}

// DKB_VK_LABELS=1 (diagnostic): a debug label after each draw or dispatch, naming the NVN 2 origins of its stages
// and its work ("d <vs>/<fs> <vertices x instances>", "c <cs> <groups>", "di" and "ci" for indirect ones). MoltenVK turns a label into a debug signpost of the current Metal encoder, and with
// MVK_CONFIG_DEBUG=1 it asks Metal for each encoder's execution status and logs, for a command buffer that failed, every
// encoder's state with its signposts (MoltenVK MVKQueue.mm, the MTLCommandBufferEncoderInfoErrorKey listing). That names
// the encoder that hung without relying on the fill breadcrumbs, whose buffer fill Metal may run beside an earlier
// encoder that shares no resource with it.
int vk_crumb_label_on(void) { return label_fn != NULL; }
void vk_crumb_label(VkCommandBuffer cb, int kind, uint64_t a, uint64_t b, uint64_t work, uint32_t id) {
    if (!label_fn) return;
    char name[96];   // work: vertices x instances, or groups; 0 for an indirect one. id: DKB_TEX_DUMP's serial
    if (kind >= 2) snprintf(name, sizeof name, "c%s %016llx %llu", kind == 3 ? "i" : "", (unsigned long long)a, (unsigned long long)work);
    else if (id) snprintf(name, sizeof name, "d%s %016llx/%016llx %llu #%u", kind == 1 ? "i" : "", (unsigned long long)a,
                          (unsigned long long)b, (unsigned long long)work, id);
    else snprintf(name, sizeof name, "d%s %016llx/%016llx %llu", kind == 1 ? "i" : "", (unsigned long long)a, (unsigned long long)b,
                  (unsigned long long)work);
    VkDebugUtilsLabelEXT l = {.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT, .pLabelName = name};
    label_fn(cb, &l);
}
