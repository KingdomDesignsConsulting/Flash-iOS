/* FE-055 / FE-031 — isolated observation only, never a production feature.
 * No token IDs, activations, scores or prompts are emitted. Route IDs remain
 * private workload-derived data. The worker owns stderr and its retention.
 * No GPU synchronization, cache lookups, allocations or arithmetic changes.
 * Logs with a missing END, invalid event or exhausted budget are not evidence.
 */
#define FE055_EVENT_LIMIT 100000ULL
static int fe055_trace_state = -1;
static unsigned long long fe055_events = 0;
static int fe055_truncated = 0, fe055_invalid = 0;
static int fe055_group_base = -1; /* scoped to production-shaped runtime chunk */
static void fe055_end(void) {
    fprintf(stderr, "FE055 END %llu %d %d\n", fe055_events,
            fe055_truncated, fe055_invalid);
    fflush(stderr);
}
static int fe055_enabled(void) {
    if (fe055_trace_state < 0) {
        const char *s = getenv("FLASH_FE055_TRACE");
        fe055_trace_state = s && strcmp(s, "1") == 0;
        if (fe055_trace_state) {
            if (atexit(fe055_end) != 0) { fe055_trace_state = 0; return 0; }
            fprintf(stderr, "FE055 BEGIN 1 %d %d %d\n",
                    NUM_LAYERS, NUM_EXPERTS, NUM_EXPERTS_PER_TOK);
        }
    }
    return fe055_trace_state;
}
static int fe055_event(void) {
    if (!fe055_enabled()) return 0;
    if (fe055_events >= FE055_EVENT_LIMIT) { fe055_truncated = 1; return 0; }
    fe055_events++;
    return 1;
}
static void fe055_route(const char *kind, int layer, int pos,
                        int k, const int *ids) {
    if (!fe055_enabled()) return;
    if (!ids || !g_use_tiered || !g_tiered_manifest ||
        layer < 0 || layer >= NUM_LAYERS || pos < 0 ||
        k != NUM_EXPERTS_PER_TOK || k < 1 || k > MAX_K) {
        fe055_invalid = 1; return;
    }
    for (int i = 0; i < k; i++) {
        int e = ids[i];
        if (e < 0 || e >= NUM_EXPERTS) { fe055_invalid = 1; return; }
        for (int j = 0; j < i; j++)
            if (ids[j] == e) { fe055_invalid = 1; return; }
        if ((TIERED(layer,e).bits != 2 && TIERED(layer,e).bits != 4) ||
            TIERED(layer,e).size == 0) { fe055_invalid = 1; return; }
    }
    if (!fe055_event()) return;
    fprintf(stderr, "FE055 ROUTE %s %d %d %d", kind, layer, pos, k);
    for (int i = 0; i < k; i++) {
        int e = ids[i];
        fprintf(stderr, " %d:%u:%llu", e, (unsigned)TIERED(layer,e).bits,
                (unsigned long long)TIERED(layer,e).size);
    }
    fputc('\n', stderr);
}
