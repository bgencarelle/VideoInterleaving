/* The few libaom calls V8 needs, with plain arguments.
 *
 * A picture is one to three AV1 frames. The first is complete by itself; each
 * later one starts from a picture we hand in (the stage before, enlarged by
 * our own filter), never from anything the coder remembers. Planes are 10 bits
 * in uint16; colour is half the size of brightness (4:2:0) or, with `full`, as
 * large (4:4:4). */
#define AOM_DISABLE_CTRL_TYPECHECKS 1
#include <aom/aom_decoder.h>
#include <aom/aom_encoder.h>
#include <aom/aomcx.h>
#include <aom/aomdx.h>
#include <stdlib.h>
#include <string.h>

enum { BITS = 10, SLOTS = 8 };
typedef struct { aom_codec_ctx_t codec; aom_codec_enc_cfg_t cfg; aom_image_t picture; long pts; } Encoder;

static aom_img_fmt_t format(int full) { return full ? AOM_IMG_FMT_I44416 : AOM_IMG_FMT_I42016; }
static void load(aom_image_t *im, int w, int h, const unsigned short *const planes[3]) {
    for (int p = 0; p < 3; p++) {
        int half = p && im->x_chroma_shift, pw = half ? w / 2 : w, ph = half ? h / 2 : h;
        for (int y = 0; y < ph; y++) memcpy(im->planes[p] + (size_t)y * im->stride[p], planes[p] + (size_t)y * pw, 2 * (size_t)pw);
    }
}

/* usage: 0 good, 1 real time, 2 all intra. tune: 0 plain error, 1 structure */
void *v8_enc_open(int w, int h, int full, int speed, int usage, int tune) {
    Encoder *e = calloc(1, sizeof *e);
    if (!e) return 0;
    aom_codec_iface_t *av1 = aom_codec_av1_cx();
    aom_codec_enc_cfg_t *g = &e->cfg;
    if (aom_codec_enc_config_default(av1, g, usage)) { free(e); return 0; }
    g->g_w = g->g_forced_max_frame_width = w;
    g->g_h = g->g_forced_max_frame_height = h;
    g->g_threads = 1;
    g->g_lag_in_frames = 0;
    g->rc_end_usage = AOM_Q;
    g->rc_min_quantizer = 0;
    g->rc_max_quantizer = 63;
    g->g_timebase.num = 1;
    g->g_timebase.den = 12;
    g->g_bit_depth = g->g_input_bit_depth = BITS;
    g->g_profile = full ? 1 : 0;
    g->kf_mode = AOM_KF_DISABLED;
    if (aom_codec_enc_init(&e->codec, av1, g, AOM_CODEC_USE_HIGHBITDEPTH)) { free(e); return 0; }
    if (!aom_img_alloc(&e->picture, format(full), w, h, 16)) { aom_codec_destroy(&e->codec); free(e); return 0; }
    e->picture.bit_depth = BITS;
    const int settings[][2] = {
        {AOME_SET_CPUUSED, speed}, {AV1E_SET_ENABLE_ORDER_HINT, 0}, {AV1E_SET_ENABLE_CDEF, 1},
        {AV1E_SET_ENABLE_RESTORATION, 0}, {AV1E_SET_DELTAQ_MODE, 0}, {AV1E_SET_TUNE_CONTENT, AOM_CONTENT_DEFAULT},
        {AOME_SET_TUNING, tune}, {AV1E_SET_ENABLE_GLOBAL_MOTION, 0}, {AV1E_SET_ENABLE_WARPED_MOTION, 0},
        {AV1E_SET_ENABLE_OBMC, 0}, {AV1E_SET_ENABLE_TPL_MODEL, 0}, {AOME_SET_ENABLEAUTOALTREF, 0},
        {AV1E_SET_GF_CBR_BOOST_PCT, 0}, {AV1E_SET_ENABLE_PALETTE, 0}, {AV1E_SET_ENABLE_INTRABC, 0}};
    for (size_t i = 0; i < sizeof settings / sizeof *settings; i++) aom_codec_control(&e->codec, settings[i][0], settings[i][1]);
    /* Searches that take time and gain next to nothing at these sizes. None of this changes the AV1 header. */
    const int first[][2] = {{AV1E_SET_ENABLE_RECT_PARTITIONS, 0}};
    const int later[][2] = {{AV1E_SET_ENABLE_ANGLE_DELTA, 0}, {AV1E_SET_COEFF_COST_UPD_FREQ, 3},
                            {AV1E_SET_MODE_COST_UPD_FREQ, 3}, {AV1E_SET_MV_COST_UPD_FREQ, 3}};
    if (usage == 1) for (size_t i = 0; i < sizeof later / sizeof *later; i++) aom_codec_control(&e->codec, later[i][0], later[i][1]);
    else for (size_t i = 0; i < sizeof first / sizeof *first; i++) aom_codec_control(&e->codec, first[i][0], first[i][1]);
    return e;
}

void v8_enc_close(Encoder *e) {
    if (!e) return;
    aom_img_free(&e->picture);
    aom_codec_destroy(&e->codec);
    free(e);
}

/* kind: 0 complete by itself, 1 set up the coder, 2 starts from the picture given to v8_enc_reference.
 * Returns bytes written, or -1. */
int v8_enc_frame(Encoder *e, const unsigned short *y, const unsigned short *u, const unsigned short *v, int q, int kind,
                 unsigned char *out, int room) {
    if ((int)e->cfg.rc_min_quantizer != q || (int)e->cfg.rc_max_quantizer != q) {
        e->cfg.rc_min_quantizer = e->cfg.rc_max_quantizer = q;
        if (aom_codec_enc_config_set(&e->codec, &e->cfg)) return -1;
    }
    aom_codec_control(&e->codec, AOME_SET_CQ_LEVEL, q);
    const unsigned short *planes[3] = {y, u, v};
    load(&e->picture, e->cfg.g_w, e->cfg.g_h, planes);
    aom_enc_frame_flags_t flags = 0;
    if (kind == 0) flags = AOM_EFLAG_FORCE_KF;
    if (kind == 2)
        flags = AOM_EFLAG_ERROR_RESILIENT | AOM_EFLAG_NO_REF_LAST2 | AOM_EFLAG_NO_REF_LAST3 | AOM_EFLAG_NO_REF_GF |
                AOM_EFLAG_NO_REF_ARF | AOM_EFLAG_NO_REF_BWD | AOM_EFLAG_NO_REF_ARF2 | AOM_EFLAG_NO_UPD_LAST |
                AOM_EFLAG_NO_UPD_GF | AOM_EFLAG_NO_UPD_ARF | AOM_EFLAG_NO_UPD_ENTROPY;
    if (aom_codec_encode(&e->codec, &e->picture, e->pts++, 1, flags)) return -1;
    int n = 0;
    aom_codec_iter_t it = 0;
    const aom_codec_cx_pkt_t *k;
    while ((k = aom_codec_get_cx_data(&e->codec, &it)))
        if (k->kind == AOM_CODEC_CX_FRAME_PKT) {
            if (n + (int)k->data.frame.sz > room) return -1;
            memcpy(out + n, k->data.frame.buf, k->data.frame.sz);
            n += (int)k->data.frame.sz;
        }
    return n;
}

/* Put our picture in every slot the coder might look at. */
static int reference(aom_codec_ctx_t *codec, int w, int h, int full, const unsigned short *y, const unsigned short *u, const unsigned short *v) {
    const unsigned short *planes[3] = {y, u, v};
    av1_ref_frame_t r;
    memset(&r, 0, sizeof r);
    if (!aom_img_alloc(&r.img, format(full), w, h, 16)) return -1;
    r.img.bit_depth = BITS;
    load(&r.img, w, h, planes);
    int bad = 0;
    for (r.idx = 0; r.idx < SLOTS; r.idx++) bad |= aom_codec_control(codec, AV1_SET_REFERENCE, &r);
    aom_img_free(&r.img);
    return bad ? -1 : 0;
}
int v8_enc_reference(Encoder *e, const unsigned short *y, const unsigned short *u, const unsigned short *v) {
    return reference(&e->codec, e->cfg.g_w, e->cfg.g_h, e->cfg.g_profile, y, u, v);
}

void *v8_dec_open(void) {
    aom_codec_ctx_t *c = calloc(1, sizeof *c);
    aom_codec_dec_cfg_t cfg = {1, 0, 0, 1};
    if (c && aom_codec_dec_init(c, aom_codec_av1_dx(), &cfg, 0)) { free(c); c = 0; }
    return c;
}
void v8_dec_close(aom_codec_ctx_t *c) {
    if (c) { aom_codec_destroy(c); free(c); }
}
int v8_dec_reference(aom_codec_ctx_t *c, int w, int h, int full, const unsigned short *y, const unsigned short *u, const unsigned short *v) {
    return reference(c, w, h, full, y, u, v);
}

/* One frame in, planes out one after the other. 0, or -1 when it does not decode to w x h. */
int v8_dec_frame(aom_codec_ctx_t *c, const unsigned char *data, int n, int w, int h, int full, unsigned short *out) {
    if (aom_codec_decode(c, data, n, 0)) return -1;
    aom_codec_iter_t it = 0;
    aom_image_t *im, *last = 0;
    while ((im = aom_codec_get_frame(c, &it))) last = im;
    if (!last || (int)last->d_w != w || (int)last->d_h != h || last->bit_depth != BITS ||
        !(last->fmt & AOM_IMG_FMT_HIGHBITDEPTH) || last->x_chroma_shift != !full || last->y_chroma_shift != !full || last->monochrome) return -1;
    for (int p = 0; p < 3; p++) {
        int half = p && !full, pw = half ? w / 2 : w, ph = half ? h / 2 : h;
        for (int y = 0; y < ph; y++, out += pw) memcpy(out, last->planes[p] + (size_t)y * last->stride[p], 2 * (size_t)pw);
    }
    return 0;
}
