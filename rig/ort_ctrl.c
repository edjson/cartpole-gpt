/* ort_ctrl.c - the cartpole transformer controller on the ONNX Runtime C API,
   for the Simulink S-function sfun_ort_ctrl (build_ort_ctrl.m).

   It is controller.py in C: a window of the last 50 raw states, the controls
   that followed the first 49 of them, a zero control row for the newest
   state, one forward pass, u = clamp(control_head * 10, +-50) N and
   mode = max(argmax(switch_logits) - 1, 0).  Nothing is delayed inside: the
   25 ms data has no actuation delay, so the force returned for a state is the
   force to apply from that state on.  The force -> volts conversion lives in
   the Simulink diagram (add_transformer.m), not here.

   Portable so the same file runs on the rig (Windows, onnxruntime.dll) and
   in the Linux parity harness (tests/test_rig.py, libonnxruntime.so). */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#ifdef __MINGW32__
/* MinGW fallbacks for names the ONNX Runtime header expects from MSVC (kept
   from the 75 ms version).  If gcc reports another undeclared _Xxx_ name, add
   it the same way. */
#include <specstrings.h>
#ifndef _stdcall
#define _stdcall __stdcall
#endif
#ifndef _Frees_ptr_opt_
#define _Frees_ptr_opt_
#endif
#endif
#else
#include <dlfcn.h>
#include <time.h>
#endif

#include "onnxruntime_c_api.h"
#include "ort_ctrl.h"

/* MAX_CTX, U_SCALE, U_CLIP and CTRL_TS come from the exported model
   (rig/export_onnx.py writes ort_ctrl_config.h next to the .onnx): 50 steps,
   10 N, 50 N, 25 ms for checkpoint 216696; for a rig-trained model the
   command is volts (scale and clamp = its voltage limit) at its own period. */
#include "ort_ctrl_config.h"
#define NS 5            /* state features: x, x_dot/2, cos, sin, theta_dot/25 */
#define NC 2            /* control features: u/U_SCALE, mode+1 */
#define NM 3            /* switch logits */
#define SLOW_MS (800.0 * CTRL_TS)   /* log a step that eats 80% of the control period */
#define PATH_LEN 1024

typedef const OrtApiBase *(ORT_API_CALL *GetApiBaseFn)(void);

static const float S_SCALE[NS] = {1.0f, 2.0f, 1.0f, 1.0f, 25.0f};

static const OrtApi *g_api = NULL;
static OrtEnv *g_env = NULL;
static OrtSession *g_sess = NULL;
static OrtMemoryInfo *g_mem = NULL;
static int g_err = 0;
static char g_log[PATH_LEN] = "ort_ctrl.log";

static double g_S[MAX_CTX][4];   /* raw states [x, x_dot, theta, theta_dot] */
static double g_C[MAX_CTX][2];   /* raw controls [u (N or V), mode]; row i = control taken at state i */
static int g_n = 0;              /* states currently in the window */
static float g_in_s[MAX_CTX * NS];
static float g_in_c[MAX_CTX * NC];
static long g_runs = 0, g_slow = 0;   /* inference timing, written to the log at term */
static double g_sum_ms = 0.0, g_max_ms = 0.0;

/* ---- the platform layer: shared library, wide paths, clock ---------------- */
#ifdef _WIN32
#define LIB_NAME "onnxruntime.dll"
#define SEP "\\"
typedef HMODULE lib_t;

static lib_t lib_open(const char *path)
{
    wchar_t w[PATH_LEN];
    MultiByteToWideChar(CP_ACP, 0, path, -1, w, PATH_LEN);
    return LoadLibraryExW(w, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
}

static void *lib_sym(lib_t lib, const char *name)
{
    return (void *)GetProcAddress(lib, name);
}

static OrtStatus *create_session(const char *path, OrtSessionOptions *so)
{
    wchar_t w[PATH_LEN];
    MultiByteToWideChar(CP_ACP, 0, path, -1, w, PATH_LEN);
    return g_api->CreateSession(g_env, w, so, &g_sess);
}

static double now_ms(void)
{
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1000.0 * (double)t.QuadPart / (double)f.QuadPart;
}
#else
#define LIB_NAME "libonnxruntime.so"
#define SEP "/"
typedef void *lib_t;

static lib_t lib_open(const char *path)
{
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}

static void *lib_sym(lib_t lib, const char *name)
{
    return dlsym(lib, name);
}

static OrtStatus *create_session(const char *path, OrtSessionOptions *so)
{
    return g_api->CreateSession(g_env, path, so, &g_sess);
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000.0 * (double)t.tv_sec + (double)t.tv_nsec / 1e6;
}
#endif

static void log_line(const char *msg)
{
    FILE *f = fopen(g_log, "a");
    if (f) {
        fprintf(f, "%s\n", msg);
        fclose(f);
    }
}

/* 0 if st is NULL; otherwise log it, latch code in g_err, return code */
static int fail(OrtStatus *st, const char *where, int code)
{
    char buf[1024];
    if (st == NULL)
        return 0;
    snprintf(buf, sizeof buf, "%s: %s", where, g_api->GetErrorMessage(st));
    log_line(buf);
    g_api->ReleaseStatus(st);
    g_err = code;
    return code;
}

/* one forward pass over n rows; control_pred and argmax(switch_logits) at the newest row */
static int run_model(int n, double *u_last, int *k_last)
{
    int64_t sh_s[3], sh_c[3];
    OrtValue *in[2] = {NULL, NULL};
    OrtValue *out[2] = {NULL, NULL};
    const char *in_names[2] = {"states", "controls"};
    const char *out_names[2] = {"control_pred", "switch_logits"};
    float *cp = NULL, *sl = NULL;
    int k, best = 0;

    sh_s[0] = 1; sh_s[1] = n; sh_s[2] = NS;
    sh_c[0] = 1; sh_c[1] = n; sh_c[2] = NC;

    if (fail(g_api->CreateTensorWithDataAsOrtValue(g_mem, g_in_s, sizeof(float) * n * NS,
             sh_s, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[0]), "states tensor", -6))
        goto done;
    if (fail(g_api->CreateTensorWithDataAsOrtValue(g_mem, g_in_c, sizeof(float) * n * NC,
             sh_c, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[1]), "controls tensor", -6))
        goto done;
    if (fail(g_api->Run(g_sess, NULL, in_names, (const OrtValue *const *)in, 2,
             out_names, 2, out), "Run", -7))
        goto done;
    if (fail(g_api->GetTensorMutableData(out[0], (void **)&cp), "control_pred", -7))
        goto done;
    if (fail(g_api->GetTensorMutableData(out[1], (void **)&sl), "switch_logits", -7))
        goto done;

    *u_last = (double)cp[n - 1];
    for (k = 1; k < NM; k++)
        if (sl[(n - 1) * NM + k] > sl[(n - 1) * NM + best])
            best = k;
    *k_last = best;

done:
    for (k = 0; k < 2; k++) {
        if (in[k]) g_api->ReleaseValue(in[k]);
        if (out[k]) g_api->ReleaseValue(out[k]);
    }
    return g_err;
}

void ort_ctrl_start(const unsigned char *dir, double threads, double spin)
{
    char path[PATH_LEN], msg[256];
    lib_t lib;
    GetApiBaseFn get_base;
    OrtSessionOptions *so = NULL;
    double u0;
    int k0;

    g_err = 0;
    g_n = 0;
    snprintf(g_log, sizeof g_log, "%s" SEP "ort_ctrl.log", (const char *)dir);

    snprintf(path, sizeof path, "%s" SEP LIB_NAME, (const char *)dir);
    lib = lib_open(path);
    if (lib == NULL) { log_line("could not load " LIB_NAME); g_err = -1; return; }
    get_base = (GetApiBaseFn)lib_sym(lib, "OrtGetApiBase");
    if (get_base == NULL) { log_line("OrtGetApiBase not found in " LIB_NAME); g_err = -2; return; }
    g_api = get_base()->GetApi(ORT_API_VERSION);
    if (g_api == NULL) { log_line(LIB_NAME " is older than onnxruntime_c_api.h"); g_err = -3; return; }

    if (fail(g_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ort_ctrl", &g_env), "CreateEnv", -4))
        return;
    if (fail(g_api->CreateSessionOptions(&so), "CreateSessionOptions", -4))
        return;
    if (!fail(g_api->SetIntraOpNumThreads(so, (int)threads), "SetIntraOpNumThreads", -4) &&
        !fail(g_api->AddSessionConfigEntry(so, "session.intra_op.allow_spinning",
                                           spin > 0.5 ? "1" : "0"), "allow_spinning", -4)) {
        snprintf(path, sizeof path, "%s" SEP "cartpole_transformer.onnx", (const char *)dir);
        fail(create_session(path, so), "CreateSession", -5);
    }
    g_api->ReleaseSessionOptions(so);
    if (g_err)
        return;
    if (fail(g_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_mem),
             "CreateCpuMemoryInfo", -5))
        return;

    memset(g_in_s, 0, sizeof g_in_s);   /* warm-up pass at full context */
    memset(g_in_c, 0, sizeof g_in_c);
    if (run_model(MAX_CTX, &u0, &k0))
        return;

    snprintf(msg, sizeof msg, "started: onnxruntime %s, threads %d, spin %d",
             get_base()->GetVersionString(), (int)threads, spin > 0.5 ? 1 : 0);
    log_line(msg);
}

void ort_ctrl_step(double x, double x_dot, double theta, double theta_dot, double enable,
                   double *u, double *mode, double *status)
{
    int i, n, k;
    double up, t0, ms;

    *u = 0.0;
    *mode = 0.0;
    if (g_err || g_sess == NULL) { *status = g_err ? g_err : -8; return; }
    if (enable < 0.5) { g_n = 0; *status = 0.0; return; }   /* disarmed: forget history */

    if (g_n == MAX_CTX) {                                   /* window full: drop oldest */
        memmove(g_S[0], g_S[1], sizeof g_S[0] * (MAX_CTX - 1));
        memmove(g_C[0], g_C[1], sizeof g_C[0] * (MAX_CTX - 1));
        g_n = MAX_CTX - 1;
    }
    g_S[g_n][0] = x;
    g_S[g_n][1] = x_dot;
    g_S[g_n][2] = theta;
    g_S[g_n][3] = theta_dot;
    n = ++g_n;
    *status = n;

    /* the window as controller.context() encodes it: float32 features, the
       newest state with a zero control row */
    for (i = 0; i < n; i++) {
        g_in_s[i * NS + 0] = (float)g_S[i][0] / S_SCALE[0];
        g_in_s[i * NS + 1] = (float)g_S[i][1] / S_SCALE[1];
        g_in_s[i * NS + 2] = (float)cos(g_S[i][2]) / S_SCALE[2];
        g_in_s[i * NS + 3] = (float)sin(g_S[i][2]) / S_SCALE[3];
        g_in_s[i * NS + 4] = (float)g_S[i][3] / S_SCALE[4];
        if (i < n - 1) {
            g_in_c[i * NC + 0] = (float)g_C[i][0] / (float)U_SCALE;
            g_in_c[i * NC + 1] = (float)g_C[i][1] + 1.0f;
        } else {
            g_in_c[i * NC + 0] = 0.0f;
            g_in_c[i * NC + 1] = 0.0f;
        }
    }

    t0 = now_ms();
    if (run_model(n, &up, &k)) { *status = g_err; return; }
    ms = now_ms() - t0;
    g_runs++;
    g_sum_ms += ms;
    if (ms > g_max_ms) g_max_ms = ms;
    if (ms > SLOW_MS) g_slow++;

    up *= U_SCALE;
    if (up > U_CLIP) up = U_CLIP;
    if (up < -U_CLIP) up = -U_CLIP;
    g_C[n - 1][0] = up;
    g_C[n - 1][1] = (k - 1 > 0) ? (double)(k - 1) : 0.0;
    *u = up;
    *mode = g_C[n - 1][1];
}

void ort_ctrl_term(void)
{
    char msg[160];
    if (g_runs > 0) {
        snprintf(msg, sizeof msg, "runs %ld   mean %.2f ms   max %.2f ms   over %.0f ms: %ld",
                 g_runs, g_sum_ms / g_runs, g_max_ms, SLOW_MS, g_slow);
        log_line(msg);
    }
    g_runs = 0; g_slow = 0; g_sum_ms = 0.0; g_max_ms = 0.0;
    if (g_api) {
        if (g_mem) g_api->ReleaseMemoryInfo(g_mem);
        if (g_sess) g_api->ReleaseSession(g_sess);
        if (g_env) g_api->ReleaseEnv(g_env);
    }
    g_mem = NULL;
    g_sess = NULL;
    g_env = NULL;
    g_n = 0;
    /* the runtime library stays loaded on purpose; the next start reuses it */
}
