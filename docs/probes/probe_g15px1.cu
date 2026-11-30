// probe_g15px1 (r70): u8 gaussian k=15 的 640x480 **原地**路径 —— 「整行单块 + halo stash」。
//
// 动机（PROGRESS r69「当前下一步」①）：640 原地仍走 v4 两遍 float tmp（10B/px，实测 0.0758ms），
// 而 oop 融合内核只要 0.0676ms（r67 探针）。r67 说不走融合的理由是「融合+整图 workspace 拷回」
// 0.1085ms 反而更慢 —— 但那条路是**整图拷回**（4B/px 额外流量 + 一次整图 launch）。
// k=5 在 1080p/4K 用的是 **halo stash + 每行 barrier**（r46，只拷 2R 行边界），从来没有
// 推广到 k=15。本探针就是做这件事，并顺带扫 px/线程：
//   · 4 px/线程 × th=160 → 4*160 = 640 = 整行一个 block（原地不需要跨 block 水平 halo）
//   · 2 px/线程 × th=320
//   · 1 px/线程 × th=640（h[15][1] 只 15 个滚动寄存器，占用率最高）
//
// **stash 几何（与 r46 的 k=5 不同，必须放大，本轮新发现）**：
//   k=15 在内核里于迭代 y 读 rcur=y+HALF+1=+8 与预取 rnext=y+HALF+2=+9，
//   而 v4 的边界是「单次折叠 + clamp」：末块 y=H-1 时 pre-mirror 行号 H+8 → 折回 H-10。
//   ⇒ 底部镜像段必须覆盖 [H-(HALF+3), H-1] 共 HALF+3=10 行（r46 的 R+2=4 只对 HALF=2 成立）；
//   ⇒ 边界窗口下方需要 R+1=8 行（窗口内行 y1..y1+7 在垂直和里被消费），上方 R=7 行。
//   ⇒ 每窗口 2R+1 = 15 行；总行数 nby*(2R+1) + (R+3)。640/TH=32 → 15*15+10 = 235 行 = 150KB。
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include "ops.h"
typedef unsigned int uint;
static inline int idiv_up(int a, int b) { return (a + b - 1) / b; }

__constant__ float p_cw[15];
static int badTotal = 0;
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA err %s @%d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while(0)

// 与 v4 两遍路径完全同源的边界映射（单次折叠 + clamp），**不是**周期镜像
__host__ __device__ __forceinline__ int mfold(int r, int H)
{
    int rr = r; if (rr < 0) rr = -rr; if (rr >= H) rr = 2 * H - 2 - rr;
    return max(0, min(H - 1, rr));
}

constexpr int K = 15, HALF = 7, R = HALF;
constexpr int WIN = 2 * R + 1;          // 每个边界窗口的行数：上 R + 下 R+1
constexpr int BOT = R + 3;              // 末块底部镜像段行数

__device__ __forceinline__ int g15_slot(int ry, int y0, int j0, int y1, int j1, int H, int nby)
{
    if (y1 == H && ry >= H - BOT)                // 末块：底部镜像折回的最深行
        return nby * WIN + (ry - (H - BOT));
    if (ry < y0)                                  // above halo（属于上一块）
        return j0 * WIN + (ry - (y0 - R));
    if (ry >= y1)                                 // below halo（属于下一块）
        return j1 * WIN + R + (ry - y1);
    return -1;                                    // 自己的行：直接读 src（读永远领先写）
}

__global__ void g15_stash_fill(const uint8_t* __restrict__ src, size_t sstep,
                               uint8_t* __restrict__ stash, size_t tstep,
                               int W, int H, int TH)
{
    const int rowId = blockIdx.y;
    const int nby   = (H + TH - 1) / TH;
    const int nwin  = nby * WIN;
    int sy;
    if (rowId < nwin) {
        const int jw = rowId / WIN;
        const int t  = rowId - jw * WIN;
        sy = jw * TH - R + t;                     // 窗口 [c-R, c+R]
    } else {
        sy = H - BOT + (rowId - nwin);
    }
    sy = max(0, min(H - 1, sy));
    const uint8_t* sp = src + (size_t)sy * sstep;
    uint8_t* dp = stash + (size_t)rowId * tstep;
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (x + 16 <= W) *(uint4*)(dp + x) = *(const uint4*)(sp + x);
    else if (x < W) for (int i = x; i < W; ++i) dp[i] = sp[i];
}

// ---------------- 融合内核：PX px/线程、原地（stash + 每行 barrier）----------------
// launch_bounds 必须按 PX 分档：照抄 src 的 (256,2) 给 4px 档（h[15][4]=60 regs，128 够用）；
// 用 1024 会把寄存器压到 64 造成 spill（本轮实测 0.18 vs oop 0.068 的头号嫌疑）。
template <int PX> struct LB { enum { MAXT = 256, MINB = 2 }; };
template <> struct LB<2> { enum { MAXT = 512, MINB = 2 }; };
template <> struct LB<1> { enum { MAXT = 1024, MINB = 2 }; };

template <int PX, int TH, bool BAR = true, int LBM = LB<PX>::MAXT, int LBPB = LB<PX>::MINB>
__global__ void __launch_bounds__(LBM, LBPB)
g15s_kernel(const uint8_t* __restrict__ src, size_t sstep,
            uint8_t* __restrict__ dst, size_t dstep,
            int W, int H, const uint8_t* __restrict__ stash, size_t stashStep)
{
    const int tid  = threadIdx.x;
    const int x0   = (blockIdx.x * blockDim.x + tid) * PX;
    const int y0   = blockIdx.y * TH;
    const int y1   = min(H, y0 + TH);
    const int j1   = y1 / TH;
    const int lane = tid & 31;
    const bool act = (x0 < W);
    const int xa   = act ? x0 : ((W - PX) & ~(PX - 1));
    const int rows = (int)sstep;
    // 一个 warp 覆盖 PX*32 像素：跨 warp 需要的 lane 数
    constexpr int LW = (HALF + PX - 1) / PX;      // 左侧跨 warp 所需 lane 数-1 的 d 上界
    constexpr int RW = (HALF + PX - 1) / PX;

    float h[K][PX];

    auto rowp = [&](int ry) {
        const int slot = g15_slot(ry, y0, blockIdx.y, y1, j1, H, gridDim.y);
        return (slot < 0) ? (src + (size_t)ry * rows) : (stash + (size_t)slot * stashStep);
    };

    auto hrow = [&](int ry, float v[PX], float o[PX]) {
        const uint8_t* rp = rowp(ry);
        float L[HALF], Rt[HALF];
#pragma unroll
        for (int j = 1; j <= HALF; ++j) {
            const int d = (j - 1) / PX + 1;
            const int c = (j - 1) % PX;
            float lv, rv;
#pragma unroll
            for (int q = 0; q < PX; ++q) {
                if (q == c) {
                    lv = __shfl_up_sync(0xffffffffu, v[(PX - 1 - q) % PX], d);
                    rv = __shfl_down_sync(0xffffffffu, v[q], d);
                }
            }
            L[j - 1]  = lv;
            Rt[j - 1] = rv;
        }
        if (lane < LW || xa < HALF) {
#pragma unroll
            for (int j = 1; j <= HALF; ++j) L[j - 1] = (float)rp[mfold(xa - j, W)];
        }
        if (lane > 31 - RW || xa + PX - 1 + HALF >= W) {
#pragma unroll
            for (int j = 1; j <= HALF; ++j) Rt[j - 1] = (float)rp[mfold(xa + PX - 1 + j, W)];
        }
        float pb[PX + 2 * HALF];
#pragma unroll
        for (int j = 0; j < HALF; ++j) pb[j] = L[HALF - 1 - j];
#pragma unroll
        for (int i = 0; i < PX; ++i) pb[HALF + i] = v[i];
#pragma unroll
        for (int j = 0; j < HALF; ++j) pb[HALF + PX + j] = Rt[j];
#pragma unroll
        for (int i = 0; i < PX; ++i) {
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < K; ++q) s = fmaf(p_cw[q], pb[i + q], s);
            o[i] = s;
        }
    };
    // 与 src 的 gauss15_fuse_kernel 完全同构：一次整数/半字载入，不做 per-byte 镜像寻址
    // （xa 已保证落在 [0, W-PX]，越界由非活跃线程的 xa 兜底；镜像只在 hrow 的跨 warp/边界分支）
    auto ld = [&](int ry, float v[PX]) {
        const uint8_t* rp = rowp(ry);
        if (PX == 4) {
            const uint w4 = *(const uint*)(rp + xa);
            v[0] = (float)( w4       & 255u);
            v[1] = (float)((w4 >>  8) & 255u);
            v[2] = (float)((w4 >> 16) & 255u);
            v[3] = (float)((w4 >> 24) & 255u);
        } else if (PX == 2) {
            const uint16_t w2 = *(const uint16_t*)(rp + xa);
            v[0] = (float)( w2       & 255u);
            v[1] = (float)((w2 >>  8) & 255u);
        } else {
            v[0] = (float)rp[xa];
        }
    };

#pragma unroll
    for (int i = 0; i < K; ++i) {
        float v[PX];
        const int ry = mfold(y0 - HALF + i, H);
        ld(ry, v);
        hrow(ry, v, h[i]);
    }
    if (BAR) __syncthreads();                     // 预载阶段读了本块自己的行 → 先同步一次

    int rcur = mfold(y0 + HALF + 1, H);
    float vcur[PX];
    ld(rcur, vcur);
    for (int y = y0; y < y1; ++y) {
        const int rnext = mfold(y + HALF + 2, H);
        float vnext[PX];
        ld(rnext, vnext);
        float hn[PX];
        hrow(rcur, vcur, hn);
        if (act) {
            float vv[PX];
#pragma unroll
            for (int j = 0; j < PX; ++j) {
                float s = 0.f;
#pragma unroll
                for (int q = 0; q < K; ++q) s = fmaf(p_cw[q], h[q][j], s);
                vv[j] = s;
            }
            if (PX == 4) {
                uint32_t o = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int v = __float2int_rn(vv[j]);
                    v = max(0, min(255, v));
                    o |= (uint32_t)v << (8 * j);
                }
                *(uint*)(dst + (size_t)y * dstep + x0) = o;
            } else {
#pragma unroll
                for (int j = 0; j < PX; ++j) {
                    int v = __float2int_rn(vv[j]);
                    v = max(0, min(255, v));
                    dst[(size_t)y * dstep + x0 + j] = (uint8_t)v;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < K - 1; ++i)
#pragma unroll
            for (int j = 0; j < PX; ++j) h[i][j] = h[i + 1][j];
#pragma unroll
        for (int j = 0; j < PX; ++j) { h[K - 1][j] = hn[j]; vcur[j] = vnext[j]; }
        rcur = rnext;
        if (BAR) __syncthreads();                 // 原地：压块内 warp skew（r46 教训）
    }
}

// ---- host 侧 ----
static uint8_t* g_stash = nullptr;
static size_t   g_stashSz = 0;

static uint8_t* prep_stash(const uint8_t* src, size_t sstep, int W, int H, int TH,
                           size_t& tstep, cudaStream_t st = 0)
{
    const int nby = (H + TH - 1) / TH;
    const int nrows = nby * WIN + BOT;
    tstep = (sstep + 15) & ~(size_t)15;
    const size_t need = (size_t)nrows * tstep + 1024;
    if (need > g_stashSz) {
        if (g_stash) cudaFree(g_stash);
        cudaMalloc(&g_stash, need);
        g_stashSz = need;
    }
    int th = ((W + 15) / 16 + 31) / 32 * 32;
    if (th > 256) th = 256;
    if (th < 32)  th = 32;
    dim3 g(idiv_up(W, 16 * th), nrows);
    g15_stash_fill<<<g, th, 0, st>>>(src, sstep, g_stash, tstep, W, H, TH);
    return g_stash;
}

template <int PX, int TH>
static void run15s(const uint8_t* src, size_t sstep, uint8_t* dst, size_t dstep,
                   int W, int H, cudaStream_t st = 0)
{
    size_t ts;
    uint8_t* s_ = prep_stash(src, sstep, W, H, TH, ts, st);
    const int th = idiv_up(W, PX);
    dim3 g(idiv_up(W, PX * th), idiv_up(H, TH));
    g15s_kernel<PX, TH><<<g, th, 0, st>>>(src, sstep, dst, dstep, W, H, s_, ts);
}

static void ref_host(const std::vector<uint8_t>& s, int W, int H, const float* w, std::vector<uint8_t>& d)
{
    std::vector<std::vector<float>> hw_(H, std::vector<float>(W));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.f;
            for (int q = 0; q < K; ++q) acc = fmaf(w[q], (float)s[(size_t)y * W + mfold(x + q - HALF, W)], acc);
            hw_[y][x] = acc;
        }
    d.assign((size_t)W * H, 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float acc = 0.f;
            for (int q = 0; q < K; ++q) acc = fmaf(w[q], hw_[mfold(y + q - HALF, H)][x], acc);
            int v = (int)lrintf(acc);
            d[(size_t)y * W + x] = (uint8_t)max(0, min(255, v));
        }
}

int main(int argc, char** argv)
{
    const char* mode = argc > 1 ? argv[1] : "sweep";
    CK(cudaFree(0));

    float hw[K];
    {   // 与 src 的 make_gauss_kernel(15, 0) 逐字一致
        const double sigmaX = 0.15 * K + 0.35;
        const double scale2X = -0.125 / (sigmaX * sigmaX);
        const int n2 = (K - 1) / 2;
        std::vector<double> halfV(n2 + 1);
        halfV[n2] = 1.0;
        double sumHalf = 0.0;
        for (int i = 0, x = 1 - K; i < n2; i += 1, x += 2) {
            const double t = std::exp((double)x * x * scale2X);
            halfV[i] = t; sumHalf += t;
        }
        const double sum = 2.0 * sumHalf + 1.0;
        for (int i = 0; i <= n2; ++i) { hw[i] = (float)(halfV[i] / sum); hw[K - 1 - i] = hw[i]; }
    }
    CK(cudaMemcpyToSymbol(p_cw, hw, sizeof(hw)));

    const int W = 640, H = 480;
    std::vector<uint8_t> hs((size_t)W * H);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = (uint8_t)((i * 1103515281u + 12345u) >> 13);
    std::vector<uint8_t> ref;
    ref_host(hs, W, H, hw, ref);

    uint8_t *d_buf, *d_out, *d_ops;
    CK(cudaMalloc(&d_buf, (size_t)W * H));
    CK(cudaMalloc(&d_out, (size_t)W * H));
    CK(cudaMalloc(&d_ops, (size_t)W * H));

    auto cmp = [&](const char* tag, const uint8_t* d, const std::vector<uint8_t>* golden) -> int {
        std::vector<uint8_t> ho((size_t)W * H);
        CK(cudaMemcpy(ho.data(), d, (size_t)W * H, cudaMemcpyDeviceToHost));
        const std::vector<uint8_t>& g = golden ? *golden : ref;
        int bad = 0, mx = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            int df = abs((int)ho[i] - (int)g[i]);
            if (df) { ++bad; mx = std::max(mx, df); }
        }
        printf("[check] %-34s bad=%d maxdiff=%d\n", tag, bad, mx);
        if (bad) {
            badTotal += bad;
            int shown = 0;
            for (int y = 0; y < H && shown < 6; ++y)
                for (int x = 0; x < W && shown < 6; ++x) {
                    size_t i = (size_t)y * W + x;
                    if (ho[i] != g[i]) { printf("   bad@(%3d,%3d) got=%3d ref=%3d\n", x, y, (int)ho[i], (int)g[i]); ++shown; }
                }
        }
        return bad;
    };

    if (!strcmp(mode, "check")) {
        // 基准：src 现行 oop 输出 vs CPU 参照（若这条就错，说明 CPU 参照或权重不同源）
        CK(cudaMemcpy(d_buf, hs.data(), (size_t)W * H, cudaMemcpyHostToDevice));
        gpu_gaussian(d_buf, W, d_ops, W, W, H, 15, 0.f);
        CK(cudaGetLastError());
        cmp("ops oop vs CPU", d_ops, nullptr);
        std::vector<uint8_t> gold((size_t)W * H);
        CK(cudaMemcpy(gold.data(), d_ops, (size_t)W * H, cudaMemcpyDeviceToHost));

        // 用模板分派正确跑（TH ∈ {8,16,32,48}）
        auto check_th = [&](int TH, int px) {
            char tag[96];
            CK(cudaMemcpy(d_buf, hs.data(), (size_t)W * H, cudaMemcpyHostToDevice));
            if (px == 4) {
                if (TH == 8)  run15s<4, 8>(d_buf, W, d_out, W, W, H);
                else if (TH == 16) run15s<4, 16>(d_buf, W, d_out, W, W, H);
                else if (TH == 32) run15s<4, 32>(d_buf, W, d_out, W, W, H);
                else if (TH == 48)  run15s<4, 48>(d_buf, W, d_out, W, W, H);
                else if (TH == 120) run15s<4, 120>(d_buf, W, d_out, W, W, H);
                else                run15s<4, 240>(d_buf, W, d_out, W, W, H);
            } else if (px == 2) {
                if (TH == 8)  run15s<2, 8>(d_buf, W, d_out, W, W, H);
                else          run15s<2, 16>(d_buf, W, d_out, W, W, H);
            } else {
                if (TH == 32) run15s<1, 32>(d_buf, W, d_out, W, W, H);
                else          run15s<1, 16>(d_buf, W, d_out, W, W, H);
            }
            CK(cudaGetLastError());
            snprintf(tag, 96, "px%d TH=%d oop vs ops", px, TH);
            cmp(tag, d_out, &gold);
        };
        check_th(8, 4); check_th(16, 4); check_th(32, 4); check_th(48, 4);
        check_th(8, 2); check_th(16, 2);
        check_th(16, 1); check_th(32, 1);

        // 原地口径：整套（stash + 融合）连续两次，验证确定性与竞态
        auto check_ip = [&](int TH, int px) {
            char tag[96];
            for (int rep = 0; rep < 2; ++rep) {
                CK(cudaMemcpy(d_buf, hs.data(), (size_t)W * H, cudaMemcpyHostToDevice));
                if (px == 4) {
                    if (TH == 8)  run15s<4, 8>(d_buf, W, d_buf, W, W, H);
                    else if (TH == 16) run15s<4, 16>(d_buf, W, d_buf, W, W, H);
                    else if (TH == 32) run15s<4, 32>(d_buf, W, d_buf, W, W, H);
                    else if (TH == 48)  run15s<4, 48>(d_buf, W, d_buf, W, W, H);
                    else if (TH == 120) run15s<4, 120>(d_buf, W, d_buf, W, W, H);
                    else                run15s<4, 240>(d_buf, W, d_buf, W, W, H);
                } else if (px == 2) {
                    if (TH == 8)  run15s<2, 8>(d_buf, W, d_buf, W, W, H);
                    else          run15s<2, 16>(d_buf, W, d_buf, W, W, H);
                } else {
                    if (TH == 32) run15s<1, 32>(d_buf, W, d_buf, W, W, H);
                    else          run15s<1, 16>(d_buf, W, d_buf, W, W, H);
                }
                CK(cudaGetLastError());
                snprintf(tag, 96, "px%d TH=%d INPLACE rep%d", px, TH, rep);
                cmp(tag, d_buf, &gold);
            }
        };
        check_ip(8, 4); check_ip(16, 4); check_ip(32, 4); check_ip(48, 4);
        check_ip(120, 4); check_ip(240, 4);
        check_ip(8, 2); check_ip(16, 2);
        check_ip(16, 1); check_ip(32, 1);

        // 无 stash 对照：只为证伪「没有 stash 时是否真的会错」（若有竞态，这里应报 bad）
        printf(badTotal ? "CHECK_FAIL\n" : "CHECK_OK\n");
        return badTotal ? 1 : 0;
    }

    // ---------------- sweep：强预热 + 轮转 + 中位 ----------------
    enum { V0, V1, V2, V3, V4, V5, V6, V7, V8, VN };
    const char* names[VN] = {
        "V0 ops-inplace (v4两遍 现基线)",
        "V1 px4 th160 TH32",
        "V2 px4 th160 TH48",
        "V3 px4 th160 TH120",
        "V4 px4 th160 TH240",
        "V5 px4 th160 TH8",
        "V6 oop px4 th192 TH32 (无stash/无bar)",
        "V7 ops-oop (融合 oop 现路径)",
        "V8 px4 th160 TH32 BAR (错stash自图)",
    };
    auto timeit = [&](int which, int reps) -> float {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        cudaEventCreate(&b);
        std::vector<float> ts;
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(a);
            for (int i = 0; i < reps; ++i) {
                switch (which) {
                case V0: gpu_gaussian(d_buf, W, d_buf, W, W, H, 15, 0.f); break;
                case V1: run15s<4, 32>(d_buf, W, d_buf, W, W, H); break;
                case V2: run15s<4, 48>(d_buf, W, d_buf, W, W, H); break;
                case V3: run15s<4, 120>(d_buf, W, d_buf, W, W, H); break;
                case V4: run15s<4, 240>(d_buf, W, d_buf, W, W, H); break;
                case V5: run15s<4, 8>(d_buf, W, d_buf, W, W, H); break;
                case V6: {
                    // oop 口径：dst 独立、不 stash、不 barrier —— 纯内核本体
                    g15s_kernel<4, 32, false><<<dim3(idiv_up(W, 4 * 192), idiv_up(H, 32)), 192>>>(
                        d_buf, W, d_out, W, W, H, d_buf, W);
                } break;
                case V7: gpu_gaussian(d_buf, W, d_out, W, W, H, 15, 0.f); break;
                case V8: {
                    // 只有 barrier、stash 指向自图（错，但只测开销）
                    g15s_kernel<4, 32, true><<<dim3(1, 15), 160>>>(d_buf, W, d_buf, W, W, H, d_buf, W);
                } break;
                }
            }
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            ts.push_back(ms / reps);
        }
        cudaEventDestroy(a); cudaEventDestroy(b);
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    for (int i = 0; i < 400; ++i) gpu_gaussian(d_buf, W, d_buf, W, W, H, 15, 0.f);
    CK(cudaDeviceSynchronize());
    printf("预热完成，开始 6 轮轮转（每变体 5×20 次取中位）\n");

    double acc[VN] = {0};
    for (int r = 0; r < 6; ++r) {
        int order[VN];
        for (int i = 0; i < VN; ++i) order[i] = (i + r) % VN;
        for (int oi = 0; oi < VN; ++oi) {
            float ms = timeit(order[oi], 20);
            acc[order[oi]] += ms;
            printf("  r%d %-32s %.4f ms\n", r, names[order[oi]], ms);
        }
    }
    printf("\n=== 汇总（6 轮均值，越小越好）===\n");
    for (int i = 0; i < VN; ++i)
        printf("%-32s %.4f ms   (V0/%s = %.3fx)\n", names[i], acc[i] / 6.0, names[i], (acc[0] / 6.0) / (acc[i] / 6.0));
    return 0;
}
