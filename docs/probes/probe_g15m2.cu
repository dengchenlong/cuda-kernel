// probe_g15m2: u8 高斯 k=15 原地口径「启动次数」归因 (r69)
// V0 = 现状 (融合写 ws + copy16 kernel 拷回) = 2 次启动
// V2 = oop 融合 (地板参照, 不能用于原地)
// VC = cooperative 持久化 grid: img->ws, grid.sync(), ws->img (1 次启动)
// VM = 融合写 ws + cudaMemcpy2DAsync 拷回 (1 次 kernel + 1 次 DMA)
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <cooperative_groups.h>
#include "ops.h"
namespace cg = cooperative_groups;
typedef unsigned int uint;

__constant__ float p_cw[31];

static int badTotal = 0;
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA err %s @%d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while(0)
#define CKV(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA err %s @%d\n", cudaGetErrorString(e_), __LINE__); badTotal++; } } while(0)

__host__ __device__ __forceinline__ int mfold(int r, int H)
{
    int rr = r;
    if (rr < 0)  rr = -rr;
    if (rr >= H) rr = 2 * H - 2 - rr;
    return max(0, min(H - 1, rr));
}

// 与 src/gaussian.cu gauss15_fuse_kernel 同构的 body；chunk 起点由参数给（持久化 grid 需要）
template <int K, int TH>
__device__ __forceinline__ void body(const uint8_t* __restrict__ src, size_t sstep,
                                     uint8_t* __restrict__ dst, size_t dstep, int W, int H,
                                     int y0, int ex0)
{
    constexpr int HALF = K / 2;
    const int tid  = threadIdx.x;
    const int x0   = (ex0 + tid) * 4;
    const int y1   = min(H, y0 + TH);
    const int lane = tid & 31;
    const bool act = (x0 < W);
    const int xa   = act ? x0 : ((W - 4) & ~3);
    const int rows = (int)sstep, orows = (int)dstep;

    float h[K][4];
    auto hrow = [&](int ry, uint w4, float o[4]) {
        const uint8_t* rp = src + (size_t)ry * rows;
        float v0 = (float)( w4       & 255u);
        float v1 = (float)((w4 >>  8) & 255u);
        float v2 = (float)((w4 >> 16) & 255u);
        float v3 = (float)((w4 >> 24) & 255u);
        float L[HALF], Rt[HALF];
#pragma unroll
        for (int j = 1; j <= HALF; ++j) {
            const int d = (j - 1) / 4 + 1;
            const int c = (j - 1) % 4;
            float lv, rv;
            if (c == 0)      { lv = __shfl_up_sync(0xffffffffu, v3, d); rv = __shfl_down_sync(0xffffffffu, v0, d); }
            else if (c == 1) { lv = __shfl_up_sync(0xffffffffu, v2, d); rv = __shfl_down_sync(0xffffffffu, v1, d); }
            else if (c == 2) { lv = __shfl_up_sync(0xffffffffu, v1, d); rv = __shfl_down_sync(0xffffffffu, v2, d); }
            else             { lv = __shfl_up_sync(0xffffffffu, v0, d); rv = __shfl_down_sync(0xffffffffu, v3, d); }
            L[j - 1]  = lv;
            Rt[j - 1] = rv;
        }
        if (lane < 2 || xa < HALF) {
#pragma unroll
            for (int j = 1; j <= HALF; ++j) L[j - 1] = (float)rp[mfold(xa - j, W)];
        }
        if (lane > 29 || xa + 4 + HALF > W) {
#pragma unroll
            for (int j = 1; j <= HALF; ++j) Rt[j - 1] = (float)rp[mfold(xa + 3 + j, W)];
        }
        float pb[4 + 2 * HALF];
#pragma unroll
        for (int j = 0; j < HALF; ++j) pb[j] = L[HALF - 1 - j];
        pb[HALF + 0] = v0; pb[HALF + 1] = v1; pb[HALF + 2] = v2; pb[HALF + 3] = v3;
#pragma unroll
        for (int j = 0; j < HALF; ++j) pb[HALF + 4 + j] = Rt[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < K; ++q) s = fmaf(p_cw[q], pb[i + q], s);
            o[i] = s;
        }
    };
    auto ld = [&](int ry) { return *(const uint*)(src + (size_t)ry * rows + xa); };

#pragma unroll
    for (int i = 0; i < K; ++i) {
        const int ry = mfold(y0 - HALF + i, H);
        hrow(ry, ld(ry), h[i]);
    }
    int rcur = mfold(y0 + HALF + 1, H);
    uint wcur = ld(rcur);
    for (int y = y0; y < y1; ++y) {
        const int rnext = mfold(y + HALF + 2, H);
        const uint wnext = ld(rnext);
        float hn[4];
        hrow(rcur, wcur, hn);
        if (act) {
            float vv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = 0.f;
#pragma unroll
                for (int q = 0; q < K; ++q) s = fmaf(p_cw[q], h[q][j], s);
                vv[j] = s;
            }
            uint32_t o = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v = __float2int_rn(vv[j]);
                v = max(0, min(255, v));
                o |= (uint32_t)v << (8 * j);
            }
            *(uint*)(dst + (size_t)y * orows + x0) = o;
        }
#pragma unroll
        for (int i = 0; i < K - 1; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) h[i][j] = h[i + 1][j];
#pragma unroll
        for (int j = 0; j < 4; ++j) h[K - 1][j] = hn[j];
        wcur = wnext; rcur = rnext;
    }
}

template <int K, int TH, int LBM, int LBPB>
__global__ void __launch_bounds__(LBM, LBPB)
k_oop(const uint8_t* __restrict__ src, size_t ss, uint8_t* __restrict__ dst, size_t ds, int W, int H)
{
    body<K, TH>(src, ss, dst, ds, W, H, blockIdx.y * TH, blockIdx.x * blockDim.x);
}

template <int K, int TH, int LBM, int LBPB>
__global__ void __launch_bounds__(LBM, LBPB)
k_coop(uint8_t* __restrict__ img, size_t step, uint8_t* __restrict__ ws, size_t wstep, int W, int H)
{
    cg::grid_group g = cg::this_grid();
    const int G = gridDim.x, bid = blockIdx.x;
    for (int y = bid; y < H; y += G) {
        const uint8_t* sp = img + (size_t)y * step;
        uint8_t* dp = ws + (size_t)y * wstep;
        for (int x = threadIdx.x * 16; x < W; x += blockDim.x * 16) {
            if (x + 16 <= W) *(uint4*)(dp + x) = *(const uint4*)(sp + x);
            else for (int i = x; i < W; ++i) dp[i] = sp[i];
        }
    }
    g.sync();
    const int nx = (W + 4 * blockDim.x - 1) / (4 * blockDim.x);
    const int nby = (H + TH - 1) / TH;
    const int nc = nx * nby;
    for (int c = bid; c < nc; c += G) {
        const int cy = c / nx, cx = c - cy * nx;
        body<K, TH>(ws, wstep, img, step, W, H, cy * TH, cx * blockDim.x);
    }
}

// ---- host ----
static std::vector<float> mk_w(int ksize)
{
    const double sigmaX = 0.15 * ksize + 0.35;
    const double scale2X = -0.125 / (sigmaX * sigmaX);
    const int n2 = (ksize - 1) / 2;
    std::vector<double> halfV(n2 + 1);
    halfV[n2] = 1.0;
    double sumHalf = 0.0;
    for (int i = 0, x = 1 - ksize; i < n2; i += 1, x += 2) {
        const double t = std::exp((double)x * x * scale2X);
        halfV[i] = t; sumHalf += t;
    }
    const double sum = 2.0 * sumHalf + 1.0;
    std::vector<float> w(ksize);
    for (int i = 0; i <= n2; ++i) { w[i] = (float)(halfV[i] / sum); w[ksize - 1 - i] = w[i]; }
    return w;
}

static uint8_t* g_tmp = nullptr;
static size_t   g_tmpSz = 0;
static uint8_t* tmp_get(size_t need)
{
    if (g_tmpSz < need) {
        if (g_tmp) cudaFree(g_tmp);
        if (cudaMalloc(&g_tmp, need) != cudaSuccess) return nullptr;
        g_tmpSz = need;
    }
    return g_tmp;
}
static int g_sm = 6;

template <int TH>
static int launchCoopT(uint8_t* img, size_t step, int W, int H, int th, int G)
{
    size_t wstep = ((size_t)W + 15) & ~(size_t)15;
    uint8_t* ws = tmp_get(wstep * H + 1024);
    if (!ws) return -1;
    int w_ = W, h_ = H;
    void* args[] = {&img, &step, &ws, &wstep, &w_, &h_};
    if (cudaLaunchCooperativeKernel((const void*)k_coop<15, TH, 256, 2>,
                                    dim3(G), dim3(th), args, 0, 0)) return -4;
    return 0;
}
static int launchCoop(uint8_t* img, size_t step, int W, int H, int TH, int th, int G)
{
    switch (TH) {
    case 32:  return launchCoopT<32>(img, step, W, H, th, G);
    case 48:  return launchCoopT<48>(img, step, W, H, th, G);
    case 64:  return launchCoopT<64>(img, step, W, H, th, G);
    case 96:  return launchCoopT<96>(img, step, W, H, th, G);
    case 128: return launchCoopT<128>(img, step, W, H, th, G);
    case 192: return launchCoopT<192>(img, step, W, H, th, G);
    }
    return -1;
}
template <int TH>
static void launchOopT(const uint8_t* s, size_t ss, uint8_t* d, size_t ds, int W, int H, int th)
{
    // 与正式入口一致：th 按「一行需要多少线程」裁剪（W=640 时 need=160 → 裁到 160）
    const int need = (W + 3) / 4;
    int t = th;
    if (t > need) t = std::max(32, ((need + 31) / 32) * 32);
    if (t < 32)   t = 32;
    dim3 g((W + 4 * t - 1) / (4 * t), (H + TH - 1) / TH);
    k_oop<15, TH, 256, 2><<<g, t>>>(s, ss, d, ds, W, H);
}
static void launchOop(const uint8_t* s, size_t ss, uint8_t* d, size_t ds, int W, int H, int TH, int th)
{
    switch (TH) {
    case 8:   launchOopT<8>(s, ss, d, ds, W, H, th); break;
    case 16:  launchOopT<16>(s, ss, d, ds, W, H, th); break;
    case 24:  launchOopT<24>(s, ss, d, ds, W, H, th); break;
    case 32:  launchOopT<32>(s, ss, d, ds, W, H, th); break;
    case 48:  launchOopT<48>(s, ss, d, ds, W, H, th); break;
    case 64:  launchOopT<64>(s, ss, d, ds, W, H, th); break;
    case 96:  launchOopT<96>(s, ss, d, ds, W, H, th); break;
    case 128: launchOopT<128>(s, ss, d, ds, W, H, th); break;
    case 192: launchOopT<192>(s, ss, d, ds, W, H, th); break;
    }
}
template <int TH>
static int launchMcT(uint8_t* img, size_t step, int W, int H, int th)
{
    size_t wstep = ((size_t)W + 15) & ~(size_t)15;
    uint8_t* ws = tmp_get(wstep * H + 1024);
    if (!ws) return -1;
    const int need = (W + 3) / 4;
    int t = th;
    if (t > need) t = std::max(32, ((need + 31) / 32) * 32);
    if (t < 32)   t = 32;
    dim3 g((W + 4 * t - 1) / (4 * t), (H + TH - 1) / TH);
    k_oop<15, TH, 256, 2><<<g, t>>>(img, step, ws, wstep, W, H);
    if (cudaMemcpy2DAsync(img, step, ws, wstep, (size_t)W, (size_t)H,
                          cudaMemcpyDeviceToDevice, 0) != cudaSuccess) return -2;
    return 0;
}
static int launchMc(uint8_t* img, size_t step, int W, int H, int TH, int th)
{
    switch (TH) {
    case 32:  return launchMcT<32>(img, step, W, H, th);
    case 48:  return launchMcT<48>(img, step, W, H, th);
    case 64:  return launchMcT<64>(img, step, W, H, th);
    case 96:  return launchMcT<96>(img, step, W, H, th);
    case 128: return launchMcT<128>(img, step, W, H, th);
    case 192: return launchMcT<192>(img, step, W, H, th);
    }
    return -1;
}
static int coopGrid(int TH, int th)
{
    int maxb = 0;
    switch (TH) {
    case 32:  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void*)k_coop<15, 32, 256, 2>, th, 0); break;
    case 48:  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void*)k_coop<15, 48, 256, 2>, th, 0); break;
    case 64:  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void*)k_coop<15, 64, 256, 2>, th, 0); break;
    case 96:  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void*)k_coop<15, 96, 256, 2>, th, 0); break;
    case 128: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void*)k_coop<15, 128, 256, 2>, th, 0); break;
    default:  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void*)k_coop<15, 192, 256, 2>, th, 0); break;
    }
    return maxb > 0 ? maxb * g_sm : 0;
}
static double gpuClk()
{
    FILE* f = _popen("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits", "r");
    if (!f) return -1;
    double v = -1;
    if (fscanf(f, "%lf", &v) != 1) v = -1;
    _pclose(f);
    return v;
}

int main(int argc, char** argv)
{
    const char* mode = (argc > 1) ? argv[1] : "sweep";
    CK(cudaFree(0));
    {
        std::vector<float> w = mk_w(15);
        CK(cudaMemcpyToSymbol(p_cw, w.data(), sizeof(float) * 15));
    }
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    g_sm = prop.multiProcessorCount;
    printf("dev=%s sm=%d\n", prop.name, g_sm);

    if (strcmp(mode, "check") == 0) {
        struct Case { int W, H; };
        const Case shapes[] = {
            {640, 480}, {1280, 720}, {1920, 1080}, {3840, 2160},
            {16, 3}, {36, 4}, {64, 1}, {100, 100}, {320, 240}, {720, 479},
            {4096, 64}, {16, 17}, {8, 1}, {8, 4000}, {64, 60}, {128, 128}
        };
        for (const Case& c : shapes) {
            const int W = c.W, H = c.H;
            const size_t N = (size_t)W * H;
            std::vector<uint8_t> img(N);
            unsigned st = 999u + (unsigned)W;
            for (size_t i = 0; i < N; ++i) { st = st * 1664525u + 1013904223u; img[i] = (uint8_t)((st >> 16) & 255); }
            uint8_t* dR = nullptr; size_t rstep = 0;
            CKV(cudaMallocPitch(&dR, &rstep, W, H));
            CKV(cudaMemcpy2D(dR, rstep, img.data(), W, W, H, cudaMemcpyHostToDevice));
            gpu_gaussian(dR, rstep, dR, rstep, W, H, 15, 0.f);
            CKV(cudaDeviceSynchronize());
            std::vector<uint8_t> ref(N);
            CKV(cudaMemcpy2D(ref.data(), W, dR, rstep, W, H, cudaMemcpyDeviceToHost));
            cudaFree(dR);

            const int THs[] = {32, 96, 192};
            const int ths[] = {64, 192};
            for (int ti = 0; ti < 3; ++ti) {
                for (int hi = 0; hi < 2; ++hi) {
                    const int G = coopGrid(THs[ti], ths[hi]);
                    if (!G) continue;
                    for (int kind = 0; kind < 2; ++kind) {
                        uint8_t* dI = nullptr; size_t istep = 0;
                        CKV(cudaMallocPitch(&dI, &istep, W, H));
                        CKV(cudaMemcpy2D(dI, istep, img.data(), W, W, H, cudaMemcpyHostToDevice));
                        int rc = (kind == 0) ? launchCoop(dI, istep, W, H, THs[ti], ths[hi], G)
                                             : launchMc(dI, istep, W, H, THs[ti], ths[hi]);
                        CKV(cudaDeviceSynchronize());
                        if (rc) { printf("  %5dx%-5d T%-3d t%-3d %s ERR rc=%d\n", W, H, THs[ti], ths[hi], kind ? "MC" : "CO", rc); cudaFree(dI); continue; }
                        std::vector<uint8_t> out(N);
                        CKV(cudaMemcpy2D(out.data(), W, dI, istep, W, H, cudaMemcpyDeviceToHost));
                        int bad = 0, md = 0, first = -1;
                        for (size_t i = 0; i < N; ++i)
                            if (out[i] != ref[i]) { if (first < 0) first = (int)i; ++bad; md = max(md, abs((int)out[i] - (int)ref[i])); }
                        printf("  %5dx%-5d T%-3d t%-3d %s bad=%d md=%d%s\n", W, H, THs[ti], ths[hi], kind ? "MC" : "CO", bad, md,
                               bad ? (std::string(" first=") + std::to_string(first)).c_str() : "");
                        if (bad) ++badTotal;
                        cudaFree(dI);
                    }
                }
            }
            fflush(stdout);
        }
        printf(badTotal ? "CHECK_FAIL bad=%d\n" : "CHECK_OK\n", badTotal);
        return badTotal ? 1 : 0;
    }

    enum { V0 = 0, OOP = 1, COOP = 2, MC = 3 };
    struct Var { int kind, TH, th; const char* name; };
    const Var vs[] = {
        {V0,    0,   0, "V0ip2L"},
        {OOP,   8, 192, "oop8/192"},
        {OOP,  16, 192, "oop16/192"},
        {OOP,  24, 192, "oop24/192"},
        {OOP,  32, 192, "oop32/192"},
        {OOP,  96,  64, "oop96/64"},
        {COOP, 32,  64, "C32/64"},
        {COOP, 96,  64, "C96/64"},
        {COOP,192,  64, "C192/64"},
        {MC,   32, 192, "M32/192"},
        {MC,   96,  64, "M96/64"},
    };
    const int nV = sizeof(vs) / sizeof(vs[0]);
    // 全局预热：先把最大尺寸的空转跑满，时钟到 1800 附近再开始测（r49 教训）
    {
        const size_t NW = 3840, NH = 2160;
        uint8_t *wp = nullptr, *wq = nullptr; size_t wps = 0, wqs = 0;
        if (cudaMallocPitch(&wp, &wps, NW, NH) == cudaSuccess &&
            cudaMallocPitch(&wq, &wqs, NW, NH) == cudaSuccess) {
            for (int i = 0; i < 120; ++i) launchOop(wp, wps, wq, wqs, (int)NW, (int)NH, 96, 64);
            cudaDeviceSynchronize();
        }
        if (wp) cudaFree(wp); if (wq) cudaFree(wq);
    }
    struct Case { int W, H; };
    const Case perf[] = {{640, 480}, {1280, 720}, {1920, 1080}, {3840, 2160}};
    for (const Case& c : perf) {
        const int W = c.W, H = c.H;
        const size_t N = (size_t)W * H;
        std::vector<uint8_t> img(N);
        unsigned st = 777u;
        for (size_t i = 0; i < N; ++i) { st = st * 1664525u + 1013904223u; img[i] = (uint8_t)((st >> 16) & 255); }
        uint8_t *dI = nullptr, *dO = nullptr;
        size_t istep = 0, ostep = 0;
        CK(cudaMallocPitch(&dI, &istep, W, H));
        CK(cudaMallocPitch(&dO, &ostep, W, H));
        CK(cudaMemcpy2D(dI, istep, img.data(), W, W, H, cudaMemcpyHostToDevice));
        const int reps = (N > 4000000) ? 12 : 40;
        cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb);

        for (int i = 0; i < 300; ++i) launchOop(dI, istep, dO, ostep, W, H, 96, 64);
        CK(cudaDeviceSynchronize());
        const double clk0 = gpuClk();

        float bestv[16]; for (int i = 0; i < nV; ++i) bestv[i] = 1e9f;
        for (int round = 0; round < 4; ++round) {
            for (int i = 0; i < nV; ++i) {
                const int idx = (i + round * 3) % nV;
                const Var& v = vs[idx];
                for (int r = 0; r < reps; ++r) {
                    if (r) cudaMemcpy2D(dI, istep, img.data(), W, W, H, cudaMemcpyHostToDevice);
                    cudaEventRecord(ea);
                    int rc = 0;
                    if (v.kind == V0)        gpu_gaussian(dI, istep, dI, istep, W, H, 15, 0.f);
                    else if (v.kind == OOP)  launchOop(dI, istep, dO, ostep, W, H, v.TH, v.th);
                    else if (v.kind == COOP) rc = launchCoop(dI, istep, W, H, v.TH, v.th, coopGrid(v.TH, v.th));
                    else                     rc = launchMc(dI, istep, W, H, v.TH, v.th);
                    cudaEventRecord(eb); cudaEventSynchronize(eb);
                    if (rc) break;
                    float ms; cudaEventElapsedTime(&ms, ea, eb);
                    if (ms < bestv[idx]) bestv[idx] = ms;
                }
            }
        }
        const double clk1 = gpuClk();
        printf("%4dx%-4d clk %.0f->%.0f", W, H, clk0, clk1);
        for (int i = 0; i < nV; ++i) printf("  %s=%.4f", vs[i].name, bestv[i]);
        printf("\n"); fflush(stdout);
        cudaFree(dI); cudaFree(dO);
    }
    if (g_tmp) cudaFree(g_tmp);
    printf("SWEEP_DONE\n");
    return 0;
}
