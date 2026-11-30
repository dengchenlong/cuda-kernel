// probe_g640ab: 640x480 原地口径 A/B，强预热 + 多轮交替，排除时钟爬升偏差 (r69)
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

__constant__ float p_cw[31];
static int badTotal = 0;
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA err %s @%d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while(0)

__host__ __device__ __forceinline__ int mfold(int r, int H)
{
    int rr = r; if (rr < 0) rr = -rr; if (rr >= H) rr = 2 * H - 2 - rr;
    return max(0, min(H - 1, rr));
}

template <int K, int TH>
__device__ __forceinline__ void body(const uint8_t* __restrict__ src, size_t sstep,
                                     uint8_t* __restrict__ dst, size_t dstep, int W, int H)
{
    constexpr int HALF = K / 2;
    const int tid  = threadIdx.x;
    const int x0   = (blockIdx.x * blockDim.x + tid) * 4;
    const int y0   = blockIdx.y * TH;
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
            L[j - 1] = lv; Rt[j - 1] = rv;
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
    for (int i = 0; i < K; ++i) { const int ry = mfold(y0 - HALF + i, H); hrow(ry, ld(ry), h[i]); }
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
                int v = __float2int_rn(vv[j]); v = max(0, min(255, v));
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
{ body<K, TH>(src, ss, dst, ds, W, H); }

__global__ void k_copy16(const uint8_t* __restrict__ s, size_t sstep,
                         uint8_t* __restrict__ d, size_t dstep, int W)
{
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    const int y = blockIdx.y;
    const uint8_t* sp = s + (size_t)y * sstep;
    uint8_t* dp = d + (size_t)y * dstep;
    if (x + 16 <= W) *(uint4*)(dp + x) = *(const uint4*)(sp + x);
    else if (x < W) for (int i = x; i < W; ++i) dp[i] = sp[i];
}

static std::vector<float> mk_w(int ksize)
{
    const double sigmaX = 0.15 * ksize + 0.35;
    const double scale2X = -0.125 / (sigmaX * sigmaX);
    const int n2 = (ksize - 1) / 2;
    std::vector<double> halfV(n2 + 1); halfV[n2] = 1.0; double sumHalf = 0.0;
    for (int i = 0, x = 1 - ksize; i < n2; i += 1, x += 2) { const double t = std::exp((double)x * x * scale2X); halfV[i] = t; sumHalf += t; }
    const double sum = 2.0 * sumHalf + 1.0;
    std::vector<float> w(ksize);
    for (int i = 0; i <= n2; ++i) { w[i] = (float)(halfV[i] / sum); w[ksize - 1 - i] = w[i]; }
    return w;
}
static uint8_t* g_tmp = nullptr; static size_t g_tmpSz = 0;
static uint8_t* tmp_get(size_t need)
{
    if (g_tmpSz < need) { if (g_tmp) cudaFree(g_tmp); if (cudaMalloc(&g_tmp, need) != cudaSuccess) return nullptr; g_tmpSz = need; }
    return g_tmp;
}

// 变体：0=V0现状(融合写ws+copy16 kernel)，1=MC(融合写ws+memcpy2DAsync)，2=OOP地板
template <int TH>
static void launchVarT(int which, uint8_t* img, size_t step, uint8_t* dst, size_t dstep,
                       int W, int H, int th, size_t wstep, uint8_t* ws)
{
    const int need = (W + 3) / 4;
    int t = std::min(th, std::max(32, ((need + 31) / 32) * 32));
    dim3 g((W + 4 * t - 1) / (4 * t), (H + TH - 1) / TH);
    if (which == 3) { gpu_gaussian(img, step, dst, dstep, W, H, 15, 0.f);
                      cudaError_t ee = cudaGetLastError();
                      if (ee) printf("ERR3 %s\n", cudaGetErrorString(ee));
                      return; }
    if (which == 2) { k_oop<15, TH, 256, 2><<<g, t>>>(img, step, dst, dstep, W, H); return; }
    k_oop<15, TH, 256, 2><<<g, t>>>(img, step, ws, wstep, W, H);
    if (which == 0) {
        int fth = ((W + 15) / 16 + 31) / 32 * 32; if (fth > 256) fth = 256; if (fth < 32) fth = 32;
        dim3 gc((W + 16 * fth - 1) / (16 * fth), H);
        k_copy16<<<gc, fth>>>(ws, wstep, dst, dstep, W);
    } else {
        cudaMemcpy2DAsync(dst, dstep, ws, wstep, (size_t)W, (size_t)H, cudaMemcpyDeviceToDevice, 0);
    }
}
static void launchVar(int which, uint8_t* img, size_t step, uint8_t* dst, size_t dstep,
                      int W, int H, int TH, int th, size_t wstep, uint8_t* ws)
{
    switch (TH) {
    case 16: launchVarT<16>(which, img, step, dst, dstep, W, H, th, wstep, ws); break;
    case 24: launchVarT<24>(which, img, step, dst, dstep, W, H, th, wstep, ws); break;
    case 32: launchVarT<32>(which, img, step, dst, dstep, W, H, th, wstep, ws); break;
    case 48: launchVarT<48>(which, img, step, dst, dstep, W, H, th, wstep, ws); break;
    case 96: launchVarT<96>(which, img, step, dst, dstep, W, H, th, wstep, ws); break;
    }
}

int main(int argc, char** argv)
{
    CK(cudaFree(0));
    { std::vector<float> w = mk_w(15); CK(cudaMemcpyToSymbol(p_cw, w.data(), sizeof(float) * 15)); }
    const int W = 640, H = 480;
    const size_t N = (size_t)W * H;
    std::vector<uint8_t> img(N);
    unsigned st = 777u;
    for (size_t i = 0; i < N; ++i) { st = st * 1664525u + 311u; img[i] = (uint8_t)((st >> 13) & 255); }

    const size_t wstep = ((size_t)W + 15) & ~(size_t)15;
    uint8_t* ws = tmp_get(wstep * H + 1024);
    uint8_t *dI = nullptr, *dO = nullptr;
    size_t istep = 0, ostep = 0;
    CK(cudaMallocPitch(&dI, &istep, W, H));
    CK(cudaMallocPitch(&dO, &ostep, W, H));
    CK(cudaMemcpy2D(dI, istep, img.data(), W, W, H, cudaMemcpyHostToDevice));

    // 正确性：V0 与 MC 都应与 gpu_gaussian 原地逐位一致
    {
        uint8_t* dR = nullptr; size_t rstep = 0;
        CK(cudaMallocPitch(&dR, &rstep, W, H));
        CK(cudaMemcpy2D(dR, rstep, img.data(), W, W, H, cudaMemcpyHostToDevice));
        gpu_gaussian(dR, rstep, dR, rstep, W, H, 15, 0.f);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> ref(N);
        CK(cudaMemcpy2D(ref.data(), W, dR, rstep, W, H, cudaMemcpyDeviceToHost));
        for (int which = 0; which < 2; ++which) {
            for (int TH : {16, 32, 96}) {
                CK(cudaMemcpy2D(dI, istep, img.data(), W, W, H, cudaMemcpyHostToDevice));
                launchVar(which, dI, istep, dI, istep, W, H, TH, 192, wstep, ws);
                CK(cudaDeviceSynchronize());
                std::vector<uint8_t> out(N);
                CK(cudaMemcpy2D(out.data(), W, dI, istep, W, H, cudaMemcpyDeviceToHost));
                int bad = 0;
                for (size_t i = 0; i < N; ++i) if (out[i] != ref[i]) ++bad;
                printf("correct %s TH%d: bad=%d\n", which ? "MC" : "V0", TH, bad);
            }
        }
        cudaFree(dR);
    }

    // 强预热
    for (int i = 0; i < 800; ++i) launchVar(2, dI, istep, dO, ostep, W, H, 96, 64, wstep, ws);
    CK(cudaDeviceSynchronize());

    struct Cfg { int which, TH, th; const char* name; };
    // which: 0=V0(融合写ws+copy16 kernel), 1=MC(融合写ws+memcpy2D), 2=OOP地板, 3=今日入口(实际走 v4 两遍)
    const Cfg cfgs[] = {
        {3, 0, 0, "gpu_gauss(now)"},
        {0, 32, 192, "V0fuse_T32"}, {1, 32, 192, "MC_T32"},
        {0, 16, 192, "V0fuse_T16"}, {0, 24, 192, "V0fuse_T24"},
        {0, 48, 192, "V0fuse_T48"},
        {2, 32, 192, "OOP_T32"},
    };
    const int nC = sizeof(cfgs) / sizeof(cfgs[0]);
    const int reps = 60;
    cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb);
    float best[16]; for (int i = 0; i < nC; ++i) best[i] = 1e9f;
    for (int round = 0; round < 8; ++round) {
        for (int i = 0; i < nC; ++i) {
            const int idx = (i * 5 + round * 7) % nC;
            const Cfg& cf = cfgs[idx];
            for (int r = 0; r < reps; ++r) {
                if (r) cudaMemcpy2D(dI, istep, img.data(), W, W, H, cudaMemcpyHostToDevice);
                cudaEventRecord(ea);
                launchVar(cf.which, dI, istep, dI, istep, W, H, cf.TH, cf.th, wstep, ws);
                cudaEventRecord(eb); cudaEventSynchronize(eb);
                float ms; cudaEventElapsedTime(&ms, ea, eb);
                if (ms < best[idx]) best[idx] = ms;
            }
        }
    }
    for (int i = 0; i < nC; ++i) printf("  %-9s = %.4f ms\n", cfgs[i].name, best[i]);
    printf("DONE\n");
    return 0;
}
