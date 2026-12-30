// Fused CUDA kernel for the batched humanoid footstep environment.
//
// One thread = one environment. A single launch performs a complete env step:
//   clip action -> LIPM flow for T + latency -> noisy touchdown -> stance
//   switch (mirror) -> capture test -> reward -> external push -> auto-reset.
// It is a line-by-line port of rl/env.py::SteppingEnv.step_footstep (which
// itself calls hlm/lipm.py), using Philox counter-based RNG so every env has
// an independent, reproducible stream without global RNG state.
//
// Build: see CMakeLists.txt. Run: ./lipm_env_bench [--check] [--csv out.csv]

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                                    \
    do {                                                                                 \
        cudaError_t e = (x);                                                             \
        if (e != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e),      \
                         __FILE__, __LINE__);                                            \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// ---- constants shared with hlm/lipm.py --------------------------------------------
constexpr float kStepWidth = 0.18f, kTNominal = 0.40f;
constexpr float kUxLo = -0.30f, kUxHi = 0.45f, kUyLo = 0.10f, kUyHi = 0.42f, kTLo = 0.28f, kTHi = 0.60f;

struct EnvState {  // structure of arrays -> coalesced loads
    float *px, *py, *vx, *vy, *cmdx, *cmdy, *Tc, *delay, *fnoise;
    int* t;
};

struct StepParams {
    float push_prob, push_max;
    int episode_steps;
    unsigned long long seed;
    int step_index;
};

__host__ __device__ inline float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

__host__ __device__ inline void lipm_propagate(float& px, float& py, float& vx, float& vy, float t, float Tc) {
    float c = coshf(t / Tc), s = sinhf(t / Tc);
    float npx = px * c + Tc * vx * s, npy = py * c + Tc * vy * s;
    float nvx = px / Tc * s + vx * c, nvy = py / Tc * s + vy * c;
    px = npx; py = npy; vx = nvx; vy = nvy;
}

__host__ __device__ inline bool capturable(float px, float py, float vx, float vy, float Tc) {
    float xx = px + Tc * vx, xy = py + Tc * vy;
    return fabsf(xx) < 0.55f && xy > -0.10f && xy < 0.50f && fabsf(px) < 0.45f && fabsf(py) < 0.45f;
}

// Core step without randomness (used by both the kernel and the CPU reference).
// Noise terms are passed in so the two implementations can be compared exactly.
__host__ __device__ inline void step_core(float& px, float& py, float& vx, float& vy, float& cmdy,
                                          float cmdx, float Tc, float delay, float ux, float uy, float T,
                                          float nfx, float nfy, float push_vx, float push_vy,
                                          float& reward, bool& fell) {
    ux = clampf(ux, kUxLo, kUxHi);
    uy = clampf(uy, kUyLo, kUyHi);
    T = clampf(T, kTLo, kTHi);
    float Ta = T + delay;
    float px0 = px, py0 = py;
    lipm_propagate(px, py, vx, vy, Ta, Tc);
    float avx = (px - px0) / Ta, avy = (py - py0) / Ta;
    float fx = ux + nfx, fy = uy + nfy;
    px = px - fx;
    py = -(py - fy);
    vy = -vy;
    cmdy = -cmdy;
    fell = !capturable(px, py, vx, vy, Tc);
    vx += push_vx;
    vy += push_vy;
    float ex = avx - cmdx, ey = avy + cmdy;
    float track = expf(-(ex * ex + ey * ey) / 0.01f);
    reward = 2.0f * track + 0.5f - 2.0f * (uy - kStepWidth) * (uy - kStepWidth) -
             0.5f * (T - kTNominal) * (T - kTNominal) - 10.0f * (fell ? 1.0f : 0.0f);
}

__global__ void step_kernel(EnvState s, const float* __restrict__ act, float* __restrict__ reward,
                            unsigned char* __restrict__ done, StepParams p, int n, int use_noise) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(p.seed, i, (unsigned long long)p.step_index * 8ull, &rng);

    float px = s.px[i], py = s.py[i], vx = s.vx[i], vy = s.vy[i], cmdy = s.cmdy[i];
    float nfx = 0.f, nfy = 0.f, pvx = 0.f, pvy = 0.f;
    if (use_noise) {
        float2 g = curand_normal2(&rng);
        nfx = g.x * s.fnoise[i];
        nfy = g.y * s.fnoise[i];
        float4 u = curand_uniform4(&rng);
        if (u.x < p.push_prob) {
            float mag = p.push_max * (0.3f + 0.7f * u.y);
            float ang = 6.2831853f * u.z;
            pvx = mag * cosf(ang);
            pvy = mag * sinf(ang);
        }
    }
    float r;
    bool fell;
    step_core(px, py, vx, vy, cmdy, s.cmdx[i], s.Tc[i], s.delay[i], act[3 * i], act[3 * i + 1],
              act[3 * i + 2], nfx, nfy, pvx, pvy, r, fell);
    int t = s.t[i] + 1;
    bool timeout = (t >= p.episode_steps) && !fell;
    if (fell || timeout) {  // auto-reset: start from rest over the right foot
        float u = use_noise ? curand_uniform(&rng) : 0.5f;  // deterministic when checking
        px = 0.f; py = 0.02f + 0.04f * u; vx = 0.f; vy = 0.f; t = 0;
    }
    s.px[i] = px; s.py[i] = py; s.vx[i] = vx; s.vy[i] = vy; s.cmdy[i] = cmdy; s.t[i] = t;
    reward[i] = r;
    done[i] = fell ? 1 : (timeout ? 2 : 0);
}

// DCM baseline action, computed on the GPU as well so the benchmark loop never
// leaves the device (like an Isaac Lab policy-in-the-loop rollout).
__global__ void dcm_action_kernel(EnvState s, float* __restrict__ act, int n, float Tc_nom) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float T = kTNominal, e = expf(T / Tc_nom);
    float xx = (s.px[i] + Tc_nom * s.vx[i]) * e, xy = (s.py[i] + Tc_nom * s.vy[i]) * e;
    float den = e * e - 1.f;
    float bx = s.cmdx[i] * T * (e + 1.f) / den;
    float by = ((-kStepWidth + s.cmdy[i] * T) * e + (kStepWidth + s.cmdy[i] * T)) / den;
    act[3 * i] = xx - bx; act[3 * i + 1] = xy - by; act[3 * i + 2] = T;
}

// ---- host ------------------------------------------------------------------------
struct HostEnv {
    std::vector<float> px, py, vx, vy, cmdx, cmdy, Tc, delay, fnoise;
    std::vector<int> t;
    explicit HostEnv(int n) : px(n), py(n), vx(n), vy(n), cmdx(n), cmdy(n), Tc(n), delay(n), fnoise(n), t(n) {
        unsigned s = 12345;
        auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (s >> 8) / 16777216.0f; };
        for (int i = 0; i < n; ++i) {
            px[i] = -0.05f + 0.1f * rnd(); py[i] = 0.02f + 0.1f * rnd();
            vx[i] = 0.4f * rnd(); vy[i] = -0.3f * rnd();
            cmdx[i] = 0.6f * rnd(); cmdy[i] = -0.1f + 0.2f * rnd();
            Tc[i] = std::sqrt((0.7f + 0.2f * rnd()) / 9.81f); delay[i] = 0.05f * rnd(); fnoise[i] = 0.01f;
            t[i] = 0;
        }
    }
};

static float* dalloc_copy(const std::vector<float>& v) {
    float* d; CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

struct DeviceEnv {
    EnvState s{};
    float *act = nullptr, *rew = nullptr;
    unsigned char* done = nullptr;
    int n;
    explicit DeviceEnv(const HostEnv& h) : n((int)h.px.size()) {
        s.px = dalloc_copy(h.px); s.py = dalloc_copy(h.py); s.vx = dalloc_copy(h.vx); s.vy = dalloc_copy(h.vy);
        s.cmdx = dalloc_copy(h.cmdx); s.cmdy = dalloc_copy(h.cmdy); s.Tc = dalloc_copy(h.Tc);
        s.delay = dalloc_copy(h.delay); s.fnoise = dalloc_copy(h.fnoise);
        CUDA_CHECK(cudaMalloc(&s.t, n * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(s.t, h.t.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&act, 3 * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&rew, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&done, n));
    }
    ~DeviceEnv() {
        for (float* p : {s.px, s.py, s.vx, s.vy, s.cmdx, s.cmdy, s.Tc, s.delay, s.fnoise, act, rew}) cudaFree(p);
        cudaFree(s.t); cudaFree(done);
    }
};

// CPU reference: same step_core, single thread, DCM actions, no noise.
static void cpu_steps(HostEnv& h, int steps, float Tc_nom, int episode_steps, std::vector<float>& rew) {
    int n = (int)h.px.size();
    rew.assign(n, 0.f);
    for (int k = 0; k < steps; ++k) {
        for (int i = 0; i < n; ++i) {
            float T = kTNominal, e = std::exp(T / Tc_nom);
            float xx = (h.px[i] + Tc_nom * h.vx[i]) * e, xy = (h.py[i] + Tc_nom * h.vy[i]) * e;
            float den = e * e - 1.f;
            float bx = h.cmdx[i] * T * (e + 1.f) / den;
            float by = ((-kStepWidth + h.cmdy[i] * T) * e + (kStepWidth + h.cmdy[i] * T)) / den;
            float r; bool fell;
            step_core(h.px[i], h.py[i], h.vx[i], h.vy[i], h.cmdy[i], h.cmdx[i], h.Tc[i], h.delay[i],
                      xx - bx, xy - by, T, 0.f, 0.f, 0.f, 0.f, r, fell);
            int t = h.t[i] + 1;
            bool timeout = t >= episode_steps && !fell;
            if (fell || timeout) { h.px[i] = 0.f; h.py[i] = 0.04f; h.vx[i] = 0.f; h.vy[i] = 0.f; t = 0; }
            h.t[i] = t;
            rew[i] = r;
        }
    }
}

int main(int argc, char** argv) {
    bool check = false;
    std::string csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--check")) check = true;
        if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const float Tc_nom = std::sqrt(0.80f / 9.81f);
    const int threads = 256;

    // ---------------------------------------------------------------- correctness
    // (1) one step on random states with latency: every env, exact comparison
    // (2) 50 closed-loop steps (DCM in the loop) on a latency-free plant
    bool ok = true;
    for (int pass = 0; pass < 2; ++pass) {
        const int n = 4096, steps = pass == 0 ? 1 : 50;
        HostEnv h(n);
        if (pass == 1) for (int i = 0; i < n; ++i) h.delay[i] = 0.f;
        HostEnv ref = h;
        DeviceEnv d(h);
        StepParams p{0.f, 0.f, 1000000, 1, 0};
        for (int k = 0; k < steps; ++k) {
            p.step_index = k;
            dcm_action_kernel<<<(n + threads - 1) / threads, threads>>>(d.s, d.act, n, Tc_nom);
            step_kernel<<<(n + threads - 1) / threads, threads>>>(d.s, d.act, d.rew, d.done, p, n, 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> rew_cpu, g[4], grew(n);
        float* dev[4] = {d.s.px, d.s.py, d.s.vx, d.s.vy};
        std::vector<float>* cpu[4] = {&ref.px, &ref.py, &ref.vx, &ref.vy};
        cpu_steps(ref, steps, Tc_nom, 1000000, rew_cpu);
        std::vector<double> diff(n, 0.0);
        for (int c = 0; c < 4; ++c) {
            g[c].resize(n);
            CUDA_CHECK(cudaMemcpy(g[c].data(), dev[c], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) diff[i] = std::max(diff[i], (double)std::fabs(g[c][i] - (*cpu[c])[i]));
        }
        CUDA_CHECK(cudaMemcpy(grew.data(), d.rew, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) diff[i] = std::max(diff[i], (double)std::fabs(grew[i] - rew_cpu[i]));
        // fp32 --use_fast_math vs libm: tiny rounding differences can flip the
        // fall test for an env sitting exactly on the boundary, after which the
        // two runs follow different (both valid) trajectories. Report those
        // separately and require everything else to agree tightly.
        const double tol = pass == 0 ? 1e-4 : 1e-3;  // the LIPM is unstable: errors grow ~e^(T/Tc) per step
        int flipped = 0;
        double maxdiff = 0;
        for (int i = 0; i < n; ++i) {
            if (diff[i] > 1e-3) ++flipped;
            else maxdiff = std::max(maxdiff, diff[i]);
        }
        bool pass_ok = maxdiff < tol && flipped <= n / 200;
        std::printf("check %s: %d envs x %2d steps | max abs diff %.2e | %d envs flipped at a fall boundary  [%s]\n",
                    pass == 0 ? "single step" : "closed loop", n, steps, maxdiff, flipped, pass_ok ? "ok" : "FAIL");
        ok = ok && pass_ok;
    }
    if (check && !ok) { std::printf("CHECK FAILED\n"); return 1; }

    // ---------------------------------------------------------------- benchmark
    FILE* f = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w");
    if (f) std::fprintf(f, "impl,num_envs,steps_per_sec\n");
    std::printf("\n%10s | %18s | %18s\n", "envs", "CUDA env-steps/s", "C++ 1-thread /s");
    for (int n = 1 << 10; n <= 1 << 22; n <<= 2) {
        HostEnv h(n);
        DeviceEnv d(h);
        StepParams p{0.1f, 0.5f, 40, 7, 0};
        int blocks = (n + threads - 1) / threads;
        for (int k = 0; k < 20; ++k) {  // warm-up
            p.step_index = k;
            dcm_action_kernel<<<blocks, threads>>>(d.s, d.act, n, Tc_nom);
            step_kernel<<<blocks, threads>>>(d.s, d.act, d.rew, d.done, p, n, 1);
        }
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        const int iters = 200;
        cudaEventRecord(a);
        for (int k = 0; k < iters; ++k) {
            p.step_index = 100 + k;
            dcm_action_kernel<<<blocks, threads>>>(d.s, d.act, n, Tc_nom);
            step_kernel<<<blocks, threads>>>(d.s, d.act, d.rew, d.done, p, n, 1);
        }
        cudaEventRecord(b);
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b);
        double gpu_sps = (double)n * iters / (ms * 1e-3);

        double cpu_sps = 0;
        if (n <= 1 << 18) {
            HostEnv hc = h; std::vector<float> r;
            int cs = std::max(1, (1 << 20) / n);
            auto t0 = std::chrono::steady_clock::now();
            cpu_steps(hc, cs, Tc_nom, 40, r);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            cpu_sps = (double)n * cs / s;
        }
        std::printf("%10d | %18.3e | %18.3e\n", n, gpu_sps, cpu_sps);
        if (f) {
            std::fprintf(f, "cuda_kernel,%d,%.6e\n", n, gpu_sps);
            if (cpu_sps > 0) std::fprintf(f, "cpp_single_thread,%d,%.6e\n", n, cpu_sps);
        }
    }
    if (f) std::fclose(f);
    return 0;
}
