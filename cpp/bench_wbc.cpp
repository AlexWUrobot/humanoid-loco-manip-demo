// Checks the C++ WBC against Python-generated test vectors, then measures
// per-tick latency (the number that decides whether it fits a 1 kHz loop).
//
//   ./bench_wbc test_vectors.txt [--csv out.csv]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "wbc.hpp"

using namespace hlm;

struct Case {
    double q[NJ];
    Vec3 base;
    Mat3 R;
    Refs ref;
    double dt;
    VecV dq_expected;
};

static std::vector<Case> load(const char* path) {
    std::ifstream in(path);
    std::vector<Case> cases;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        Case c;
        auto rd = [&](double& x) { s >> x; };
        auto rv = [&](Vec3& v) { rd(v.x()); rd(v.y()); rd(v.z()); };
        for (double& x : c.q) rd(x);
        rv(c.base);
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) rd(c.R(i, j));
        rv(c.ref.foot[0]); rv(c.ref.foot[1]); rv(c.ref.foot_vel[0]); rv(c.ref.foot_vel[1]);
        rv(c.ref.com); rv(c.ref.com_vel);
        double hh; rd(hh); c.ref.has_hand = hh > 0.5;
        rv(c.ref.hand); rv(c.ref.hand_vel);
        rd(c.dt);
        for (int i = 0; i < NV; ++i) rd(c.dq_expected(i));
        if (s) cases.push_back(c);
    }
    return cases;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "test_vectors.txt";
    std::string csv;
    for (int i = 2; i < argc; ++i) if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
    auto cases = load(path);
    if (cases.empty()) { std::printf("no test vectors in %s (run gen_from_python.py)\n", path); return 1; }

    WholeBodyController wbc;
    Kin k;
    std::vector<Level> L;
    FILE* f = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w");
    if (f) std::fprintf(f, "impl,mean_us,p50_us,p99_us\n");
    double worst = 0;
    for (int backend = 0; backend < 2; ++backend) {
        use_svd() = backend == 0;
        const char* name = backend == 0 ? "cpp_eigen_svd" : "cpp_eigen_cholesky_qr";
        double max_err = 0;
        for (auto& c : cases) {
            wbc.robot.fk(c.base, c.R, c.q, k);
            wbc.build_levels(k, c.q, c.ref, L);
            VecV dq = wbc.solve(L, c.q, c.dt);
            max_err = std::max(max_err, (dq - c.dq_expected).cwiseAbs().maxCoeff());
        }
        worst = std::max(worst, max_err);
        std::printf("[%s] check: %zu random whole-body states, C++ vs Python max |dq| error = %.2e  [%s]\n",
                    name, cases.size(), max_err, max_err < 1e-6 ? "ok" : "FAIL");
        // latency: full tick = FK + Jacobians + 4-level hierarchy solve
        std::vector<double> us;
        const int reps = 20000;
        us.reserve(reps);
        for (int r = 0; r < reps; ++r) {
            auto& c = cases[r % cases.size()];
            auto t0 = std::chrono::steady_clock::now();
            wbc.robot.fk(c.base, c.R, c.q, k);
            wbc.build_levels(k, c.q, c.ref, L);
            VecV dq = wbc.solve(L, c.q, c.dt);
            auto t1 = std::chrono::steady_clock::now();
            if (dq(0) == 12345.0) std::printf(" ");  // keep the optimiser honest
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        double mean = 0;
        for (double u : us) mean += u / us.size();
        double p50 = us[us.size() / 2], p99 = us[us.size() * 99 / 100], mx = us.back();
        std::printf("[%s] WBC tick (FK + Jacobians + 4-level solve, 28 DoF): mean %.1f us | p50 %.1f | p99 %.1f | max %.1f\n",
                    name, mean, p50, p99, mx);
        if (f) std::fprintf(f, "%s,%.3f,%.3f,%.3f\n", name, mean, p50, p99);
    }
    if (f) std::fclose(f);
    double max_err = worst;
    return max_err < 1e-6 ? 0 : 1;
}
