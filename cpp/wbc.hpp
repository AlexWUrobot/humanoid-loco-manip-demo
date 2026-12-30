// C++17 / Eigen port of hlm/robot.py + hlm/wbc.py (task-priority whole-body controller).
// Header-only so it can be dropped into a ros2_control controller or a real-time thread.
// No dynamic allocation in the hot path beyond Eigen's fixed-capacity dynamic matrices.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <vector>

#include "model_generated.hpp"

namespace hlm {

constexpr int NB = 6;
constexpr int NJ = kNumJoints;
constexpr int NV = NB + NJ;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using VecV = Eigen::Matrix<double, NV, 1>;
using MatX = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 48, NV>;  // <= 48 task rows
using VecX = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 48, 1>;
using Mat3V = Eigen::Matrix<double, 3, NV>;

inline Mat3 skew(const Vec3& v) {
    Mat3 S;
    S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return S;
}
inline Mat3 axis_angle(const Vec3& a, double th) {
    Mat3 K = skew(a);
    return Mat3::Identity() + std::sin(th) * K + (1 - std::cos(th)) * K * K;
}
inline Vec3 so3_log(const Mat3& R) {
    double c = std::clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0), th = std::acos(c);
    Vec3 v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (th < 1e-6) return 0.5 * v;
    return th / (2 * std::sin(th)) * v;  // (near-pi branch not needed for small tracking errors)
}

struct Kin {
    Vec3 base_pos;
    Mat3 base_R;
    std::array<Vec3, NJ> o, a;
    std::array<Mat3, NJ> R;
};

class Humanoid {
   public:
    Humanoid() {
        double m = kPelvisMass;
        for (int i = 0; i < NJ; ++i) m += kJoints[i].mass;
        total_mass = m;
        chain.setZero();
        for (int i = 0; i < NJ; ++i)
            for (int k = i; k >= 0; k = kJoints[k].parent) chain(i, k) = 1.0;
    }
    void fk(const Vec3& bp, const Mat3& bR, const double* q, Kin& k) const {
        k.base_pos = bp;
        k.base_R = bR;
        for (int i = 0; i < NJ; ++i) {
            const auto& J = kJoints[i];
            const Mat3& Rp = J.parent < 0 ? bR : k.R[J.parent];
            const Vec3& pp = J.parent < 0 ? bp : k.o[J.parent];
            Vec3 org(J.origin[0], J.origin[1], J.origin[2]), ax(J.axis[0], J.axis[1], J.axis[2]);
            k.o[i] = pp + Rp * org;
            k.a[i] = Rp * ax;
            k.R[i] = Rp * axis_angle(ax, q[i]);
        }
    }
    Vec3 frame_pos(const Kin& k, int link, const double* off) const {
        return k.o[link] + k.R[link] * Vec3(off[0], off[1], off[2]);
    }
    void jac_point(const Kin& k, int link, const Vec3& p, Mat3V& J) const {
        J.setZero();
        J.block<3, 3>(0, 0).setIdentity();
        J.block<3, 3>(0, 3) = -skew(p - k.base_pos);
        for (int j = link; j >= 0; j = kJoints[j].parent) J.col(NB + j) = k.a[j].cross(p - k.o[j]);
    }
    void jac_rot(const Kin& k, int link, Mat3V& J) const {
        J.setZero();
        J.block<3, 3>(0, 3).setIdentity();
        for (int j = link; j >= 0; j = kJoints[j].parent) J.col(NB + j) = k.a[j];
    }
    Vec3 com(const Kin& k, std::array<Vec3, NJ>* coms = nullptr) const {
        Vec3 s = kPelvisMass * k.base_pos;
        for (int i = 0; i < NJ; ++i) {
            Vec3 c = k.o[i] + k.R[i] * Vec3(kJoints[i].com[0], kJoints[i].com[1], kJoints[i].com[2]);
            if (coms) (*coms)[i] = c;
            s += kJoints[i].mass * c;
        }
        return s / total_mass;
    }
    void jac_com(const Kin& k, Mat3V& J, Vec3& c) const {
        std::array<Vec3, NJ> coms;
        c = com(k, &coms);
        J.setZero();
        J.block<3, 3>(0, 0).setIdentity();
        J.block<3, 3>(0, 3) = -skew(c - k.base_pos);
        // subtree first moments, accumulated leaf -> root (joints are topologically ordered)
        std::array<Vec3, NJ> S;
        std::array<double, NJ> M;
        for (int i = 0; i < NJ; ++i) { S[i] = kJoints[i].mass * coms[i]; M[i] = kJoints[i].mass; }
        for (int i = NJ - 1; i >= 0; --i)
            if (kJoints[i].parent >= 0) { S[kJoints[i].parent] += S[i]; M[kJoints[i].parent] += M[i]; }
        for (int j = 0; j < NJ; ++j) J.col(NB + j) = k.a[j].cross(S[j] - M[j] * k.o[j]) / total_mass;
    }
    double total_mass;
    Eigen::Matrix<double, NJ, NJ> chain;
};

struct Refs {
    Vec3 foot[2], foot_vel[2];  // 0 = left, 1 = right
    Vec3 com, com_vel;
    bool has_hand = false;
    Vec3 hand, hand_vel;        // right hand
};

struct Level {
    MatX J;
    VecX xd;
    double damping;
};

// Solver backend switch (benchmarked in bench_wbc): SVD is the textbook form,
// Cholesky + QR is the fast path. Both give the same dq to ~1e-10.
inline bool& use_svd() { static bool v = false; return v; }

inline MatX damped_pinv_svd(const MatX& A, double lam) {
    Eigen::JacobiSVD<MatX> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    VecX s = svd.singularValues();
    VecX si = s.array() / (s.array().square() + lam * lam);
    return svd.matrixV() * si.asDiagonal() * svd.matrixU().transpose();
}

inline MatX null_projector_svd(const MatX& A, double rtol = 1e-6) {
    Eigen::JacobiSVD<MatX> svd(A, Eigen::ComputeFullV);
    const auto& s = svd.singularValues();
    int r = 0;
    double smax = s.size() ? std::max(s(0), 1e-12) : 1e-12;
    for (int i = 0; i < s.size(); ++i) r += s(i) > rtol * smax;
    MatX Vn = svd.matrixV().rightCols(A.cols() - r);
    return Vn * Vn.transpose();
}

// Damped least-squares inverse  J^T (J J^T + lam^2 I)^-1  -- algebraically identical
// to V diag(s / (s^2 + lam^2)) U^T, but a Cholesky solve instead of an SVD.
inline MatX damped_pinv(const MatX& A, double lam) {
    if (use_svd()) return damped_pinv_svd(A, lam);
    MatX G = A * A.transpose();
    G.diagonal().array() += lam * lam;
    Eigen::LLT<MatX> llt(G);
    return (llt.solve(A)).transpose();  // (G^-1 A)^T = A^T G^-1 (G symmetric)
}

// Projector onto null(A) from a column-pivoted QR of A^T (rank-revealing),
// instead of a full SVD: the trailing columns of Q span the null space.
inline MatX null_projector(const MatX& A, double rtol = 1e-6) {
    if (use_svd()) return null_projector_svd(A, rtol);
    const int n = (int)A.cols();
    if (A.rows() == 0) return MatX::Identity(n, n);
    Eigen::ColPivHouseholderQR<MatX> qr(A.transpose());
    qr.setThreshold(rtol);
    const int r = (int)qr.rank();
    MatX Q = qr.householderQ();
    MatX Vn = Q.rightCols(n - r);
    return Vn * Vn.transpose();
}

class WholeBodyController {
   public:
    Humanoid robot;
    GainsDef g;
    double lower[NJ], upper[NJ];
    WholeBodyController() {
        for (int i = 0; i < NJ; ++i) { lower[i] = kJoints[i].lower; upper[i] = kJoints[i].upper; }
    }

    // Builds the 4-level stack (same as WholeBodyController.build_levels in Python).
    void build_levels(const Kin& k, const double* q, const Refs& ref, std::vector<Level>& L) const {
        L.clear();
        Mat3V Jp, Jr;
        Level feet{MatX(12, NV), VecX(12), 1e-4};
        const int links[2] = {kFrame_l_sole_link, kFrame_r_sole_link};
        const double* offs[2] = {kFrame_l_sole_off, kFrame_r_sole_off};
        for (int s = 0; s < 2; ++s) {
            Vec3 p = robot.frame_pos(k, links[s], offs[s]);
            robot.jac_point(k, links[s], p, Jp);
            robot.jac_rot(k, links[s], Jr);
            feet.J.block(6 * s, 0, 3, NV) = Jp;
            feet.J.block(6 * s + 3, 0, 3, NV) = Jr;
            feet.xd.segment<3>(6 * s) = ref.foot_vel[s] + g.foot * (ref.foot[s] - p);
            feet.xd.segment<3>(6 * s + 3) = g.foot * so3_log(k.R[links[s]].transpose());  // R_des = I
        }
        L.push_back(feet);

        Mat3V Jc;
        Vec3 c;
        robot.jac_com(k, Jc, c);
        Level com{MatX(Jc), VecX(ref.com_vel + g.com * (ref.com - c)), 1e-3};
        L.push_back(com);

        int m3 = ref.has_hand ? 6 : 3;
        Level l3{MatX(m3, NV), VecX(m3), 3e-3};
        Mat3V Jb = Mat3V::Zero();
        Jb.block<3, 3>(0, 3).setIdentity();
        l3.J.topRows(3) = Jb;
        l3.xd.head<3>() = g.pelvis * so3_log(k.base_R.transpose());
        if (ref.has_hand) {
            Vec3 h = robot.frame_pos(k, kFrame_r_hand_link, kFrame_r_hand_off);
            robot.jac_point(k, kFrame_r_hand_link, h, Jp);
            Vec3 vh = ref.hand_vel + g.hand * (ref.hand - h);
            double nv = vh.norm();
            if (nv > g.hand_vmax) vh *= g.hand_vmax / nv;
            l3.J.bottomRows(3) = Jp;
            l3.xd.tail<3>() = vh;
        }
        L.push_back(l3);

        Level post{MatX::Zero(NJ, NV), VecX(NJ), 1e-2};
        for (int i = 0; i < NJ; ++i) {
            post.J(i, NB + i) = 1.0;
            post.xd(i) = g.posture * (kQNominal[i] - q[i]);
        }
        L.push_back(post);
    }

    // Strict hierarchy with exact augmented-Jacobian projectors + saturate-and-resolve.
    VecV solve(const std::vector<Level>& L, const double* q, double dt, int* n_locked = nullptr) const {
        bool freev[NV];
        for (int i = 0; i < NV; ++i) freev[i] = true;
        VecV dq_fixed = VecV::Zero(), dq = VecV::Zero();
        int locked = 0;
        for (int it = 0; it < 4; ++it) {
            std::vector<int> f;
            for (int i = 0; i < NV; ++i) if (freev[i]) f.push_back(i);
            const int nf = (int)f.size();
            VecX dqf = VecX::Zero(nf);
            MatX N = MatX::Identity(nf, nf);
            MatX Jaug(0, nf);
            for (size_t l = 0; l < L.size(); ++l) {
                const MatX& J = L[l].J;
                MatX Jf(J.rows(), nf);
                for (int c = 0; c < nf; ++c) Jf.col(c) = J.col(f[c]);
                VecX xd = L[l].xd;
                for (int c = 0; c < NV; ++c) if (!freev[c]) xd -= J.col(c) * dq_fixed(c);
                MatX Jn = Jf * N;
                MatX P = damped_pinv(Jn, L[l].damping);
                dqf += P * (xd - Jf * dqf);
                if (l + 1 < L.size()) {
                    MatX tmp(Jaug.rows() + Jf.rows(), nf);
                    tmp << Jaug, Jf;
                    Jaug = tmp;
                    N = null_projector(Jaug);
                }
            }
            dq = dq_fixed;
            for (int c = 0; c < nf; ++c) dq(f[c]) = dqf(c);
            bool viol = false;
            for (int j = 0; j < NJ; ++j) {
                if (!freev[NB + j]) continue;
                double qn = q[j] + dq(NB + j) * dt;
                if (qn > upper[j] + 1e-9 || qn < lower[j] - 1e-9) {
                    double lim = qn > upper[j] ? upper[j] : lower[j];
                    dq_fixed(NB + j) = (lim - q[j]) / dt;
                    freev[NB + j] = false;
                    ++locked;
                    viol = true;
                }
            }
            if (!viol) break;
        }
        if (n_locked) *n_locked = locked;
        return dq;
    }
};

}  // namespace hlm
