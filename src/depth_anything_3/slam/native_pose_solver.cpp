#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

extern "C" bool estimate_pose(
    const double* src_pts,
    const double* dst_pts,
    std::int64_t num_points,
    double* rotation_out,
    double* translation_out
) {
    if (num_points < 3 || src_pts == nullptr || dst_pts == nullptr || rotation_out == nullptr || translation_out == nullptr) {
        return false;
    }

    const double* src = src_pts;
    const double* dst = dst_pts;

    double centroid_src[3] = {0.0, 0.0, 0.0};
    double centroid_dst[3] = {0.0, 0.0, 0.0};

    for (std::int64_t i = 0; i < num_points; ++i) {
        centroid_src[0] += src[3 * i + 0];
        centroid_src[1] += src[3 * i + 1];
        centroid_src[2] += src[3 * i + 2];

        centroid_dst[0] += dst[3 * i + 0];
        centroid_dst[1] += dst[3 * i + 1];
        centroid_dst[2] += dst[3 * i + 2];
    }

    const double inv_n = 1.0 / static_cast<double>(num_points);
    for (int j = 0; j < 3; ++j) {
        centroid_src[j] *= inv_n;
        centroid_dst[j] *= inv_n;
    }

    double cross_cov[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

    for (std::int64_t i = 0; i < num_points; ++i) {
        const double xs = src[3 * i + 0] - centroid_src[0];
        const double ys = src[3 * i + 1] - centroid_src[1];
        const double zs = src[3 * i + 2] - centroid_src[2];

        const double xd = dst[3 * i + 0] - centroid_dst[0];
        const double yd = dst[3 * i + 1] - centroid_dst[1];
        const double zd = dst[3 * i + 2] - centroid_dst[2];

        cross_cov[0][0] += xs * xd;
        cross_cov[0][1] += xs * yd;
        cross_cov[0][2] += xs * zd;
        cross_cov[1][0] += ys * xd;
        cross_cov[1][1] += ys * yd;
        cross_cov[1][2] += ys * zd;
        cross_cov[2][0] += zs * xd;
        cross_cov[2][1] += zs * yd;
        cross_cov[2][2] += zs * zd;
    }

    const double Sxx = cross_cov[0][0];
    const double Sxy = cross_cov[0][1];
    const double Sxz = cross_cov[0][2];
    const double Syx = cross_cov[1][0];
    const double Syy = cross_cov[1][1];
    const double Syz = cross_cov[1][2];
    const double Szx = cross_cov[2][0];
    const double Szy = cross_cov[2][1];
    const double Szz = cross_cov[2][2];

    double N[4][4];
    N[0][0] = Sxx + Syy + Szz;
    N[0][1] = Syz - Szy;
    N[0][2] = Szx - Sxz;
    N[0][3] = Sxy - Syx;

    N[1][0] = Syz - Szy;
    N[1][1] = Sxx - Syy - Szz;
    N[1][2] = Sxy + Syx;
    N[1][3] = Szx + Sxz;

    N[2][0] = Szx - Sxz;
    N[2][1] = Sxy + Syx;
    N[2][2] = -Sxx + Syy - Szz;
    N[2][3] = Syz + Szy;

    N[3][0] = Sxy - Syx;
    N[3][1] = Szx + Sxz;
    N[3][2] = Syz + Szy;
    N[3][3] = -Sxx - Syy + Szz;

    double q[4] = {1.0, 0.0, 0.0, 0.0};

    for (int iter = 0; iter < 50; ++iter) {
        double new_q[4] = {0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                new_q[i] += N[i][j] * q[j];
            }
        }

        double norm = std::sqrt(new_q[0] * new_q[0] + new_q[1] * new_q[1] + new_q[2] * new_q[2] + new_q[3] * new_q[3]);
        if (norm < 1e-12) {
            break;
        }
        for (int k = 0; k < 4; ++k) {
            q[k] = new_q[k] / norm;
        }
    }

    const double qw = q[0];
    const double qx = q[1];
    const double qy = q[2];
    const double qz = q[3];

    const double qw2 = qw * qw;
    const double qx2 = qx * qx;
    const double qy2 = qy * qy;
    const double qz2 = qz * qz;

    const double invs = 1.0 / (qw2 + qx2 + qy2 + qz2);

    rotation_out[0] = (qw2 + qx2 - qy2 - qz2) * invs;
    rotation_out[1] = 2.0 * (qx * qy - qw * qz) * invs;
    rotation_out[2] = 2.0 * (qx * qz + qw * qy) * invs;

    rotation_out[3] = 2.0 * (qx * qy + qw * qz) * invs;
    rotation_out[4] = (qw2 - qx2 + qy2 - qz2) * invs;
    rotation_out[5] = 2.0 * (qy * qz - qw * qx) * invs;

    rotation_out[6] = 2.0 * (qx * qz - qw * qy) * invs;
    rotation_out[7] = 2.0 * (qy * qz + qw * qx) * invs;
    rotation_out[8] = (qw2 - qx2 - qy2 + qz2) * invs;

    const double tx = centroid_dst[0] - (rotation_out[0] * centroid_src[0] + rotation_out[1] * centroid_src[1] + rotation_out[2] * centroid_src[2]);
    const double ty = centroid_dst[1] - (rotation_out[3] * centroid_src[0] + rotation_out[4] * centroid_src[1] + rotation_out[5] * centroid_src[2]);
    const double tz = centroid_dst[2] - (rotation_out[6] * centroid_src[0] + rotation_out[7] * centroid_src[1] + rotation_out[8] * centroid_src[2]);

    translation_out[0] = tx;
    translation_out[1] = ty;
    translation_out[2] = tz;

    return true;
}
