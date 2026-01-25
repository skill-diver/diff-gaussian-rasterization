#include "auxiliary.h"
#include "adam.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// step on a grid of size (N, M)
// N is always number of gaussians
__global__
void adamUpdateCUDA(
    float* __restrict__ param,
    const float* __restrict__ param_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const bool* tiles_touched,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const uint32_t N,
    const uint32_t M) {

    auto p_idx = cg::this_grid().thread_rank();
    const uint32_t g_idx = p_idx / M;
    if (g_idx >= N) return;
    if (tiles_touched[g_idx]) {
        float register_param_grad = param_grad[p_idx];
        float register_exp_avg = exp_avg[p_idx];
        float register_exp_avg_sq = exp_avg_sq[p_idx];
        register_exp_avg = b1 * register_exp_avg + (1.0f - b1) * register_param_grad;
        register_exp_avg_sq = b2 * register_exp_avg_sq + (1.0f - b2) * register_param_grad * register_param_grad;
        float step = -lr * register_exp_avg / (sqrt(register_exp_avg_sq) + eps);

        param[p_idx] += step;
        exp_avg[p_idx] = register_exp_avg;
        exp_avg_sq[p_idx] = register_exp_avg_sq;
    }
}

__global__
void adamUpdateIndexedCUDA(
    float* __restrict__ param,
    const float* __restrict__ param_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const int* __restrict__ active_indices,
    const uint32_t K,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const uint32_t N,
    const uint32_t M) {

    const uint32_t p_idx = cg::this_grid().thread_rank();
    const uint32_t total = K * M;
    if (p_idx >= total) return;
    const uint32_t k_idx = p_idx / M;
    const int g_idx = active_indices[k_idx];
    if (g_idx < 0 || static_cast<uint32_t>(g_idx) >= N) return;

    const uint32_t row_offset = static_cast<uint32_t>(g_idx) * M;
    const uint32_t param_idx = row_offset + (p_idx - k_idx * M);

    float register_param_grad = param_grad[param_idx];
    float register_exp_avg = exp_avg[param_idx];
    float register_exp_avg_sq = exp_avg_sq[param_idx];
    register_exp_avg = b1 * register_exp_avg + (1.0f - b1) * register_param_grad;
    register_exp_avg_sq = b2 * register_exp_avg_sq + (1.0f - b2) * register_param_grad * register_param_grad;
    float step = -lr * register_exp_avg / (sqrt(register_exp_avg_sq) + eps);

    param[param_idx] += step;
    exp_avg[param_idx] = register_exp_avg;
    exp_avg_sq[param_idx] = register_exp_avg_sq;
}

void ADAM::adamUpdate(
    float* param,
    const float* param_grad,
    float* exp_avg,
    float* exp_avg_sq,
    const bool* tiles_touched,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const uint32_t N,
    const uint32_t M) {

    const uint32_t cnt = N * M;
    adamUpdateCUDA<<<(cnt + 255) / 256, 256>>> (
        param,
        param_grad,
        exp_avg,
        exp_avg_sq,
        tiles_touched,
        lr,
        b1,
        b2,
        eps,
        N,
        M
    );
}

void ADAM::adamUpdateIndexed(
    float* param,
    const float* param_grad,
    float* exp_avg,
    float* exp_avg_sq,
    const int* active_indices,
    const uint32_t K,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const uint32_t N,
    const uint32_t M) {

    if (K == 0 || M == 0) return;
    const uint32_t cnt = K * M;
    adamUpdateIndexedCUDA<<<(cnt + 255) / 256, 256>>> (
        param,
        param_grad,
        exp_avg,
        exp_avg_sq,
        active_indices,
        K,
        lr,
        b1,
        b2,
        eps,
        N,
        M
    );
}
