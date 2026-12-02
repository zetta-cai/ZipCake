#include <cmath>
#include <tuple>
#include <vector>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels.h"

namespace zipcake_ans_fa2 {

namespace {

inline void check_cuda_bf16_4d(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
    TORCH_CHECK(t.dim() == 4, name, " must be 4D [B, H, S, 128]");
    TORCH_CHECK(t.size(3) == FA_HD, name, " last dim must be 128");
}

inline void check_compressed_kv(
    const torch::Tensor& raw_lo,
    const torch::Tensor& ans_blob,
    const torch::Tensor& ans_offsets,
    const torch::Tensor& dec_lut,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    int64_t prob_bits,
    const char* name) {
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(raw_lo.is_cuda() && raw_lo.is_contiguous() && raw_lo.scalar_type() == torch::kInt32,
                name, " raw_lo must be contiguous CUDA int32");
    TORCH_CHECK(ans_blob.is_cuda() && ans_blob.is_contiguous() && ans_blob.scalar_type() == torch::kInt16,
                name, " ans_blob must be contiguous CUDA int16");
    TORCH_CHECK(ans_offsets.is_cuda() && ans_offsets.is_contiguous() && ans_offsets.scalar_type() == torch::kInt64,
                name, " ans_offsets must be contiguous CUDA int64");
    TORCH_CHECK(dec_lut.is_cuda() && dec_lut.is_contiguous() && dec_lut.scalar_type() == torch::kInt32,
                name, " dec_lut must be contiguous CUDA int32");
    TORCH_CHECK(dec_lut.dim() == 3 && dec_lut.size(0) == B && dec_lut.size(1) == H_kv &&
                dec_lut.size(2) == (1LL << prob_bits),
                name, " dec_lut shape mismatch");
    TORCH_CHECK(raw_lo.dim() == 6 && raw_lo.size(0) == B && raw_lo.size(1) == H_kv &&
                raw_lo.size(2) == num_tiles && raw_lo.size(3) == 4 &&
                raw_lo.size(4) == 16 && raw_lo.size(5) == 32,
                name, " raw_lo shape mismatch");
    TORCH_CHECK(ans_offsets.dim() == 1 && ans_offsets.size(0) == B * H_kv * num_tiles * 4 + 1,
                name, " ans_offsets length mismatch");
}

inline void check_cuda_u8_4d(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == torch::kUInt8, name, " must be uint8");
    TORCH_CHECK(t.dim() == 4, name, " must be 4D [B, H, S, 128]");
    TORCH_CHECK(t.size(3) == FA_HD, name, " last dim must be 128");
}

inline void check_u8_compressed(
    const torch::Tensor& ans_blob,
    const torch::Tensor& ans_offsets,
    const torch::Tensor& dec_lut,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    int64_t prob_bits,
    const char* name) {
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(ans_blob.is_cuda() && ans_blob.is_contiguous() && ans_blob.scalar_type() == torch::kInt16,
                name, " ans_blob must be contiguous CUDA int16");
    TORCH_CHECK(ans_offsets.is_cuda() && ans_offsets.is_contiguous() && ans_offsets.scalar_type() == torch::kInt64,
                name, " ans_offsets must be contiguous CUDA int64");
    TORCH_CHECK(dec_lut.is_cuda() && dec_lut.is_contiguous() && dec_lut.scalar_type() == torch::kInt32,
                name, " dec_lut must be contiguous CUDA int32");
    TORCH_CHECK(dec_lut.dim() == 3 && dec_lut.size(0) == B && dec_lut.size(1) == H_kv &&
                dec_lut.size(2) == (1LL << prob_bits),
                name, " dec_lut shape mismatch");
    TORCH_CHECK(ans_offsets.dim() == 1 && ans_offsets.size(0) == B * H_kv * num_tiles * 4 + 1,
                name, " ans_offsets length mismatch");
}

template <bool ILP2>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ans_compress_kv_impl(
    const torch::Tensor& kv,
    int64_t prob_bits) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");

    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();

    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    const int64_t prob_scale = 1LL << prob_bits;

    auto i32_opts = kv.options().dtype(torch::kInt32);
    auto i64_opts = kv.options().dtype(torch::kInt64);
    auto i16_opts = kv.options().dtype(torch::kInt16);

    auto dec_lut = torch::empty({B, H_kv, prob_scale}, i32_opts);
    auto enc_pdf = torch::empty({B, H_kv, 256}, i32_opts);
    auto enc_cdf = torch::empty({B, H_kv, 256}, i32_opts);
    auto raw_lo = torch::empty({B, H_kv, num_tiles, 4, 16, 32}, i32_opts);
    auto word_counts = torch::empty({num_wt}, i64_opts);

    const auto* kv_ptr = reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>());
    auto* dec_lut_ptr = reinterpret_cast<uint32_t*>(dec_lut.data_ptr<int32_t>());
    auto* enc_pdf_ptr = reinterpret_cast<uint32_t*>(enc_pdf.data_ptr<int32_t>());
    auto* enc_cdf_ptr = reinterpret_cast<uint32_t*>(enc_cdf.data_ptr<int32_t>());
    auto* raw_lo_ptr = reinterpret_cast<uint32_t*>(raw_lo.data_ptr<int32_t>());
    auto* counts_ptr = word_counts.data_ptr<int64_t>();

    launch_build_ans_tables(
        kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits), dec_lut_ptr, enc_pdf_ptr, enc_cdf_ptr, stream);

    auto pass1_fn = ILP2 ? launch_ans_compress_ilp2_pass1 : launch_ans_compress_pass1;
    pass1_fn(
        kv_ptr, enc_pdf_ptr, enc_cdf_ptr,
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits), raw_lo_ptr, counts_ptr, stream);

    auto ans_offsets = torch::empty({num_wt + 1}, i64_opts);
    ans_offsets.slice(0, 0, 1).zero_();
    auto cumsum_view = ans_offsets.slice(0, 1, num_wt + 1);
    torch::cumsum_out(cumsum_view, word_counts, 0);

    const int64_t total_words = ans_offsets[num_wt].item<int64_t>();
    auto ans_blob = torch::empty({total_words}, i16_opts);
    auto* ans_blob_ptr = reinterpret_cast<uint16_t*>(ans_blob.data_ptr<int16_t>());

    auto pass2_fn = ILP2 ? launch_ans_compress_ilp2_pass2 : launch_ans_compress_pass2;
    pass2_fn(
        kv_ptr, enc_pdf_ptr, enc_cdf_ptr, ans_offsets.data_ptr<int64_t>(),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits), ans_blob_ptr, stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(raw_lo, ans_blob, ans_offsets, dec_lut);
}

template <bool ILP2>
torch::Tensor ans_decompress_kv_impl(
    const torch::Tensor& raw_lo,
    const torch::Tensor& ans_blob,
    const torch::Tensor& ans_offsets,
    const torch::Tensor& dec_lut,
    int64_t S_kv,
    int64_t prob_bits,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(dec_lut.dim() == 3, "dec_lut must be 3D");
    const int64_t B = dec_lut.size(0);
    const int64_t H_kv = dec_lut.size(1);
    check_compressed_kv(raw_lo, ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, prob_bits, "kv");

    const c10::cuda::CUDAGuard device_guard(raw_lo.device());
    auto stream = c10::cuda::getCurrentCUDAStream(raw_lo.get_device()).stream();

    torch::Tensor kv_out;
    if (out_opt.has_value()) {
        kv_out = out_opt.value();
        check_cuda_bf16_4d(kv_out, "out");
        TORCH_CHECK(kv_out.size(0) == B && kv_out.size(1) == H_kv && kv_out.size(2) == S_kv,
                    "out shape mismatch");
    } else {
        kv_out = torch::empty({B, H_kv, S_kv, FA_HD}, raw_lo.options().dtype(torch::kBFloat16));
    }

    auto decomp_fn = ILP2 ? launch_ans_decompress_tile_ilp2 : launch_ans_decompress_tile;
    decomp_fn(
        reinterpret_cast<const uint32_t*>(raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(ans_blob.data_ptr<int16_t>()),
        ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(dec_lut.data_ptr<int32_t>()),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr<at::BFloat16>()),
        stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return kv_out;
}

template <bool V3_GQA>
torch::Tensor uncompressed_fa2_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    bool causal,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    check_cuda_bf16_4d(k, "k");
    check_cuda_bf16_4d(v, "v");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t H_kv = k.size(1);
    const int64_t S_kv = k.size(2);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B && v.size(1) == H_kv && v.size(2) == S_kv,
                "k/v shape mismatch");
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    if constexpr (V3_GQA) {
        const int64_t G = H_q / H_kv;
        TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "v3 GQA requires H_q/H_kv in {1, 2, 4, 8}");
    }

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();

    auto out = torch::empty({B, H_q, S_q, FA_HD}, q.options());
    torch::Tensor out_part, lse_part;
    float* out_part_ptr = nullptr;
    float* lse_part_ptr = nullptr;
    if (num_splits > 1) {
        auto f32_opts = q.options().dtype(torch::kFloat32);
        out_part = torch::empty({B, H_q, num_splits, S_q, FA_HD}, f32_opts);
        lse_part = torch::empty({B, H_q, num_splits, S_q}, f32_opts);
        out_part_ptr = out_part.data_ptr<float>();
        lse_part_ptr = lse_part.data_ptr<float>();
    }

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    auto fn = V3_GQA ? launch_uncompressed_fa2_gqa_v3 : launch_uncompressed_fa2;
    fn(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr,
        lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(S_q), static_cast<int>(S_kv),
        sm_scale, causal, static_cast<int>(num_splits), stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// MODE: 0=v1_seq, 1=v2_ws, 2=v3_seq, 3=v3_ws
template <int MODE>
torch::Tensor fused_ans_fa2_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_raw_lo,
    const torch::Tensor& k_ans_blob,
    const torch::Tensor& k_ans_offsets,
    const torch::Tensor& k_dec_lut,
    const torch::Tensor& v_raw_lo,
    const torch::Tensor& v_ans_blob,
    const torch::Tensor& v_ans_offsets,
    const torch::Tensor& v_dec_lut,
    int64_t S_kv,
    int64_t prob_bits,
    bool causal,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    TORCH_CHECK(k_dec_lut.dim() == 3, "k_dec_lut must be 3D");

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t H_kv = k_dec_lut.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    if constexpr (MODE >= 2) {
        const int64_t G = H_q / H_kv;
        TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "v3 GQA requires H_q/H_kv in {1, 2, 4, 8}");
    }

    check_compressed_kv(k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, B, H_kv, S_kv, prob_bits, "k");
    check_compressed_kv(v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, B, H_kv, S_kv, prob_bits, "v");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();

    auto out = torch::empty({B, H_q, S_q, FA_HD}, q.options());
    torch::Tensor out_part, lse_part;
    float* out_part_ptr = nullptr;
    float* lse_part_ptr = nullptr;
    if (num_splits > 1) {
        auto f32_opts = q.options().dtype(torch::kFloat32);
        out_part = torch::empty({B, H_q, num_splits, S_q, FA_HD}, f32_opts);
        lse_part = torch::empty({B, H_q, num_splits, S_q}, f32_opts);
        out_part_ptr = out_part.data_ptr<float>();
        lse_part_ptr = lse_part.data_ptr<float>();
    }

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    auto fn =
        (MODE == 0) ? launch_fused_ans_fa2_seq :
        (MODE == 1) ? launch_fused_ans_fa2_ws :
        (MODE == 2) ? launch_fused_ans_fa2_v3_seq :
                      launch_fused_ans_fa2_v3_ws;
    fn(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(k_ans_blob.data_ptr<int16_t>()),
        k_ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(k_dec_lut.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(v_ans_blob.data_ptr<int16_t>()),
        v_ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(v_dec_lut.data_ptr<int32_t>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr,
        lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(S_q), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        sm_scale, causal, static_cast<int>(num_splits), stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

inline void check_pool_buf(
    const torch::Tensor& t,
    at::ScalarType dtype,
    int64_t min_elems,
    const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype,
                name, " must be contiguous CUDA tensor of expected dtype");
    TORCH_CHECK(t.numel() >= min_elems, name, " buffer too small");
}

template <bool IS_U8>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ans_compress_fast_exact_impl(
    const torch::Tensor& input,
    int64_t prob_bits) {
    if constexpr (IS_U8) {
        check_cuda_u8_4d(input, "data");
    } else {
        check_cuda_bf16_4d(input, "kv");
    }
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(input.size(2) > 0, "S_kv must be > 0");

    const c10::cuda::CUDAGuard device_guard(input.device());
    auto stream = c10::cuda::getCurrentCUDAStream(input.get_device()).stream();

    const int64_t B = input.size(0);
    const int64_t H_kv = input.size(1);
    const int64_t S_kv = input.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    const int64_t prob_scale = 1LL << prob_bits;

    auto i32_opts = input.options().dtype(torch::kInt32);
    auto i64_opts = input.options().dtype(torch::kInt64);
    auto i16_opts = input.options().dtype(torch::kInt16);

    auto gmem_hist = torch::empty({B, H_kv, 256}, i32_opts);
    auto dec_lut = torch::empty({B, H_kv, prob_scale}, i32_opts);
    auto enc_pdf = torch::empty({B, H_kv, 256}, i32_opts);
    auto enc_cdf = torch::empty({B, H_kv, 256}, i32_opts);
    auto enc_rcp_mul = torch::empty({B, H_kv, 256}, i32_opts);
    auto enc_rcp_shift = torch::empty({B, H_kv, 256}, i32_opts);
    auto raw_lo = IS_U8 ? torch::empty({0}, i32_opts) : torch::empty({B, H_kv, num_tiles, 4, 16, 32}, i32_opts);
    auto word_counts = torch::empty({num_wt}, i64_opts);
    auto scratch_blob = torch::empty({num_wt, FAST_SCRATCH_STRIDE_WORDS}, i16_opts);

    auto* gmem_hist_ptr = reinterpret_cast<uint32_t*>(gmem_hist.data_ptr<int32_t>());
    auto* dec_lut_ptr = reinterpret_cast<uint32_t*>(dec_lut.data_ptr<int32_t>());
    auto* enc_pdf_ptr = reinterpret_cast<uint32_t*>(enc_pdf.data_ptr<int32_t>());
    auto* enc_cdf_ptr = reinterpret_cast<uint32_t*>(enc_cdf.data_ptr<int32_t>());
    auto* rcp_mul_ptr = reinterpret_cast<uint32_t*>(enc_rcp_mul.data_ptr<int32_t>());
    auto* rcp_shift_ptr = reinterpret_cast<uint32_t*>(enc_rcp_shift.data_ptr<int32_t>());

    if constexpr (IS_U8) {
        const uint8_t* ptr = input.data_ptr<uint8_t>();
        launch_build_ans_tables_u8(
            ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            gmem_hist_ptr, dec_lut_ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr, stream);
        launch_ans_compress_u8_1pass(
            ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr,
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            word_counts.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(scratch_blob.data_ptr<int16_t>()),
            stream);
    } else {
        const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>());
        launch_build_ans_tables_fast(
            ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            gmem_hist_ptr, dec_lut_ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr, stream);
        launch_ans_compress_ilp2_1pass(
            ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr,
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            reinterpret_cast<uint32_t*>(raw_lo.data_ptr<int32_t>()),
            word_counts.data_ptr<int64_t>(),
            reinterpret_cast<uint16_t*>(scratch_blob.data_ptr<int16_t>()),
            stream);
    }

    auto ans_offsets = torch::empty({num_wt + 1}, i64_opts);
    ans_offsets.slice(0, 0, 1).zero_();
    auto cumsum_view = ans_offsets.slice(0, 1, num_wt + 1);
    torch::cumsum_out(cumsum_view, word_counts, 0);

    const int64_t total_words = ans_offsets[num_wt].item<int64_t>();
    auto ans_blob = torch::empty({total_words}, i16_opts);
    launch_ans_compact_blob(
        reinterpret_cast<const uint16_t*>(scratch_blob.data_ptr<int16_t>()),
        ans_offsets.data_ptr<int64_t>(),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(num_tiles),
        reinterpret_cast<uint16_t*>(ans_blob.data_ptr<int16_t>()),
        stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(raw_lo, ans_blob, ans_offsets, dec_lut);
}

template <bool IS_U8>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ans_compress_fast_pool_impl(
    const torch::Tensor& input,
    int64_t prob_bits,
    const torch::Tensor& gmem_hist,
    const torch::Tensor& dec_lut,
    const torch::Tensor& enc_pdf,
    const torch::Tensor& enc_cdf,
    const torch::Tensor& enc_rcp_mul,
    const torch::Tensor& enc_rcp_shift,
    const torch::Tensor& raw_lo,
    const torch::Tensor& word_counts,
    const torch::Tensor& ans_offsets,
    const torch::Tensor& scratch_blob,
    const torch::Tensor& ans_blob_buf) {
    if constexpr (IS_U8) {
        check_cuda_u8_4d(input, "data");
    } else {
        check_cuda_bf16_4d(input, "kv");
    }
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(input.size(2) > 0, "S_kv must be > 0");

    const c10::cuda::CUDAGuard device_guard(input.device());
    auto stream = c10::cuda::getCurrentCUDAStream(input.get_device()).stream();

    const int64_t B = input.size(0);
    const int64_t H_kv = input.size(1);
    const int64_t S_kv = input.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    const int64_t prob_scale = 1LL << prob_bits;
    const int64_t bh_256 = B * H_kv * 256;

    check_pool_buf(gmem_hist, torch::kInt32, bh_256, "gmem_hist");
    check_pool_buf(dec_lut, torch::kInt32, B * H_kv * prob_scale, "dec_lut");
    check_pool_buf(enc_pdf, torch::kInt32, bh_256, "enc_pdf");
    check_pool_buf(enc_cdf, torch::kInt32, bh_256, "enc_cdf");
    check_pool_buf(enc_rcp_mul, torch::kInt32, bh_256, "enc_rcp_mul");
    check_pool_buf(enc_rcp_shift, torch::kInt32, bh_256, "enc_rcp_shift");
    if constexpr (!IS_U8) {
        check_pool_buf(raw_lo, torch::kInt32, num_wt * 16 * 32, "raw_lo");
    }
    check_pool_buf(word_counts, torch::kInt64, num_wt, "word_counts");
    check_pool_buf(ans_offsets, torch::kInt64, num_wt + 1, "ans_offsets");
    check_pool_buf(scratch_blob, torch::kInt16, num_wt * FAST_SCRATCH_STRIDE_WORDS, "scratch_blob");
    check_pool_buf(ans_blob_buf, torch::kInt16, num_wt * FAST_SCRATCH_STRIDE_WORDS, "ans_blob_buf");

    auto* gmem_hist_ptr = reinterpret_cast<uint32_t*>(gmem_hist.data_ptr<int32_t>());
    auto* dec_lut_ptr = reinterpret_cast<uint32_t*>(dec_lut.data_ptr<int32_t>());
    auto* enc_pdf_ptr = reinterpret_cast<uint32_t*>(enc_pdf.data_ptr<int32_t>());
    auto* enc_cdf_ptr = reinterpret_cast<uint32_t*>(enc_cdf.data_ptr<int32_t>());
    auto* rcp_mul_ptr = reinterpret_cast<uint32_t*>(enc_rcp_mul.data_ptr<int32_t>());
    auto* rcp_shift_ptr = reinterpret_cast<uint32_t*>(enc_rcp_shift.data_ptr<int32_t>());
    auto* wc_ptr = word_counts.data_ptr<int64_t>();
    auto* scratch_ptr = reinterpret_cast<uint16_t*>(scratch_blob.data_ptr<int16_t>());

    if constexpr (IS_U8) {
        const uint8_t* ptr = input.data_ptr<uint8_t>();
        launch_build_ans_tables_u8(
            ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            gmem_hist_ptr, dec_lut_ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr, stream);
        launch_ans_compress_u8_1pass(
            ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr,
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits), wc_ptr, scratch_ptr, stream);
    } else {
        const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>());
        launch_build_ans_tables_fast(
            ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            gmem_hist_ptr, dec_lut_ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr, stream);
        launch_ans_compress_ilp2_1pass(
            ptr, enc_pdf_ptr, enc_cdf_ptr, rcp_mul_ptr, rcp_shift_ptr,
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            reinterpret_cast<uint32_t*>(raw_lo.data_ptr<int32_t>()),
            wc_ptr, scratch_ptr, stream);
    }

    auto off_view = ans_offsets.narrow(0, 0, num_wt + 1);
    auto wc_view = word_counts.narrow(0, 0, num_wt);
    off_view.slice(0, 0, 1).zero_();
    auto cumsum_view = off_view.slice(0, 1, num_wt + 1);
    torch::cumsum_out(cumsum_view, wc_view, 0);

    launch_ans_compact_blob(
        scratch_ptr,
        off_view.data_ptr<int64_t>(),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(num_tiles),
        reinterpret_cast<uint16_t*>(ans_blob_buf.data_ptr<int16_t>()),
        stream);

    auto dec_lut_view = dec_lut.narrow(0, 0, B * H_kv * prob_scale).view({B, H_kv, prob_scale});
    auto raw_lo_view = IS_U8 ? raw_lo : raw_lo.narrow(0, 0, num_wt * 16 * 32).view({B, H_kv, num_tiles, 4, 16, 32});
    auto blob_view = ans_blob_buf.narrow(0, 0, num_wt * FAST_SCRATCH_STRIDE_WORDS);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(raw_lo_view, blob_view, off_view, dec_lut_view);
}

torch::Tensor ans_decompress_u8_ilp2_impl(
    const torch::Tensor& ans_blob,
    const torch::Tensor& ans_offsets,
    const torch::Tensor& dec_lut,
    int64_t S_kv,
    int64_t prob_bits,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(dec_lut.dim() == 3, "dec_lut must be 3D");
    const int64_t B = dec_lut.size(0);
    const int64_t H_kv = dec_lut.size(1);
    check_u8_compressed(ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, prob_bits, "u8");

    const c10::cuda::CUDAGuard device_guard(ans_blob.device());
    auto stream = c10::cuda::getCurrentCUDAStream(ans_blob.get_device()).stream();

    torch::Tensor out;
    if (out_opt.has_value()) {
        out = out_opt.value();
        check_cuda_u8_4d(out, "out");
        TORCH_CHECK(out.size(0) == B && out.size(1) == H_kv && out.size(2) == S_kv, "out shape mismatch");
    } else {
        out = torch::empty({B, H_kv, S_kv, FA_HD}, ans_blob.options().dtype(torch::kUInt8));
    }

    launch_ans_decompress_u8_ilp2(
        reinterpret_cast<const uint16_t*>(ans_blob.data_ptr<int16_t>()),
        ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(dec_lut.data_ptr<int32_t>()),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        out.data_ptr<uint8_t>(),
        stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

inline void check_paged_kv_and_table(
    const torch::Tensor& paged_kv,
    const torch::Tensor& block_table,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv) {
    TORCH_CHECK(paged_kv.is_cuda() && paged_kv.is_contiguous() &&
                paged_kv.scalar_type() == torch::kBFloat16 && paged_kv.dim() == 4 &&
                paged_kv.size(1) == 16 && paged_kv.size(2) == H_kv && paged_kv.size(3) == FA_HD,
                "paged_kv must be contiguous CUDA bf16 [num_blocks, 16, H_kv, 128]");
    const int64_t min_pages = (S_kv + 15) / 16;
    TORCH_CHECK(block_table.is_cuda() && block_table.is_contiguous() &&
                block_table.scalar_type() == torch::kInt32 && block_table.dim() == 2 &&
                block_table.size(0) == B && block_table.size(1) >= min_pages,
                "block_table must be contiguous CUDA int32 [B, num_pages >= ceil(S_kv/16)]");
}

torch::Tensor ans_decompress_to_paged_kv_impl(
    const torch::Tensor& raw_lo,
    const torch::Tensor& ans_blob,
    const torch::Tensor& ans_offsets,
    const torch::Tensor& dec_lut,
    const torch::Tensor& block_table,
    torch::Tensor paged_kv,
    int64_t S_kv,
    int64_t prob_bits) {
    TORCH_CHECK(dec_lut.dim() == 3, "dec_lut must be 3D");
    const int64_t B = dec_lut.size(0);
    const int64_t H_kv = dec_lut.size(1);
    check_compressed_kv(raw_lo, ans_blob, ans_offsets, dec_lut, B, H_kv, S_kv, prob_bits, "paged");
    check_paged_kv_and_table(paged_kv, block_table, B, H_kv, S_kv);

    const c10::cuda::CUDAGuard device_guard(paged_kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(paged_kv.get_device()).stream();

    launch_ans_decompress_to_paged_kv(
        reinterpret_cast<const uint32_t*>(raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(ans_blob.data_ptr<int16_t>()),
        ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(dec_lut.data_ptr<int32_t>()),
        block_table.data_ptr<int32_t>(),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(block_table.size(1)), static_cast<int>(prob_bits),
        reinterpret_cast<__nv_bfloat16*>(paged_kv.data_ptr<at::BFloat16>()),
        stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return paged_kv;
}

torch::Tensor scatter_to_paged_kv_impl(
    const torch::Tensor& kv_in,
    const torch::Tensor& block_table,
    torch::Tensor paged_kv) {
    check_cuda_bf16_4d(kv_in, "kv_in");
    const int64_t B = kv_in.size(0);
    const int64_t H_kv = kv_in.size(1);
    const int64_t S_kv = kv_in.size(2);
    check_paged_kv_and_table(paged_kv, block_table, B, H_kv, S_kv);

    const c10::cuda::CUDAGuard device_guard(paged_kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(paged_kv.get_device()).stream();

    launch_scatter_to_paged_kv(
        reinterpret_cast<const __nv_bfloat16*>(kv_in.data_ptr<at::BFloat16>()),
        block_table.data_ptr<int32_t>(),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(block_table.size(1)),
        reinterpret_cast<__nv_bfloat16*>(paged_kv.data_ptr<at::BFloat16>()),
        stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return paged_kv;
}

inline void check_partial_bufs(
    const torch::Tensor& out_part,
    const torch::Tensor& lse_part,
    int64_t B,
    int64_t H_q,
    int64_t S_q,
    int64_t num_splits) {
    TORCH_CHECK(num_splits >= 2, "partial launchers require num_splits >= 2");
    TORCH_CHECK(out_part.is_cuda() && out_part.is_contiguous() && out_part.scalar_type() == torch::kFloat32 &&
                out_part.dim() == 5 && out_part.size(0) == B && out_part.size(1) == H_q &&
                out_part.size(2) == num_splits && out_part.size(3) == S_q && out_part.size(4) == FA_HD,
                "out_part shape must be [B, H_q, num_splits, S_q, 128] float32");
    TORCH_CHECK(lse_part.is_cuda() && lse_part.is_contiguous() && lse_part.scalar_type() == torch::kFloat32 &&
                lse_part.dim() == 4 && lse_part.size(0) == B && lse_part.size(1) == H_q &&
                lse_part.size(2) == num_splits && lse_part.size(3) == S_q,
                "lse_part shape must be [B, H_q, num_splits, S_q] float32");
}

void uncompressed_fa2_gqa_v3_partial_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor out_part,
    torch::Tensor lse_part,
    bool causal,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    check_cuda_bf16_4d(k, "k");
    check_cuda_bf16_4d(v, "v");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t H_kv = k.size(1);
    const int64_t S_kv = k.size(2);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "v3 GQA requires G in {1, 2, 4, 8}");
    check_partial_bufs(out_part, lse_part, B, H_q, S_q, num_splits);

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));

    launch_uncompressed_fa2_gqa_v3_partial(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        out_part.data_ptr<float>(),
        lse_part.data_ptr<float>(),
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(S_q), static_cast<int>(S_kv),
        sm_scale, causal, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_ans_fa2_v3_ws_partial_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_raw_lo,
    const torch::Tensor& k_ans_blob,
    const torch::Tensor& k_ans_offsets,
    const torch::Tensor& k_dec_lut,
    const torch::Tensor& v_raw_lo,
    const torch::Tensor& v_ans_blob,
    const torch::Tensor& v_ans_offsets,
    const torch::Tensor& v_dec_lut,
    torch::Tensor out_part,
    torch::Tensor lse_part,
    int64_t S_kv,
    int64_t prob_bits,
    bool causal,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(k_dec_lut.dim() == 3, "k_dec_lut must be 3D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t H_kv = k_dec_lut.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "v3 GQA requires G in {1, 2, 4, 8}");
    check_compressed_kv(k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, B, H_kv, S_kv, prob_bits, "k");
    check_compressed_kv(v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, B, H_kv, S_kv, prob_bits, "v");
    check_partial_bufs(out_part, lse_part, B, H_q, S_q, num_splits);

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));

    launch_fused_ans_fa2_v3_ws_partial(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(k_ans_blob.data_ptr<int16_t>()),
        k_ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(k_dec_lut.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(v_ans_blob.data_ptr<int16_t>()),
        v_ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(v_dec_lut.data_ptr<int32_t>()),
        out_part.data_ptr<float>(),
        lse_part.data_ptr<float>(),
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(S_q), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        sm_scale, causal, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void online_softmax_merge_impl(
    const torch::Tensor& out_part,
    const torch::Tensor& lse_part,
    torch::Tensor out_acc,
    torch::Tensor lse_acc) {
    TORCH_CHECK(out_part.dim() == 5 && lse_part.dim() == 4, "invalid partial dims");
    const int64_t B = out_part.size(0);
    const int64_t H_q = out_part.size(1);
    const int64_t num_splits = out_part.size(2);
    const int64_t S_q = out_part.size(3);
    TORCH_CHECK(out_part.is_cuda() && out_part.is_contiguous() && out_part.scalar_type() == torch::kFloat32, "out_part f32");
    TORCH_CHECK(lse_part.is_cuda() && lse_part.is_contiguous() && lse_part.scalar_type() == torch::kFloat32, "lse_part f32");
    TORCH_CHECK(out_acc.is_cuda() && out_acc.is_contiguous() && out_acc.scalar_type() == torch::kFloat32 &&
                out_acc.dim() == 4 && out_acc.size(0) == B && out_acc.size(1) == H_q &&
                out_acc.size(2) == S_q && out_acc.size(3) == FA_HD, "out_acc shape mismatch");
    TORCH_CHECK(lse_acc.is_cuda() && lse_acc.is_contiguous() && lse_acc.scalar_type() == torch::kFloat32 &&
                lse_acc.dim() == 3 && lse_acc.size(0) == B && lse_acc.size(1) == H_q &&
                lse_acc.size(2) == S_q, "lse_acc shape mismatch");

    const c10::cuda::CUDAGuard device_guard(out_acc.device());
    auto stream = c10::cuda::getCurrentCUDAStream(out_acc.get_device()).stream();
    launch_online_softmax_merge(
        out_part.data_ptr<float>(),
        lse_part.data_ptr<float>(),
        out_acc.data_ptr<float>(),
        lse_acc.data_ptr<float>(),
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(S_q),
        static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline void check_bp_common(
    const torch::Tensor& base_exp,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_offsets,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    const char* name,
    bool packed_meta = false) {
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    const int64_t expected_meta_len = packed_meta ? num_wt : (num_wt + 1);
    TORCH_CHECK(base_exp.is_cuda() && base_exp.is_contiguous() && base_exp.scalar_type() == torch::kInt32 &&
                base_exp.dim() == 4 && base_exp.size(0) == B && base_exp.size(1) == H_kv &&
                base_exp.size(2) == num_tiles && base_exp.size(3) == 32,
                name, " base_exp shape mismatch");
    TORCH_CHECK(outlier_exps.is_cuda() && outlier_exps.is_contiguous() && outlier_exps.scalar_type() == torch::kUInt8,
                name, " outlier_exps must be contiguous CUDA uint8");
    TORCH_CHECK(outlier_offsets.is_cuda() && outlier_offsets.is_contiguous() &&
                outlier_offsets.scalar_type() == torch::kInt64 &&
                outlier_offsets.dim() == 1 && outlier_offsets.size(0) == expected_meta_len,
                name, " outlier_offsets/meta length mismatch");
}

inline void check_bp4_tensors(
    const torch::Tensor& base_exp,
    const torch::Tensor& raw_lo,
    const torch::Tensor& exp4_packed,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_offsets,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    const char* name,
    bool packed_meta = false) {
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    check_bp_common(base_exp, outlier_exps, outlier_offsets, B, H_kv, S_kv, name, packed_meta);
    TORCH_CHECK(raw_lo.is_cuda() && raw_lo.is_contiguous() && raw_lo.scalar_type() == torch::kInt32 &&
                raw_lo.dim() == 4 && raw_lo.size(0) == num_wt && raw_lo.size(1) == 4 &&
                raw_lo.size(2) == 32 && raw_lo.size(3) == 4,
                name, " raw_lo shape mismatch");
    TORCH_CHECK(exp4_packed.is_cuda() && exp4_packed.is_contiguous() && exp4_packed.scalar_type() == torch::kInt32 &&
                exp4_packed.dim() == 4 && exp4_packed.size(0) == num_wt && exp4_packed.size(1) == 4 &&
                exp4_packed.size(2) == 32 && exp4_packed.size(3) == 2,
                name, " exp4_packed shape mismatch");
}

inline void check_bp3_tensors(
    const torch::Tensor& base_exp,
    const torch::Tensor& sign_exp4,
    const torch::Tensor& mant7,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_offsets,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    const char* name,
    bool packed_meta = false) {
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    check_bp_common(base_exp, outlier_exps, outlier_offsets, B, H_kv, S_kv, name, packed_meta);
    TORCH_CHECK(sign_exp4.is_cuda() && sign_exp4.is_contiguous() && sign_exp4.scalar_type() == torch::kInt32 &&
                sign_exp4.dim() == 4 && sign_exp4.size(0) == num_wt && sign_exp4.size(1) == 2 &&
                sign_exp4.size(2) == 32 && sign_exp4.size(3) == 4,
                name, " sign_exp4 shape mismatch");
    TORCH_CHECK(mant7.is_cuda() && mant7.is_contiguous() && mant7.scalar_type() == torch::kInt32 &&
                mant7.dim() == 4 && mant7.size(0) == num_wt && mant7.size(1) == 2 &&
                mant7.size(2) == 7 && mant7.size(3) == 32,
                name, " mant7 shape mismatch");
}

inline void alloc_decode_reg_outputs(
    const torch::Tensor& q,
    int64_t num_splits,
    torch::Tensor& out,
    torch::Tensor& out_part,
    torch::Tensor& lse_part,
    float*& out_part_ptr,
    float*& lse_part_ptr) {
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    out = torch::empty({B, H_q, S_q, FA_HD}, q.options());
    out_part_ptr = nullptr;
    lse_part_ptr = nullptr;
    if (num_splits > 1) {
        auto f32_opts = q.options().dtype(torch::kFloat32);
        out_part = torch::empty({B, H_q, num_splits, S_q, FA_HD}, f32_opts);
        lse_part = torch::empty({B, H_q, num_splits, S_q}, f32_opts);
        out_part_ptr = out_part.data_ptr<float>();
        lse_part_ptr = lse_part.data_ptr<float>();
    }
}

torch::Tensor uncompressed_decode_reg_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    check_cuda_bf16_4d(k, "k");
    check_cuda_bf16_4d(v, "v");
    TORCH_CHECK(q.size(2) == 1, "decode_reg requires S_q == 1");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");

    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k.size(1);
    const int64_t S_kv = k.size(2);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B && v.size(1) == H_kv && v.size(2) == S_kv, "k/v shape mismatch");
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    torch::Tensor out, out_part, lse_part;
    float *out_part_ptr, *lse_part_ptr;
    alloc_decode_reg_outputs(q, num_splits, out, out_part, lse_part, out_part_ptr, lse_part_ptr);

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    launch_uncompressed_decode_reg(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr, lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<int>(S_kv),
        sm_scale, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor fused_rans_decode_reg_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_raw_lo,
    const torch::Tensor& k_ans_blob,
    const torch::Tensor& k_ans_offsets,
    const torch::Tensor& k_dec_lut,
    const torch::Tensor& v_raw_lo,
    const torch::Tensor& v_ans_blob,
    const torch::Tensor& v_ans_offsets,
    const torch::Tensor& v_dec_lut,
    int64_t S_kv,
    int64_t prob_bits,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(q.size(2) == 1, "decode_reg requires S_q == 1");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    TORCH_CHECK(k_dec_lut.dim() == 3, "k_dec_lut must be 3D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k_dec_lut.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");
    check_compressed_kv(k_raw_lo, k_ans_blob, k_ans_offsets, k_dec_lut, B, H_kv, S_kv, prob_bits, "k");
    check_compressed_kv(v_raw_lo, v_ans_blob, v_ans_offsets, v_dec_lut, B, H_kv, S_kv, prob_bits, "v");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    torch::Tensor out, out_part, lse_part;
    float *out_part_ptr, *lse_part_ptr;
    alloc_decode_reg_outputs(q, num_splits, out, out_part, lse_part, out_part_ptr, lse_part_ptr);

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    launch_fused_rans_decode_reg(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(k_ans_blob.data_ptr<int16_t>()),
        k_ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(k_dec_lut.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(v_ans_blob.data_ptr<int16_t>()),
        v_ans_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(v_dec_lut.data_ptr<int32_t>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr, lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits), sm_scale, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <bool IS_BP3>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bp_compress_impl(
    const torch::Tensor& kv) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");
    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();

    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;

    auto i32_opts = kv.options().dtype(torch::kInt32);
    auto i64_opts = kv.options().dtype(torch::kInt64);
    auto u8_opts = kv.options().dtype(torch::kUInt8);

    auto base_exp = torch::empty({B, H_kv, num_tiles, 32}, i32_opts);
    auto outlier_counts = torch::empty({num_wt}, i64_opts);
    auto scratch_outliers = torch::empty({num_wt, 2048}, u8_opts);

    torch::Tensor t1, t2;
    const auto* kv_ptr = reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>());
    auto* base_ptr = reinterpret_cast<uint32_t*>(base_exp.data_ptr<int32_t>());
    if constexpr (IS_BP3) {
        t1 = torch::empty({num_wt, 2, 32, 4}, i32_opts);  // sign_exp4
        t2 = torch::empty({num_wt, 2, 7, 32}, i32_opts);  // mant7
        launch_bp3_compress_1pass(
            kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            base_ptr,
            reinterpret_cast<uint32_t*>(t1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(t2.data_ptr<int32_t>()),
            outlier_counts.data_ptr<int64_t>(),
            scratch_outliers.data_ptr<uint8_t>(),
            stream);
    } else {
        t1 = torch::empty({num_wt, 4, 32, 4}, i32_opts);  // raw_lo
        t2 = torch::empty({num_wt, 4, 32, 2}, i32_opts);  // exp4_packed
        launch_bp4_compress_1pass(
            kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            base_ptr,
            reinterpret_cast<uint32_t*>(t1.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(t2.data_ptr<int32_t>()),
            outlier_counts.data_ptr<int64_t>(),
            scratch_outliers.data_ptr<uint8_t>(),
            stream);
    }

    auto outlier_offsets = torch::empty({num_wt + 1}, i64_opts);
    outlier_offsets.slice(0, 0, 1).zero_();
    auto cumsum_view = outlier_offsets.slice(0, 1, num_wt + 1);
    torch::cumsum_out(cumsum_view, outlier_counts, 0);

    const int64_t total_outliers = outlier_offsets[num_wt].item<int64_t>();
    auto outlier_exps = torch::empty({std::max<int64_t>(1, total_outliers)}, u8_opts);
    if (total_outliers > 0) {
        launch_bp_compact_outliers(
            scratch_outliers.data_ptr<uint8_t>(),
            outlier_offsets.data_ptr<int64_t>(),
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(num_tiles),
            outlier_exps.data_ptr<uint8_t>(),
            stream);
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(base_exp, t1, t2, outlier_exps, outlier_offsets);
}

template <bool IS_BP3>
torch::Tensor bp_decompress_impl(
    const torch::Tensor& base_exp,
    const torch::Tensor& t1,
    const torch::Tensor& t2,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_offsets,
    int64_t S_kv,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(base_exp.dim() == 4, "base_exp must be 4D");
    const int64_t B = base_exp.size(0);
    const int64_t H_kv = base_exp.size(1);
    if constexpr (IS_BP3) {
        check_bp3_tensors(base_exp, t1, t2, outlier_exps, outlier_offsets, B, H_kv, S_kv, "bp3");
    } else {
        check_bp4_tensors(base_exp, t1, t2, outlier_exps, outlier_offsets, B, H_kv, S_kv, "bp4");
    }

    const c10::cuda::CUDAGuard device_guard(base_exp.device());
    auto stream = c10::cuda::getCurrentCUDAStream(base_exp.get_device()).stream();
    torch::Tensor kv_out;
    if (out_opt.has_value()) {
        kv_out = out_opt.value();
        check_cuda_bf16_4d(kv_out, "out");
        TORCH_CHECK(kv_out.size(0) == B && kv_out.size(1) == H_kv && kv_out.size(2) == S_kv, "out shape mismatch");
    } else {
        kv_out = torch::empty({B, H_kv, S_kv, FA_HD}, base_exp.options().dtype(torch::kBFloat16));
    }

    if constexpr (IS_BP3) {
        launch_bp3_decompress(
            reinterpret_cast<const uint32_t*>(base_exp.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t1.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t2.data_ptr<int32_t>()),
            outlier_exps.data_ptr<uint8_t>(),
            outlier_offsets.data_ptr<int64_t>(),
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr<at::BFloat16>()),
            stream);
    } else {
        launch_bp4_decompress(
            reinterpret_cast<const uint32_t*>(base_exp.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t1.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t2.data_ptr<int32_t>()),
            outlier_exps.data_ptr<uint8_t>(),
            outlier_offsets.data_ptr<int64_t>(),
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr<at::BFloat16>()),
            stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return kv_out;
}

torch::Tensor fused_bp4_decode_reg_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_base,
    const torch::Tensor& k_raw_lo,
    const torch::Tensor& k_exp4,
    const torch::Tensor& k_out_exps,
    const torch::Tensor& k_out_offs,
    const torch::Tensor& v_base,
    const torch::Tensor& v_raw_lo,
    const torch::Tensor& v_exp4,
    const torch::Tensor& v_out_exps,
    const torch::Tensor& v_out_offs,
    int64_t S_kv,
    int64_t num_splits,
    bool packed_meta) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(q.size(2) == 1, "decode_reg requires S_q == 1");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    TORCH_CHECK(k_base.dim() == 4, "k_base must be 4D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k_base.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");
    check_bp4_tensors(k_base, k_raw_lo, k_exp4, k_out_exps, k_out_offs, B, H_kv, S_kv, "k_bp4", packed_meta);
    check_bp4_tensors(v_base, v_raw_lo, v_exp4, v_out_exps, v_out_offs, B, H_kv, S_kv, "v_bp4", packed_meta);

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    torch::Tensor out, out_part, lse_part;
    float *out_part_ptr, *lse_part_ptr;
    alloc_decode_reg_outputs(q, num_splits, out, out_part, lse_part, out_part_ptr, lse_part_ptr);

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    launch_fused_bp4_decode_reg(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_base.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_exp4.data_ptr<int32_t>()),
        k_out_exps.data_ptr<uint8_t>(),
        k_out_offs.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(v_base.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_exp4.data_ptr<int32_t>()),
        v_out_exps.data_ptr<uint8_t>(),
        v_out_offs.data_ptr<int64_t>(),
        packed_meta,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr, lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<int>(S_kv),
        sm_scale, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor fused_bp3_decode_reg_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_base,
    const torch::Tensor& k_se4,
    const torch::Tensor& k_mant7,
    const torch::Tensor& k_out_exps,
    const torch::Tensor& k_out_offs,
    const torch::Tensor& v_base,
    const torch::Tensor& v_se4,
    const torch::Tensor& v_mant7,
    const torch::Tensor& v_out_exps,
    const torch::Tensor& v_out_offs,
    c10::optional<torch::Tensor> selected_tiles_opt,
    int64_t S_kv,
    int64_t num_splits,
    bool packed_meta) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(q.size(2) == 1, "decode_reg requires S_q == 1");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    TORCH_CHECK(k_base.dim() == 4, "k_base must be 4D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k_base.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");
    check_bp3_tensors(k_base, k_se4, k_mant7, k_out_exps, k_out_offs, B, H_kv, S_kv, "k_bp3", packed_meta);
    check_bp3_tensors(v_base, v_se4, v_mant7, v_out_exps, v_out_offs, B, H_kv, S_kv, "v_bp3", packed_meta);

    const int32_t* sel_ptr = nullptr;
    int num_sel = 0;
    if (selected_tiles_opt.has_value()) {
        const auto& sel = selected_tiles_opt.value();
        TORCH_CHECK(sel.is_cuda() && sel.is_contiguous() && sel.scalar_type() == torch::kInt32 &&
                    sel.dim() == 3 && sel.size(0) == B && sel.size(1) == H_kv && sel.size(2) > 0,
                    "selected_tiles must be contiguous CUDA int32 [B, H_kv, num_selected_tiles]");
        sel_ptr = sel.data_ptr<int32_t>();
        num_sel = static_cast<int>(sel.size(2));
    }

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    torch::Tensor out, out_part, lse_part;
    float *out_part_ptr, *lse_part_ptr;
    alloc_decode_reg_outputs(q, num_splits, out, out_part, lse_part, out_part_ptr, lse_part_ptr);

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    launch_fused_bp3_decode_reg(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_base.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_se4.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_mant7.data_ptr<int32_t>()),
        k_out_exps.data_ptr<uint8_t>(),
        k_out_offs.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(v_base.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_se4.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_mant7.data_ptr<int32_t>()),
        v_out_exps.data_ptr<uint8_t>(),
        v_out_offs.data_ptr<int64_t>(),
        packed_meta,
        sel_ptr, num_sel,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr, lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<int>(S_kv),
        sm_scale, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor bp3_score_pages_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_base,
    const torch::Tensor& k_se4,
    const torch::Tensor& k_out_exps,
    const torch::Tensor& k_out_offs,
    int64_t S_kv,
    bool packed_meta) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(q.size(2) == 1, "bp3_score_pages requires S_q == 1");
    TORCH_CHECK(k_base.dim() == 4, "k_base must be 4D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k_base.size(1);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");
    check_bp_common(k_base, k_out_exps, k_out_offs, B, H_kv, S_kv, "k_score", packed_meta);
    TORCH_CHECK(k_se4.is_cuda() && k_se4.is_contiguous() && k_se4.scalar_type() == torch::kInt32 &&
                k_se4.dim() == 4 && k_se4.size(0) == num_wt && k_se4.size(1) == 2 &&
                k_se4.size(2) == 32 && k_se4.size(3) == 4,
                "k_se4 shape mismatch");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    auto page_scores = torch::empty({B, H_kv, num_tiles}, q.options().dtype(torch::kFloat32));
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));

    launch_bp3_score_pages(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_base.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_se4.data_ptr<int32_t>()),
        k_out_exps.data_ptr<uint8_t>(),
        k_out_offs.data_ptr<int64_t>(),
        packed_meta,
        page_scores.data_ptr<float>(),
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<int>(S_kv),
        sm_scale, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return page_scores;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ans_calibrate_v4_layer_impl(
    const torch::Tensor& kv,
    int64_t prob_bits) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");
    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();

    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    const int64_t prob_scale = 1LL << prob_bits;

    auto i32_opts = kv.options().dtype(torch::kInt32);
    auto i64_opts = kv.options().dtype(torch::kInt64);
    auto gmem_hist_u64 = torch::empty({256}, i64_opts);
    auto dec_lut = torch::empty({prob_scale}, i32_opts);
    auto enc_pdf = torch::empty({256}, i32_opts);
    auto enc_cdf = torch::empty({256}, i32_opts);
    auto enc_rcp_mul = torch::empty({256}, i32_opts);
    auto enc_rcp_shift = torch::empty({256}, i32_opts);

    launch_build_ans_tables_layer(
        reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>()),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        reinterpret_cast<uint64_t*>(gmem_hist_u64.data_ptr<int64_t>()),
        reinterpret_cast<uint32_t*>(dec_lut.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(enc_pdf.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(enc_cdf.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(enc_rcp_mul.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(enc_rcp_shift.data_ptr<int32_t>()),
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(dec_lut, enc_pdf, enc_cdf, enc_rcp_mul, enc_rcp_shift);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> ans_compress_v4_layer_pool_impl(
    const torch::Tensor& kv,
    int64_t prob_bits,
    bool build_tables,
    const torch::Tensor& gmem_hist_u64,
    const torch::Tensor& dec_lut,
    const torch::Tensor& enc_pdf,
    const torch::Tensor& enc_cdf,
    const torch::Tensor& enc_rcp_mul,
    const torch::Tensor& enc_rcp_shift,
    const torch::Tensor& raw_lo,
    const torch::Tensor& ans_blob_buf,
    const torch::Tensor& ans_meta,
    const torch::Tensor& global_cursor) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");

    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();

    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_tile_total = B * H_kv * num_tiles;
    const int64_t prob_scale = 1LL << prob_bits;

    if (build_tables) {
        check_pool_buf(gmem_hist_u64, torch::kInt64, 256, "gmem_hist_u64");
    }
    check_pool_buf(dec_lut, torch::kInt32, prob_scale, "dec_lut");
    check_pool_buf(enc_pdf, torch::kInt32, 256, "enc_pdf");
    check_pool_buf(enc_cdf, torch::kInt32, 256, "enc_cdf");
    check_pool_buf(enc_rcp_mul, torch::kInt32, 256, "enc_rcp_mul");
    check_pool_buf(enc_rcp_shift, torch::kInt32, 256, "enc_rcp_shift");
    check_pool_buf(raw_lo, torch::kInt32, num_tile_total * 64 * 32, "raw_lo");
    check_pool_buf(ans_blob_buf, torch::kInt16, num_tile_total * V4_MAX_WORDS_PER_TILE, "ans_blob_buf");
    check_pool_buf(ans_meta, torch::kInt64, num_tile_total, "ans_meta");
    check_pool_buf(global_cursor, torch::kInt64, 1, "global_cursor");

    const auto* kv_ptr = reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>());
    auto* lut_ptr = reinterpret_cast<uint32_t*>(dec_lut.data_ptr<int32_t>());
    auto* pdf_ptr = reinterpret_cast<uint32_t*>(enc_pdf.data_ptr<int32_t>());
    auto* cdf_ptr = reinterpret_cast<uint32_t*>(enc_cdf.data_ptr<int32_t>());
    auto* mul_ptr = reinterpret_cast<uint32_t*>(enc_rcp_mul.data_ptr<int32_t>());
    auto* shift_ptr = reinterpret_cast<uint32_t*>(enc_rcp_shift.data_ptr<int32_t>());

    if (build_tables) {
        launch_build_ans_tables_layer(
            kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            static_cast<int>(prob_bits),
            reinterpret_cast<uint64_t*>(gmem_hist_u64.data_ptr<int64_t>()),
            lut_ptr, pdf_ptr, cdf_ptr, mul_ptr, shift_ptr, stream);
    }

    launch_ans_v4_64r_compress_atomic(
        kv_ptr, pdf_ptr, cdf_ptr, mul_ptr, shift_ptr,
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        reinterpret_cast<uint32_t*>(raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<uint16_t*>(ans_blob_buf.data_ptr<int16_t>()),
        ans_meta.data_ptr<int64_t>(),
        reinterpret_cast<uint64_t*>(global_cursor.data_ptr<int64_t>()),
        stream);

    auto raw_lo_view = raw_lo.narrow(0, 0, num_tile_total * 64 * 32).view({B, H_kv, num_tiles, 64, 32});
    auto meta_view = ans_meta.narrow(0, 0, num_tile_total);
    auto lut_view = dec_lut.narrow(0, 0, prob_scale);
    auto cur_view = global_cursor.narrow(0, 0, 1);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(raw_lo_view, ans_blob_buf, meta_view, lut_view, cur_view);
}

torch::Tensor ans_decompress_v4_layer_impl(
    const torch::Tensor& raw_lo,
    const torch::Tensor& ans_blob,
    const torch::Tensor& ans_meta,
    const torch::Tensor& dec_lut,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    int64_t prob_bits,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(prob_bits == 9 || prob_bits == 10, "prob_bits must be 9 or 10");
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_tile_total = B * H_kv * num_tiles;
    TORCH_CHECK(raw_lo.is_cuda() && raw_lo.is_contiguous() && raw_lo.scalar_type() == torch::kInt32 &&
                raw_lo.dim() == 5 && raw_lo.size(0) == B && raw_lo.size(1) == H_kv &&
                raw_lo.size(2) == num_tiles && raw_lo.size(3) == 64 && raw_lo.size(4) == 32,
                "v4 raw_lo shape mismatch");
    TORCH_CHECK(ans_blob.is_cuda() && ans_blob.is_contiguous() && ans_blob.scalar_type() == torch::kInt16,
                "v4 ans_blob must be contiguous CUDA int16");
    TORCH_CHECK(ans_meta.is_cuda() && ans_meta.is_contiguous() && ans_meta.scalar_type() == torch::kInt64 &&
                ans_meta.dim() == 1 && ans_meta.size(0) == num_tile_total,
                "v4 ans_meta mismatch");
    TORCH_CHECK(dec_lut.is_cuda() && dec_lut.is_contiguous() && dec_lut.scalar_type() == torch::kInt32 &&
                dec_lut.dim() == 1 && dec_lut.size(0) == (1LL << prob_bits),
                "v4 dec_lut shape mismatch");

    const c10::cuda::CUDAGuard device_guard(ans_blob.device());
    auto stream = c10::cuda::getCurrentCUDAStream(ans_blob.get_device()).stream();
    torch::Tensor out;
    if (out_opt.has_value()) {
        out = out_opt.value();
        check_cuda_bf16_4d(out, "out");
        TORCH_CHECK(out.size(0) == B && out.size(1) == H_kv && out.size(2) == S_kv, "out shape mismatch");
    } else {
        out = torch::empty({B, H_kv, S_kv, FA_HD}, ans_blob.options().dtype(torch::kBFloat16));
    }

    launch_ans_v4_64r_decompress(
        reinterpret_cast<const uint32_t*>(raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint16_t*>(ans_blob.data_ptr<int16_t>()),
        ans_meta.data_ptr<int64_t>(),
        reinterpret_cast<const uint32_t*>(dec_lut.data_ptr<int32_t>()),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        static_cast<int>(prob_bits),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <bool IS_BP3>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bp_compress_atomic_pool_impl(
    const torch::Tensor& kv,
    const torch::Tensor& base_exp_buf,
    const torch::Tensor& t1_buf,
    const torch::Tensor& t2_buf,
    const torch::Tensor& outlier_exps_buf,
    const torch::Tensor& outlier_meta_buf,
    const torch::Tensor& global_cursor) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");
    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();

    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;

    check_pool_buf(base_exp_buf, torch::kInt32, B * H_kv * num_tiles * 32, "base_exp");
    check_pool_buf(outlier_meta_buf, torch::kInt64, num_wt, "outlier_meta");
    check_pool_buf(global_cursor, torch::kInt64, 1, "global_cursor");
    TORCH_CHECK(outlier_exps_buf.is_cuda() && outlier_exps_buf.is_contiguous() &&
                outlier_exps_buf.scalar_type() == torch::kUInt8 &&
                outlier_exps_buf.size(0) >= std::max<int64_t>(1, num_wt * 2048),
                "outlier_exps_buf capacity mismatch");

    auto base_view = base_exp_buf.narrow(0, 0, B * H_kv * num_tiles * 32).view({B, H_kv, num_tiles, 32});
    auto meta_view = outlier_meta_buf.narrow(0, 0, num_wt);
    auto cur_view = global_cursor.narrow(0, 0, 1);

    const auto* kv_ptr = reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>());
    auto* base_ptr = reinterpret_cast<uint32_t*>(base_view.data_ptr<int32_t>());
    auto* out_exps_ptr = outlier_exps_buf.data_ptr<uint8_t>();
    auto* out_meta_ptr = meta_view.data_ptr<int64_t>();
    auto* cur_ptr = reinterpret_cast<uint64_t*>(cur_view.data_ptr<int64_t>());

    torch::Tensor t1_view, t2_view;
    if constexpr (IS_BP3) {
        check_pool_buf(t1_buf, torch::kInt32, num_wt * 2 * 32 * 4, "sign_exp4");
        check_pool_buf(t2_buf, torch::kInt32, num_wt * 2 * 7 * 32, "mant7");
        t1_view = t1_buf.narrow(0, 0, num_wt * 2 * 32 * 4).view({num_wt, 2, 32, 4});
        t2_view = t2_buf.narrow(0, 0, num_wt * 2 * 7 * 32).view({num_wt, 2, 7, 32});
        launch_bp3_compress_atomic(
            kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            base_ptr,
            reinterpret_cast<uint32_t*>(t1_view.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(t2_view.data_ptr<int32_t>()),
            out_exps_ptr, out_meta_ptr, cur_ptr, stream);
    } else {
        check_pool_buf(t1_buf, torch::kInt32, num_wt * 4 * 32 * 4, "raw_lo");
        check_pool_buf(t2_buf, torch::kInt32, num_wt * 4 * 32 * 2, "exp4_packed");
        t1_view = t1_buf.narrow(0, 0, num_wt * 4 * 32 * 4).view({num_wt, 4, 32, 4});
        t2_view = t2_buf.narrow(0, 0, num_wt * 4 * 32 * 2).view({num_wt, 4, 32, 2});
        launch_bp4_compress_atomic(
            kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            base_ptr,
            reinterpret_cast<uint32_t*>(t1_view.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(t2_view.data_ptr<int32_t>()),
            out_exps_ptr, out_meta_ptr, cur_ptr, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(base_view, t1_view, t2_view, outlier_exps_buf, meta_view, cur_view);
}

template <bool IS_BP3>
torch::Tensor bp_decompress_meta_impl(
    const torch::Tensor& base_exp,
    const torch::Tensor& t1,
    const torch::Tensor& t2,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_meta,
    int64_t S_kv,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(base_exp.dim() == 4, "base_exp must be 4D");
    const int64_t B = base_exp.size(0);
    const int64_t H_kv = base_exp.size(1);
    if constexpr (IS_BP3) {
        check_bp3_tensors(base_exp, t1, t2, outlier_exps, outlier_meta, B, H_kv, S_kv, "bp3_meta", true);
    } else {
        check_bp4_tensors(base_exp, t1, t2, outlier_exps, outlier_meta, B, H_kv, S_kv, "bp4_meta", true);
    }

    const c10::cuda::CUDAGuard device_guard(base_exp.device());
    auto stream = c10::cuda::getCurrentCUDAStream(base_exp.get_device()).stream();
    torch::Tensor kv_out;
    if (out_opt.has_value()) {
        kv_out = out_opt.value();
        check_cuda_bf16_4d(kv_out, "out");
        TORCH_CHECK(kv_out.size(0) == B && kv_out.size(1) == H_kv && kv_out.size(2) == S_kv, "out shape mismatch");
    } else {
        kv_out = torch::empty({B, H_kv, S_kv, FA_HD}, base_exp.options().dtype(torch::kBFloat16));
    }

    if constexpr (IS_BP3) {
        launch_bp3_decompress_meta(
            reinterpret_cast<const uint32_t*>(base_exp.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t1.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t2.data_ptr<int32_t>()),
            outlier_exps.data_ptr<uint8_t>(),
            outlier_meta.data_ptr<int64_t>(),
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr<at::BFloat16>()),
            stream);
    } else {
        launch_bp4_decompress_meta(
            reinterpret_cast<const uint32_t*>(base_exp.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t1.data_ptr<int32_t>()),
            reinterpret_cast<const uint32_t*>(t2.data_ptr<int32_t>()),
            outlier_exps.data_ptr<uint8_t>(),
            outlier_meta.data_ptr<int64_t>(),
            static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
            reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr<at::BFloat16>()),
            stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return kv_out;
}

template <bool IS_BP3, bool USE_WS>
torch::Tensor fused_bp_fa2_v3_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_base,
    const torch::Tensor& k_t1,
    const torch::Tensor& k_t2,
    const torch::Tensor& k_out_exps,
    const torch::Tensor& k_out_meta_or_offs,
    const torch::Tensor& v_base,
    const torch::Tensor& v_t1,
    const torch::Tensor& v_t2,
    const torch::Tensor& v_out_exps,
    const torch::Tensor& v_out_meta_or_offs,
    int64_t S_kv,
    bool packed_meta,
    bool causal,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    TORCH_CHECK(k_base.dim() == 4, "k_base must be 4D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t S_q = q.size(2);
    const int64_t H_kv = k_base.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");

    if constexpr (IS_BP3) {
        check_bp3_tensors(k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, B, H_kv, S_kv, "k_bp3_v3", packed_meta);
        check_bp3_tensors(v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, B, H_kv, S_kv, "v_bp3_v3", packed_meta);
    } else {
        check_bp4_tensors(k_base, k_t1, k_t2, k_out_exps, k_out_meta_or_offs, B, H_kv, S_kv, "k_bp4_v3", packed_meta);
        check_bp4_tensors(v_base, v_t1, v_t2, v_out_exps, v_out_meta_or_offs, B, H_kv, S_kv, "v_bp4_v3", packed_meta);
    }

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    torch::Tensor out, out_part, lse_part;
    float *out_part_ptr, *lse_part_ptr;
    alloc_decode_reg_outputs(q, num_splits, out, out_part, lse_part, out_part_ptr, lse_part_ptr);

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const auto* kb_ptr = reinterpret_cast<const uint32_t*>(k_base.data_ptr<int32_t>());
    const auto* kt1_ptr = reinterpret_cast<const uint32_t*>(k_t1.data_ptr<int32_t>());
    const auto* kt2_ptr = reinterpret_cast<const uint32_t*>(k_t2.data_ptr<int32_t>());
    const auto* koe_ptr = k_out_exps.data_ptr<uint8_t>();
    const auto* kom_ptr = k_out_meta_or_offs.data_ptr<int64_t>();
    const auto* vb_ptr = reinterpret_cast<const uint32_t*>(v_base.data_ptr<int32_t>());
    const auto* vt1_ptr = reinterpret_cast<const uint32_t*>(v_t1.data_ptr<int32_t>());
    const auto* vt2_ptr = reinterpret_cast<const uint32_t*>(v_t2.data_ptr<int32_t>());
    const auto* voe_ptr = v_out_exps.data_ptr<uint8_t>();
    const auto* vom_ptr = v_out_meta_or_offs.data_ptr<int64_t>();
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

    if constexpr (IS_BP3) {
        launch_fused_bp3_fa2_v3_ws(
            q_ptr, kb_ptr, kt1_ptr, kt2_ptr, koe_ptr, kom_ptr,
            vb_ptr, vt1_ptr, vt2_ptr, voe_ptr, vom_ptr, packed_meta,
            out_ptr, out_part_ptr, lse_part_ptr,
            static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
            static_cast<int>(S_q), static_cast<int>(S_kv),
            sm_scale, causal, static_cast<int>(num_splits), stream);
    } else if constexpr (USE_WS) {
        launch_fused_bp4_fa2_v3_ws(
            q_ptr, kb_ptr, kt1_ptr, kt2_ptr, koe_ptr, kom_ptr,
            vb_ptr, vt1_ptr, vt2_ptr, voe_ptr, vom_ptr, packed_meta,
            out_ptr, out_part_ptr, lse_part_ptr,
            static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
            static_cast<int>(S_q), static_cast<int>(S_kv),
            sm_scale, causal, static_cast<int>(num_splits), stream);
    } else {
        launch_fused_bp4_fa2_v3_seq(
            q_ptr, kb_ptr, kt1_ptr, kt2_ptr, koe_ptr, kom_ptr,
            vb_ptr, vt1_ptr, vt2_ptr, voe_ptr, vom_ptr, packed_meta,
            out_ptr, out_part_ptr, lse_part_ptr,
            static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
            static_cast<int>(S_q), static_cast<int>(S_kv),
            sm_scale, causal, static_cast<int>(num_splits), stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void check_asym3b_tensors(
    const torch::Tensor& head_meta,
    const torch::Tensor& raw_lo,
    const torch::Tensor& exp3_packed,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_meta,
    int64_t B,
    int64_t H_kv,
    int64_t S_kv,
    bool is_dict,
    const char* name) {
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    const int64_t meta_cols = is_dict ? 2 : 32;
    TORCH_CHECK(head_meta.is_cuda() && head_meta.is_contiguous() && head_meta.scalar_type() == torch::kInt32 &&
                head_meta.dim() == 3 && head_meta.size(0) == B && head_meta.size(1) == H_kv &&
                head_meta.size(2) == meta_cols,
                name, " head_meta shape mismatch");
    TORCH_CHECK(raw_lo.is_cuda() && raw_lo.is_contiguous() && raw_lo.scalar_type() == torch::kInt32 &&
                raw_lo.dim() == 4 && raw_lo.size(0) == num_wt && raw_lo.size(1) == 4 &&
                raw_lo.size(2) == 32 && raw_lo.size(3) == 4,
                name, " raw_lo shape mismatch");
    TORCH_CHECK(exp3_packed.is_cuda() && exp3_packed.is_contiguous() && exp3_packed.scalar_type() == torch::kInt32 &&
                exp3_packed.dim() == 4 && exp3_packed.size(0) == num_wt && exp3_packed.size(1) == 2 &&
                exp3_packed.size(2) == 3 && exp3_packed.size(3) == 32,
                name, " exp3_packed shape mismatch");
    TORCH_CHECK(outlier_exps.is_cuda() && outlier_exps.is_contiguous() && outlier_exps.scalar_type() == torch::kInt32 &&
                outlier_exps.dim() == 1 && outlier_exps.size(0) >= 1,
                name, " outlier_exps mismatch");
    TORCH_CHECK(outlier_meta.is_cuda() && outlier_meta.is_contiguous() && outlier_meta.scalar_type() == torch::kInt64 &&
                outlier_meta.dim() == 1 && outlier_meta.size(0) == num_wt,
                name, " outlier_meta mismatch");
}

torch::Tensor asym3b_calibrate_headbase_impl(const torch::Tensor& kv) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");
    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();
    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    auto head_base = torch::empty({B, H_kv, 32}, kv.options().dtype(torch::kInt32));
    launch_asym3b_calibrate_headbase(
        reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>()),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        reinterpret_cast<uint32_t*>(head_base.data_ptr<int32_t>()),
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return head_base;
}

std::tuple<torch::Tensor, torch::Tensor> asym3b_calibrate_dict3b_impl(const torch::Tensor& kv) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");
    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();
    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    auto head_dict = torch::empty({B, H_kv, 2}, kv.options().dtype(torch::kInt32));
    auto enc_lut = torch::empty({B, H_kv, 256}, kv.options().dtype(torch::kUInt8));
    launch_asym3b_calibrate_dict3b(
        reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>()),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
        reinterpret_cast<uint32_t*>(head_dict.data_ptr<int32_t>()),
        enc_lut.data_ptr<uint8_t>(),
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(head_dict, enc_lut);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
asym3b_compress_atomic_pool_impl(
    const torch::Tensor& kv,
    bool is_dict,
    bool calibrate,
    const torch::Tensor& head_meta_buf,
    const torch::Tensor& enc_lut_buf,
    const torch::Tensor& raw_lo_buf,
    const torch::Tensor& exp3_buf,
    const torch::Tensor& outlier_exps_buf,
    const torch::Tensor& outlier_meta_buf,
    const torch::Tensor& global_cursor) {
    check_cuda_bf16_4d(kv, "kv");
    TORCH_CHECK(kv.size(2) > 0, "S_kv must be > 0");
    const c10::cuda::CUDAGuard device_guard(kv.device());
    auto stream = c10::cuda::getCurrentCUDAStream(kv.get_device()).stream();

    const int64_t B = kv.size(0);
    const int64_t H_kv = kv.size(1);
    const int64_t S_kv = kv.size(2);
    const int64_t num_tiles = (S_kv + FA_BC - 1) / FA_BC;
    const int64_t num_wt = B * H_kv * num_tiles * 4;
    const int64_t meta_cols = is_dict ? 2 : 32;

    torch::Tensor head_meta_view;
    uint8_t* enc_lut_ptr = nullptr;

    if (calibrate) {
        check_pool_buf(head_meta_buf, torch::kInt32, B * H_kv * meta_cols, "head_meta_buf");
        head_meta_view = head_meta_buf.narrow(0, 0, B * H_kv * meta_cols).view({B, H_kv, meta_cols});
    } else {
        TORCH_CHECK(head_meta_buf.is_cuda() && head_meta_buf.is_contiguous() &&
                    head_meta_buf.scalar_type() == torch::kInt32 &&
                    head_meta_buf.dim() == 3 && head_meta_buf.size(0) == B &&
                    head_meta_buf.size(1) == H_kv && head_meta_buf.size(2) == meta_cols,
                    "static head_meta shape mismatch");
        head_meta_view = head_meta_buf;
    }

    if (is_dict) {
        if (calibrate) {
            TORCH_CHECK(enc_lut_buf.is_cuda() && enc_lut_buf.is_contiguous() &&
                        enc_lut_buf.scalar_type() == torch::kUInt8 &&
                        enc_lut_buf.numel() >= B * H_kv * 256,
                        "enc_lut_buf capacity mismatch");
            enc_lut_ptr = enc_lut_buf.data_ptr<uint8_t>();
        } else {
            TORCH_CHECK(enc_lut_buf.is_cuda() && enc_lut_buf.is_contiguous() &&
                        enc_lut_buf.scalar_type() == torch::kUInt8 &&
                        enc_lut_buf.dim() == 3 && enc_lut_buf.size(0) == B &&
                        enc_lut_buf.size(1) == H_kv && enc_lut_buf.size(2) == 256,
                        "static enc_lut shape mismatch");
            enc_lut_ptr = enc_lut_buf.data_ptr<uint8_t>();
        }
    }

    check_pool_buf(raw_lo_buf, torch::kInt32, num_wt * 4 * 32 * 4, "raw_lo_buf");
    check_pool_buf(exp3_buf, torch::kInt32, num_wt * 2 * 3 * 32, "exp3_buf");
    check_pool_buf(outlier_meta_buf, torch::kInt64, num_wt, "outlier_meta_buf");
    check_pool_buf(global_cursor, torch::kInt64, 1, "global_cursor");
    TORCH_CHECK(outlier_exps_buf.is_cuda() && outlier_exps_buf.is_contiguous() &&
                outlier_exps_buf.scalar_type() == torch::kInt32 &&
                outlier_exps_buf.size(0) >= std::max<int64_t>(1, num_wt * 2048),
                "outlier_exps_buf capacity mismatch");

    auto raw_lo_view = raw_lo_buf.narrow(0, 0, num_wt * 4 * 32 * 4).view({num_wt, 4, 32, 4});
    auto exp3_view = exp3_buf.narrow(0, 0, num_wt * 2 * 3 * 32).view({num_wt, 2, 3, 32});
    auto out_meta_view = outlier_meta_buf.narrow(0, 0, num_wt);
    auto cur_view = global_cursor.narrow(0, 0, 1);

    const auto* kv_ptr = reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr<at::BFloat16>());
    auto* head_meta_ptr = reinterpret_cast<uint32_t*>(head_meta_view.data_ptr<int32_t>());

    if (calibrate) {
        if (is_dict) {
            launch_asym3b_calibrate_dict3b(
                kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
                head_meta_ptr, enc_lut_ptr, stream);
        } else {
            launch_asym3b_calibrate_headbase(
                kv_ptr, static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv),
                head_meta_ptr, stream);
        }
    }

    launch_asym3b_compress_atomic(
        kv_ptr, head_meta_ptr, enc_lut_ptr,
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv), is_dict,
        reinterpret_cast<uint32_t*>(raw_lo_view.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(exp3_view.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(outlier_exps_buf.data_ptr<int32_t>()),
        out_meta_view.data_ptr<int64_t>(),
        reinterpret_cast<uint64_t*>(cur_view.data_ptr<int64_t>()),
        stream);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(head_meta_view, raw_lo_view, exp3_view, outlier_exps_buf, out_meta_view, cur_view);
}

torch::Tensor asym3b_decompress_impl(
    const torch::Tensor& head_meta,
    const torch::Tensor& raw_lo,
    const torch::Tensor& exp3_packed,
    const torch::Tensor& outlier_exps,
    const torch::Tensor& outlier_meta,
    int64_t S_kv,
    bool is_dict,
    c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(head_meta.dim() == 3, "head_meta must be 3D [B, H_kv, 2 or 32]");
    const int64_t B = head_meta.size(0);
    const int64_t H_kv = head_meta.size(1);
    check_asym3b_tensors(head_meta, raw_lo, exp3_packed, outlier_exps, outlier_meta, B, H_kv, S_kv, is_dict, "asym3b");

    const c10::cuda::CUDAGuard device_guard(head_meta.device());
    auto stream = c10::cuda::getCurrentCUDAStream(head_meta.get_device()).stream();
    torch::Tensor kv_out;
    if (out_opt.has_value()) {
        kv_out = out_opt.value();
        check_cuda_bf16_4d(kv_out, "out");
        TORCH_CHECK(kv_out.size(0) == B && kv_out.size(1) == H_kv && kv_out.size(2) == S_kv, "out shape mismatch");
    } else {
        kv_out = torch::empty({B, H_kv, S_kv, FA_HD}, head_meta.options().dtype(torch::kBFloat16));
    }

    launch_asym3b_decompress(
        reinterpret_cast<const uint32_t*>(head_meta.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(exp3_packed.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(outlier_exps.data_ptr<int32_t>()),
        outlier_meta.data_ptr<int64_t>(),
        static_cast<int>(B), static_cast<int>(H_kv), static_cast<int>(S_kv), is_dict,
        reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr<at::BFloat16>()),
        stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return kv_out;
}

torch::Tensor fused_asym3b_decode_reg_impl(
    const torch::Tensor& q,
    const torch::Tensor& k_head_meta,
    const torch::Tensor& k_raw_lo,
    const torch::Tensor& k_exp3,
    const torch::Tensor& k_out_exps,
    const torch::Tensor& k_out_meta,
    bool k_is_dict,
    const torch::Tensor& v_head_meta,
    const torch::Tensor& v_raw_lo,
    const torch::Tensor& v_exp3,
    const torch::Tensor& v_out_exps,
    const torch::Tensor& v_out_meta,
    bool v_is_dict,
    int64_t S_kv,
    int64_t num_splits) {
    check_cuda_bf16_4d(q, "q");
    TORCH_CHECK(q.size(2) == 1, "fused_asym3b_decode_reg requires S_q == 1");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    TORCH_CHECK(k_head_meta.dim() == 3, "k_head_meta must be 3D");
    const int64_t B = q.size(0);
    const int64_t H_q = q.size(1);
    const int64_t H_kv = k_head_meta.size(1);
    TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
    const int64_t G = H_q / H_kv;
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8, "G must be in {1, 2, 4, 8}");
    check_asym3b_tensors(k_head_meta, k_raw_lo, k_exp3, k_out_exps, k_out_meta, B, H_kv, S_kv, k_is_dict, "k_asym3b");
    check_asym3b_tensors(v_head_meta, v_raw_lo, v_exp3, v_out_exps, v_out_meta, B, H_kv, S_kv, v_is_dict, "v_asym3b");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    torch::Tensor out, out_part, lse_part;
    float *out_part_ptr, *lse_part_ptr;
    alloc_decode_reg_outputs(q, num_splits, out, out_part, lse_part, out_part_ptr, lse_part_ptr);

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(FA_HD));
    launch_fused_asym3b_decode_reg(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint32_t*>(k_head_meta.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_exp3.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(k_out_exps.data_ptr<int32_t>()),
        k_out_meta.data_ptr<int64_t>(),
        k_is_dict,
        reinterpret_cast<const uint32_t*>(v_head_meta.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_raw_lo.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_exp3.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(v_out_exps.data_ptr<int32_t>()),
        v_out_meta.data_ptr<int64_t>(),
        v_is_dict,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        out_part_ptr, lse_part_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv), static_cast<int>(S_kv),
        sm_scale, static_cast<int>(num_splits), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

}  // namespace zipcake_ans_fa2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ans_compress_kv", &zipcake_ans_fa2::ans_compress_kv_impl<false>,
          "Compress BF16 KV cache via tile-aligned rANS (ILP=1)");
    m.def("ans_decompress_kv", &zipcake_ans_fa2::ans_decompress_kv_impl<false>,
          "Decompress tile-aligned rANS KV cache (ILP=1)",
          py::arg("raw_lo"), py::arg("ans_blob"), py::arg("ans_offsets"),
          py::arg("dec_lut"), py::arg("S_kv"), py::arg("prob_bits"),
          py::arg("out") = py::none());
    m.def("ans_compress_kv_v3", &zipcake_ans_fa2::ans_compress_kv_impl<true>,
          "Compress BF16 KV cache via tile-aligned ILP=2 rANS");
    m.def("ans_decompress_kv_v3", &zipcake_ans_fa2::ans_decompress_kv_impl<true>,
          "Decompress tile-aligned ILP=2 rANS KV cache",
          py::arg("raw_lo"), py::arg("ans_blob"), py::arg("ans_offsets"),
          py::arg("dec_lut"), py::arg("S_kv"), py::arg("prob_bits"),
          py::arg("out") = py::none());
    m.def("ans_compress_kv_v3_fast", &zipcake_ans_fa2::ans_compress_fast_exact_impl<false>,
          "Fast 1-pass ILP=2 BF16 rANS compression (exact alloc)");
    m.def("ans_compress_kv_v3_fast_pool", &zipcake_ans_fa2::ans_compress_fast_pool_impl<false>,
          "Fast 1-pass ILP=2 BF16 rANS compression with preallocated pool (zero sync)");
    m.def("ans_compress_u8_fast", &zipcake_ans_fa2::ans_compress_fast_exact_impl<true>,
          "Fast 1-pass ILP=2 8-bit FP8 byte stream rANS compression (exact alloc)");
    m.def("ans_compress_u8_fast_pool", &zipcake_ans_fa2::ans_compress_fast_pool_impl<true>,
          "Fast 1-pass ILP=2 8-bit FP8 byte stream rANS compression with preallocated pool");
    m.def("ans_decompress_u8_ilp2", &zipcake_ans_fa2::ans_decompress_u8_ilp2_impl,
          "Decompress tile-aligned ILP=2 8-bit FP8 byte stream",
          py::arg("ans_blob"), py::arg("ans_offsets"), py::arg("dec_lut"),
          py::arg("S_kv"), py::arg("prob_bits"), py::arg("out") = py::none());
    m.def("ans_decompress_to_paged_kv", &zipcake_ans_fa2::ans_decompress_to_paged_kv_impl,
          "Fused ILP=2 rANS decompress directly into vLLM PagedKV [num_blocks, 16, H_kv, 128]");
    m.def("scatter_to_paged_kv", &zipcake_ans_fa2::scatter_to_paged_kv_impl,
          "Uncompressed scatter from [B, H_kv, S_kv, 128] into PagedKV [num_blocks, 16, H_kv, 128]");
    m.def("uncompressed_fa2", &zipcake_ans_fa2::uncompressed_fa2_impl<false>,
          "Custom FlashAttention-2 (BF16, D=128)");
    m.def("uncompressed_fa2_gqa_v3", &zipcake_ans_fa2::uncompressed_fa2_impl<true>,
          "Custom GQA-Packed FlashAttention-2 v3 (BF16, D=128)");
    m.def("fused_ans_fa2_seq", &zipcake_ans_fa2::fused_ans_fa2_impl<0>,
          "Fused ANS + FA2 Sequential (v1)");
    m.def("fused_ans_fa2_ws", &zipcake_ans_fa2::fused_ans_fa2_impl<1>,
          "Fused ANS + FA2 Warp-Specialized Ping-Pong (v2)");
    m.def("fused_ans_fa2_v3_seq", &zipcake_ans_fa2::fused_ans_fa2_impl<2>,
          "Fused ANS + FA2 v3 Sequential (GQA-Packed + ILP=2 SMEM)");
    m.def("fused_ans_fa2_v3_ws", &zipcake_ans_fa2::fused_ans_fa2_impl<3>,
          "Fused ANS + FA2 v3 Warp-Specialized Ping-Pong (GQA-Packed + ILP=2 SMEM)");
    m.def("uncompressed_fa2_gqa_v3_partial", &zipcake_ans_fa2::uncompressed_fa2_gqa_v3_partial_impl,
          "Partial GQA-Packed FA2 v3 outputting FP32 partial O & log2 LSE");
    m.def("fused_ans_fa2_v3_ws_partial", &zipcake_ans_fa2::fused_ans_fa2_v3_ws_partial_impl,
          "Partial Fused ANS+FA2 v3 WS outputting FP32 partial O & log2 LSE");
    m.def("online_softmax_merge", &zipcake_ans_fa2::online_softmax_merge_impl,
          "Online softmax merge of split-KV partials into FP32 accumulators");
    m.def("uncompressed_decode_reg", &zipcake_ans_fa2::uncompressed_decode_reg_impl,
          "Decode-native register-streamed uncompressed attention (S_q=1, GQA)");
    m.def("fused_rans_decode_reg", &zipcake_ans_fa2::fused_rans_decode_reg_impl,
          "Mod 1: Decode-native register-streamed rANS fused attention (S_q=1, GQA)");
    m.def("bp4_compress", &zipcake_ans_fa2::bp_compress_impl<false>,
          "Mod 2A: 1-pass BitPack-4b channel-base delta lossless KV compression");
    m.def("bp4_decompress", &zipcake_ans_fa2::bp_decompress_impl<false>,
          "Bit-exact BitPack-4b KV decompression",
          py::arg("base_exp"), py::arg("raw_lo"), py::arg("exp4_packed"),
          py::arg("outlier_exps"), py::arg("outlier_offsets"), py::arg("S_kv"),
          py::arg("out") = py::none());
    m.def("fused_bp4_decode_reg", &zipcake_ans_fa2::fused_bp4_decode_reg_impl,
          "Mod 2A: Decode-native BitPack-4b strictly lossless fused attention (S_q=1, GQA)",
          py::arg("q"), py::arg("k_base"), py::arg("k_raw_lo"), py::arg("k_exp4"),
          py::arg("k_out_exps"), py::arg("k_out_offs"),
          py::arg("v_base"), py::arg("v_raw_lo"), py::arg("v_exp4"),
          py::arg("v_out_exps"), py::arg("v_out_offs"),
          py::arg("S_kv"), py::arg("num_splits") = 1, py::arg("packed_meta") = false);
    m.def("bp3_compress", &zipcake_ans_fa2::bp_compress_impl<true>,
          "Mod 2B: 1-pass BitPack-3b (SignExp4+Mant7) channel-base delta lossless KV compression");
    m.def("bp3_decompress", &zipcake_ans_fa2::bp_decompress_impl<true>,
          "Bit-exact BitPack-3b KV decompression",
          py::arg("base_exp"), py::arg("sign_exp4"), py::arg("mant7"),
          py::arg("outlier_exps"), py::arg("outlier_offsets"), py::arg("S_kv"),
          py::arg("out") = py::none());
    m.def("fused_bp3_decode_reg", &zipcake_ans_fa2::fused_bp3_decode_reg_impl,
          "Mod 2B/3: Decode-native BitPack-3b fused attention (all tiles lossless or selected_tiles)",
          py::arg("q"), py::arg("k_base"), py::arg("k_se4"), py::arg("k_mant7"),
          py::arg("k_out_exps"), py::arg("k_out_offs"),
          py::arg("v_base"), py::arg("v_se4"), py::arg("v_mant7"),
          py::arg("v_out_exps"), py::arg("v_out_offs"),
          py::arg("selected_tiles") = py::none(),
          py::arg("S_kv") = 0, py::arg("num_splits") = 1, py::arg("packed_meta") = false);
    m.def("bp3_score_pages", &zipcake_ans_fa2::bp3_score_pages_impl,
          "Mod 3 Stage 1: Super-page coarse max logit scoring using only K.sign_exp4",
          py::arg("q"), py::arg("k_base"), py::arg("k_se4"),
          py::arg("k_out_exps"), py::arg("k_out_offs"),
          py::arg("S_kv"), py::arg("packed_meta") = false);
    m.def("ans_calibrate_v4_layer", &zipcake_ans_fa2::ans_calibrate_v4_layer_impl,
          "rANS v4: Build single shared per-layer histogram & LUT");
    m.def("ans_compress_v4_layer_pool", &zipcake_ans_fa2::ans_compress_v4_layer_pool_impl,
          "rANS v4: 1-pass 64-row ILP=4 shared-table atomic pool compression");
    m.def("ans_decompress_v4_layer", &zipcake_ans_fa2::ans_decompress_v4_layer_impl,
          "rANS v4: 64-row ILP=4 shared-table decompression",
          py::arg("raw_lo"), py::arg("ans_blob"), py::arg("ans_meta"), py::arg("dec_lut"),
          py::arg("B"), py::arg("H_kv"), py::arg("S_kv"), py::arg("prob_bits"),
          py::arg("out") = py::none());
    m.def("bp4_compress_atomic_pool", &zipcake_ans_fa2::bp_compress_atomic_pool_impl<false>,
          "Zero-sync 1-pass atomic BitPack-4b compression");
    m.def("bp4_decompress_meta", &zipcake_ans_fa2::bp_decompress_meta_impl<false>,
          "Bit-exact atomic BitPack-4b decompression",
          py::arg("base_exp"), py::arg("raw_lo"), py::arg("exp4_packed"),
          py::arg("outlier_exps"), py::arg("outlier_meta"), py::arg("S_kv"),
          py::arg("out") = py::none());
    m.def("bp3_compress_atomic_pool", &zipcake_ans_fa2::bp_compress_atomic_pool_impl<true>,
          "Zero-sync 1-pass atomic BitPack-3b compression");
    m.def("bp3_decompress_meta", &zipcake_ans_fa2::bp_decompress_meta_impl<true>,
          "Bit-exact atomic BitPack-3b decompression",
          py::arg("base_exp"), py::arg("sign_exp4"), py::arg("mant7"),
          py::arg("outlier_exps"), py::arg("outlier_meta"), py::arg("S_kv"),
          py::arg("out") = py::none());
    m.def("fused_bp4_fa2_v3_seq", &zipcake_ans_fa2::fused_bp_fa2_v3_impl<false, false>,
          "Tensor Core MMA Fused BitPack-4b FA2 v3 Sequential (48 KB SMEM)");
    m.def("fused_bp4_fa2_v3_ws", &zipcake_ans_fa2::fused_bp_fa2_v3_impl<false, true>,
          "Tensor Core MMA Fused BitPack-4b FA2 v3 Ping-Pong WS (48 KB SMEM)");
    m.def("fused_bp3_fa2_v3_ws", &zipcake_ans_fa2::fused_bp_fa2_v3_impl<true, true>,
          "Tensor Core MMA Fused BitPack-3b FA2 v3 Ping-Pong WS (48 KB SMEM)");
    m.def("asym3b_calibrate_headbase", &zipcake_ans_fa2::asym3b_calibrate_headbase_impl,
          "V5: 1-pass calibration of globally optimal per-head channel bases [B, H_kv, 32]");
    m.def("asym3b_calibrate_dict3b", &zipcake_ans_fa2::asym3b_calibrate_dict3b_impl,
          "V5: 1-pass calibration of Top-7 exponent dictionary [B, H_kv, 2] & LUT [B, H_kv, 256]");
    m.def("asym3b_compress_atomic_pool", &zipcake_ans_fa2::asym3b_compress_atomic_pool_impl,
          "V5: Zero-sync 1-pass atomic byte-aligned 3-bit SWAR/PRMT compression");
    m.def("asym3b_decompress", &zipcake_ans_fa2::asym3b_decompress_impl,
          "V5: Bit-exact byte-aligned 3-bit SWAR/PRMT decompression",
          py::arg("head_meta"), py::arg("raw_lo"), py::arg("exp3_packed"),
          py::arg("outlier_exps"), py::arg("outlier_meta"),
          py::arg("S_kv"), py::arg("is_dict"), py::arg("out") = py::none());
    m.def("fused_asym3b_decode_reg", &zipcake_ans_fa2::fused_asym3b_decode_reg_impl,
          "V5: Decode-native asymmetric 3-bit SWAR/PRMT fused attention (S_q=1, GQA)");
}
