#ifndef IDEEP_OPERATORS_EMBAG_HPP
#define IDEEP_OPERATORS_EMBAG_HPP

#include <vector>
#include <oneapi/dnnl/dnnl.hpp>
#include <iostream>

namespace ideep {

struct embag {
    // Implements embedding bag (sum mode) as sparse matrix multiplication.
    //
    // Embedding lookup with sum reduction is equivalent to:
    //   output [num_bags x embed_dim] = A * W
    //
    // where A is a CSR sparse indicator matrix [num_bags x vocab_size].
    // Row b of A has 1.0f at each column given by indices[offsets[b]..offsets[b+1]).
    //
    // CSR buffer layout (dnnl convention):
    //   handle 0: values       (float, nnz entries, all 1.0f)
    //   handle 1: col_indices  (int32, nnz entries = flat indices array)
    //   handle 2: row_pointers (int32, num_bags+1 entries = offsets + sentinel)
    //
    // indices and offsets tensors must carry int32 data (data_type::s32).
    static void compute(const tensor &weight,
                        const tensor &indices,
                        const tensor &offsets,
                        tensor &output,
                        int64_t mode,
                        bool sparse,
                        bool include_last_offset,
                        int64_t padding_idx) {

        /* debug-ss */
        std::cout << "ideep::embag::compute" << std::endl;
        /* debug-ss */

        auto &eng = engine::cpu_engine();
        dnnl::stream s(eng);

        const int32_t *idx_ptr = static_cast<const int32_t *>(indices.get_data_handle());
        const int32_t *off_ptr = static_cast<const int32_t *>(offsets.get_data_handle());

        const int num_indices = static_cast<int>(indices.get_desc().get_dims()[0]);
        const int num_offsets = static_cast<int>(offsets.get_desc().get_dims()[0]);
        const int num_bags    = include_last_offset ? num_offsets - 1 : num_offsets;
        const int vocab_size  = static_cast<int>(weight.get_desc().get_dims()[0]);
        const int embed_dim   = static_cast<int>(weight.get_desc().get_dims()[1]);

        // All-ones values: one per non-zero entry (no per-sample weights).
        std::vector<float> csr_values(num_indices, 1.0f);

        // Row pointers: size num_bags+1.
        // When include_last_offset=true the offsets tensor already has num_bags+1
        // entries. When false, append num_indices as the sentinel.
        std::vector<int32_t> row_ptrs(off_ptr, off_ptr + num_offsets);
        if (!include_last_offset)
            row_ptrs.push_back(num_indices);

        // CSR memory descriptor for A [num_bags x vocab_size].
        dnnl::memory::desc csr_md = dnnl::memory::desc::csr(
            {num_bags, vocab_size},
            dnnl::memory::data_type::f32,
            num_indices,
            dnnl::memory::data_type::s32,   // col_indices dtype
            dnnl::memory::data_type::s32);  // row_pointers dtype

        // Construct sparse memory with all three handles at once.
        dnnl::memory csr_mem(csr_md, eng, std::vector<void *>{
            csr_values.data(),                     // handle 0: values
            const_cast<int32_t *>(idx_ptr),        // handle 1: col_indices
            row_ptrs.data(),                       // handle 2: row_pointers
        });

        // Dense weight [vocab_size x embed_dim].
        dnnl::memory::desc w_md(
            {vocab_size, embed_dim},
            dnnl::memory::data_type::f32,
            dnnl::memory::format_tag::ab);
        dnnl::memory w_mem(w_md, eng, weight.get_data_handle());

        // Dense output [num_bags x embed_dim].
        dnnl::memory::desc out_md(
            {num_bags, embed_dim},
            dnnl::memory::data_type::f32,
            dnnl::memory::format_tag::ab);
        dnnl::memory out_mem(out_md, eng, output.get_data_handle());

        dnnl::matmul::primitive_desc pd(eng, csr_md, w_md, out_md);
        dnnl::matmul prim(pd);
        prim.execute(s, {
            {DNNL_ARG_SRC,     csr_mem},
            {DNNL_ARG_WEIGHTS, w_mem},
            {DNNL_ARG_DST,     out_mem},
        });
        s.wait();
    }
};

} // namespace ideep
#endif
