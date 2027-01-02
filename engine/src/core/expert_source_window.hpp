#pragma once

#include "strata/core/expert_source.hpp"

#include <cstdlib>

namespace strata::core::detail {

// Count the routes of each expert at its first entry in the window.
inline int group_window_routes(const int32_t* ids, int64_t n, int64_t* distinct, int64_t* first_of, int* rows) {
    int nd = 0;
    std::fill_n(rows, n, 0);
    for (int64_t i = 0; i < n; ++i) {
        first_of[i] = i;
        for (int64_t j = 0; j < i; ++j)
            if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
        if (first_of[i] == i) distinct[nd++] = i;
        ++rows[first_of[i]];
    }
    return nd;
}

inline bool fetch_admit_eligible(const ExpertDispatch& d, const float* use, size_t lb, int32_t e) {
    return d.fetch_admit > 0 && use != nullptr && use[e] >= d.fetch_min &&
           (d.in_flight.empty() || d.in_flight[lb + (size_t) e] == 0);
}

template<class IsPinned>
void pick_window_pcie_misses(const ExpertDispatch& d, bool reference, int m, const int32_t* ids,
                             const int64_t* distinct, int nd, const int* rows, const bool* skip_d,
                             const float* use, int* mq, bool* pick, IsPinned is_pinned) {
    std::fill_n(pick, nd, false);
    if (reference) return;

    const size_t lb = (size_t) d.layers * (size_t) d.n_expert;
    int nm = 0;
    for (int q = 0; q < nd; ++q) {
        const int32_t e = ids[distinct[q]];
        // Under STRATA_PIN_BY_NEED only part of a PCIe layer may be pinned.
        if (!skip_d[q] && e >= 0 && e < d.n_expert && d.host_res[lb + (size_t) e] < 0 && is_pinned(e))
            mq[nm++] = q;
    }

    // STRATA_PCIE_NT_SORT=1: protect cache admissions, then give the rest of the PCIe share to the most routes.
    static const bool nt_sort = [] { const char* v = std::getenv("STRATA_PCIE_NT_SORT"); return v && std::atoi(v) == 1; }();
    if (nt_sort) {
        std::stable_sort(mq, mq + nm, [&](int a, int b) {
            const int32_t ea = ids[distinct[a]], eb = ids[distinct[b]];
            const bool aa = fetch_admit_eligible(d, use, lb, ea), ab = fetch_admit_eligible(d, use, lb, eb);
            if (aa != ab) return aa;
            if (!aa && rows[distinct[a]] != rows[distinct[b]]) return rows[distinct[a]] > rows[distinct[b]];
            return use != nullptr && use[ea] > use[eb];
        });
    } else if (use != nullptr) {
        std::stable_sort(mq, mq + nm, [&](int a, int b) { return use[ids[distinct[a]]] > use[ids[distinct[b]]]; });
    }
    for (int j = 0; j < m && j < nm; ++j) pick[mq[j]] = true;
}

}  // namespace strata::core::detail
