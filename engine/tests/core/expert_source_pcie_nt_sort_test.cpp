#include "core/expert_source_window.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using strata::core::ExpertDispatch;
using strata::core::detail::group_window_routes;
using strata::core::detail::pick_window_pcie_misses;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr int kExperts = 8;
constexpr int kLayer = 1;
constexpr auto kIds = std::to_array<int32_t>({4, 1, 0, 0, 2, 5, 2, 3, 6, 0, 5, 7, 2, 6, 7, 5, 6, 7, 5, 6, 7, 6, 7, 5});

struct Fixture {
    std::array<int64_t, kIds.size()> distinct{}, first_of{};
    std::array<int, kIds.size()> rows{};
    std::array<bool, kIds.size()> skip{};
    std::array<int32_t, (kLayer + 1) * kExperts> resident{};
    ExpertDispatch d;
    int nd;

    Fixture() {
        rows.fill(-1);
        nd = group_window_routes(kIds.data(), kIds.size(), distinct.data(), first_of.data(), rows.data());
        resident.fill(-1);
        resident[kLayer * kExperts + 7] = 0;
        skip[6] = true;  // tail-skipped expert 6
        d.n_expert = kExperts;
        d.layers = kLayer;
        d.host_res = resident.data();
        d.fetch_admit = 2;
        d.fetch_min = 50;
    }

    void expect_picks(const char* name, const float* use, std::initializer_list<int> order, bool reference = false,
                      int staging_cap = 0) {
        // Check the selected set for every budget so ties and priority at the cutoff are observable.
        for (int m = 0; m <= kExperts; ++m) {
            int mq[kIds.size()];
            std::array<bool, kIds.size()> pick;
            pick.fill(true);
            pick_window_pcie_misses(d, reference, m, staging_cap, kIds.data(), distinct.data(), nd, rows.data(), skip.data(),
                                    use, mq, pick.data(), [&](int32_t e) {
                                        require(!reference && e != 6 && e != 7, "checked pinning of an excluded expert");
                                        return e != 5;  // expert 5 is pageable
                                    });
            const auto end = order.begin() + std::min((size_t) m, order.size());
            for (int q = 0; q < nd; ++q) {
                const int32_t e = kIds[distinct[q]];
                require(pick[q] == (std::find(order.begin(), end, e) != end),
                        std::string(name) + ": wrong selection for expert " + std::to_string(e) +
                        " at budget " + std::to_string(m));
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2 && (std::string_view(argv[1]) == "off" || std::string_view(argv[1]) == "on"),
                "expected CTest to supply on or off");
        const bool nt_sort = std::string_view(argv[1]) == "on";
        Fixture f;
        require(f.nd == kExperts, "wrong number of distinct experts");
        constexpr int expected_distinct[] = {0, 1, 2, 4, 5, 7, 8, 11};
        constexpr int expected_rows[] = {1, 1, 3, 3, 5, 1, 5, 5};
        constexpr auto expected_first = std::to_array<int64_t>({0, 1, 2, 2, 4, 5, 4, 7, 8, 2, 5, 11,
                                                                4, 8, 11, 5, 8, 11, 5, 8, 11, 8, 11, 5});
        require(f.first_of == expected_first, "wrong first route for an expert");
        for (int q = 0; q < f.nd; ++q)
            require(f.distinct[q] == expected_distinct[q] && f.rows[f.distinct[q]] == expected_rows[q],
                    "wrong distinct route or row count");
        for (size_t i = 0; i < kIds.size(); ++i)
            if (f.first_of[i] != (int64_t) i) require(f.rows[i] == 0, "a repeated route has its own row count");

        // 0 and 2 tie on nt. 4 and 3 tie on both keys in routing order, which differs from expert ID order.
        const float use[] = {2, 10, 9, 5, 5, 40, 40, 40};
        f.expect_picks("non-admission", use, nt_sort ? std::initializer_list<int>{2, 0, 1, 4, 3}
                                                     : std::initializer_list<int>{1, 2, 4, 3, 0});
        f.expect_picks("reference", use, {}, true);
        if (nt_sort) f.expect_picks("no usage table", nullptr, {0, 2, 4, 1, 3});

        // Expert 0 is in flight for this layer. Expert 1 is in flight only for the preceding layer.
        const float mixed_use[] = {19, 11, 7, 2, 9, 40, 40, 40};
        f.d.fetch_min = 7;
        f.d.in_flight.resize(f.resident.size());
        f.d.in_flight[kLayer * kExperts] = 1;
        f.d.in_flight[1] = 1;
        f.expect_picks("mixed admission", mixed_use, nt_sort ? std::initializer_list<int>{1, 4, 2, 0, 3}
                                                             : std::initializer_list<int>{0, 1, 4, 2, 3});
        // At m=2, expert 4 would fill the only staging slot first if both experts were picked.
        f.expect_picks("staging cap of one", mixed_use, nt_sort ? std::initializer_list<int>{1}
                                                                : std::initializer_list<int>{0, 1, 4, 2, 3}, false, 1);
        f.d.in_flight.clear();
        f.expect_picks("no in-flight table", mixed_use, {0, 1, 4, 2, 3});
        f.d.fetch_admit = 0;
        f.expect_picks("admission disabled", mixed_use, nt_sort ? std::initializer_list<int>{0, 2, 1, 4, 3}
                                                                : std::initializer_list<int>{0, 1, 4, 2, 3});
        std::cout << "expert_source_pcie_nt_sort_test: PASS (" << argv[1] << ")\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "expert_source_pcie_nt_sort_test: " << e.what() << '\n';
        return 1;
    }
}
